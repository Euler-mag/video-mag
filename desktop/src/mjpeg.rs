use egui::{ColorImage, Context, TextureHandle, TextureOptions};
use image::ImageFormat;
use std::io::{BufRead, BufReader, Read};
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Condvar, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const STREAM_CONNECT_TIMEOUT: Duration = Duration::from_millis(750);
const STREAM_READ_POLL: Duration = Duration::from_millis(300);
const STREAM_IDLE_RECONNECT: Duration = Duration::from_secs(15);
const RETRY_BACKOFF: Duration = Duration::from_millis(200);
const RECONNECT_BACKOFF: Duration = Duration::from_millis(150);

fn is_timeout_io_error(err: &std::io::Error) -> bool {
    if err.kind() == std::io::ErrorKind::TimedOut {
        return true;
    }
    err.get_ref()
        .and_then(|e| e.downcast_ref::<reqwest::Error>())
        .is_some_and(|re| re.is_timeout())
}

/// Wraps a blocking HTTP response reader so short per-read poll timeouts let `StopSignal`
/// terminate stalled or trickling streams promptly without disconnecting slow/starting streams.
struct StopAwareReader<R> {
    inner: R,
    stop: Arc<StopSignal>,
    idle_limit: Duration,
}

impl<R: Read> Read for StopAwareReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let wait_start = Instant::now();
        loop {
            if self.stop.is_stopped() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::ConnectionAborted,
                    "mjpeg stream stopped",
                ));
            }
            match self.inner.read(buf) {
                Ok(n) => return Ok(n),
                Err(e) if is_timeout_io_error(&e) => {
                    if self.stop.is_stopped() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::ConnectionAborted,
                            "mjpeg stream stopped",
                        ));
                    }
                    if wait_start.elapsed() >= self.idle_limit {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "mjpeg stream idle timeout",
                        ));
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }
}

struct StopSignal {
    stopped: AtomicBool,
    lock: Mutex<bool>,
    cvar: Condvar,
}

impl StopSignal {
    fn new() -> Self {
        Self {
            stopped: AtomicBool::new(false),
            lock: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn trigger(&self) {
        self.stopped.store(true, Ordering::Release);
        if let Ok(mut guard) = self.lock.lock() {
            *guard = true;
            self.cvar.notify_all();
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    /// Sleeps for up to `dur`, returning immediately when `trigger()` is called.
    fn wait_timeout(&self, dur: Duration) {
        if self.is_stopped() {
            return;
        }
        if let Ok(guard) = self.lock.lock() {
            if !*guard {
                let _ = self.cvar.wait_timeout(guard, dur);
            }
        }
    }
}

#[derive(Default)]
struct FrameSlot {
    seq: u64,
    image: Option<ColorImage>,
}

/// Continuously streams MJPEG frames from a local FastAPI `/api/stream/{kind}` endpoint
/// on a dedicated background thread and uploads them into an egui GPU texture.
pub struct MjpegStream {
    stop: Arc<StopSignal>,
    slot: Arc<Mutex<FrameSlot>>,
    connected: Arc<AtomicBool>,
    frame_counter: Arc<AtomicU64>,
    worker: Option<JoinHandle<()>>,
    retiring: Vec<JoinHandle<()>>,
    active_url: String,
    texture: Option<TextureHandle>,
    uploaded_seq: u64,
    size: [usize; 2],
}

impl MjpegStream {
    pub fn new() -> Self {
        Self {
            stop: Arc::new(StopSignal::new()),
            slot: Arc::new(Mutex::new(FrameSlot::default())),
            connected: Arc::new(AtomicBool::new(false)),
            frame_counter: Arc::new(AtomicU64::new(0)),
            worker: None,
            retiring: Vec::new(),
            active_url: String::new(),
            texture: None,
            uploaded_seq: 0,
            size: [0, 0],
        }
    }

    fn reap_finished_workers(&mut self) {
        let mut still_running = Vec::new();
        for handle in self.retiring.drain(..) {
            if handle.is_finished() {
                let _ = handle.join();
            } else {
                still_running.push(handle);
            }
        }
        self.retiring = still_running;
    }

    pub fn start(&mut self, url: String, ctx: Context) {
        self.reap_finished_workers();
        if self.active_url == url && self.worker.as_ref().is_some_and(|h| !h.is_finished()) {
            return;
        }
        self.stop_stream();
        self.active_url = url.clone();
        let stop = Arc::new(StopSignal::new());
        let slot = Arc::new(Mutex::new(FrameSlot::default()));
        let connected = Arc::new(AtomicBool::new(false));
        let frame_counter = Arc::new(AtomicU64::new(0));

        self.stop = Arc::clone(&stop);
        self.slot = Arc::clone(&slot);
        self.connected = Arc::clone(&connected);
        self.frame_counter = Arc::clone(&frame_counter);
        self.uploaded_seq = 0;

        let handle = thread::Builder::new()
            .name("mjpeg-reader".into())
            .spawn(move || {
                // In reqwest::blocking, ClientBuilder::timeout bounds each blocking connect/send
                // and each Response::read() call. Paired with StopAwareReader, short 300 ms poll
                // slices let StopSignal exit promptly while slow camera startups stay connected.
                let client = match reqwest::blocking::Client::builder()
                    .no_proxy()
                    .connect_timeout(STREAM_CONNECT_TIMEOUT)
                    .timeout(STREAM_READ_POLL)
                    .build()
                {
                    Ok(c) => c,
                    Err(_) => return,
                };

                while !stop.is_stopped() {
                    let resp = match client.get(&url).send() {
                        Ok(r) if r.status().is_success() => r,
                        _ => {
                            connected.store(false, Ordering::Relaxed);
                            stop.wait_timeout(RETRY_BACKOFF);
                            continue;
                        }
                    };
                    connected.store(true, Ordering::Relaxed);
                    let stop_reader = StopAwareReader {
                        inner: resp,
                        stop: Arc::clone(&stop),
                        idle_limit: STREAM_IDLE_RECONNECT,
                    };
                    let mut reader = BufReader::with_capacity(64 * 1024, stop_reader);
                    let mut jpeg_buf = Vec::with_capacity(128 * 1024);

                    while !stop.is_stopped() {
                        match read_next_mjpeg_frame(&mut reader, &mut jpeg_buf) {
                            Ok(true) => {
                                if stop.is_stopped() {
                                    break;
                                }
                                if let Ok(img) =
                                    image::load_from_memory_with_format(&jpeg_buf, ImageFormat::Jpeg)
                                {
                                    let rgba = img.to_rgba8();
                                    let (w, h) = rgba.dimensions();
                                    let color_img = ColorImage::from_rgba_unmultiplied(
                                        [w as usize, h as usize],
                                        rgba.as_raw(),
                                    );
                                    let seq = frame_counter.fetch_add(1, Ordering::Relaxed) + 1;
                                    if let Ok(mut guard) = slot.lock() {
                                        guard.seq = seq;
                                        guard.image = Some(color_img);
                                    }
                                    ctx.request_repaint();
                                }
                            }
                            Ok(false) | Err(_) => {
                                connected.store(false, Ordering::Relaxed);
                                break;
                            }
                        }
                    }

                    if !stop.is_stopped() {
                        stop.wait_timeout(RECONNECT_BACKOFF);
                    }
                }
                connected.store(false, Ordering::Relaxed);
            })
            .ok();

        self.worker = handle;
    }

    pub fn stop_stream(&mut self) {
        self.stop.trigger();
        self.active_url.clear();
        if let Some(handle) = self.worker.take() {
            self.retiring.push(handle);
        }
        self.reap_finished_workers();
        self.connected.store(false, Ordering::Relaxed);
    }

    pub fn clear_texture(&mut self) {
        self.texture = None;
        self.size = [0, 0];
        self.uploaded_seq = 0;
        if let Ok(mut guard) = self.slot.lock() {
            guard.image = None;
        }
    }

    /// Uploads any new decoded frame into the GPU texture and returns a reference to it.
    pub fn texture(&mut self, ctx: &Context, name: &str) -> Option<&TextureHandle> {
        self.reap_finished_workers();
        let maybe_img = if let Ok(mut guard) = self.slot.lock() {
            if guard.seq > self.uploaded_seq {
                self.uploaded_seq = guard.seq;
                guard.image.take()
            } else {
                None
            }
        } else {
            None
        };

        if let Some(img) = maybe_img {
            self.size = img.size;
            match &mut self.texture {
                Some(tex) => tex.set(img, TextureOptions::LINEAR),
                None => {
                    self.texture = Some(ctx.load_texture(name, img, TextureOptions::LINEAR));
                }
            }
        }
        self.texture.as_ref()
    }

    pub fn frame_size(&self) -> Option<[usize; 2]> {
        if self.size[0] > 0 && self.size[1] > 0 {
            Some(self.size)
        } else {
            None
        }
    }
}

impl Drop for MjpegStream {
    fn drop(&mut self) {
        self.stop_stream();
        for handle in self.retiring.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Parses one `multipart/x-mixed-replace` JPEG part using `Content-Length`.
pub fn read_next_mjpeg_frame<R: BufRead>(
    reader: &mut R,
    out: &mut Vec<u8>,
) -> std::io::Result<bool> {
    let mut line = Vec::with_capacity(128);
    let mut content_length: Option<usize> = None;

    // 1. Seek boundary line starting with "--"
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            return Ok(false);
        }
        if line.starts_with(b"--") {
            break;
        }
    }

    // 2. Read part headers until empty line
    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            return Ok(false);
        }
        let trimmed = trim_crlf(&line);
        if trimmed.is_empty() {
            break;
        }
        if let Ok(header) = std::str::from_utf8(trimmed) {
            if let Some((k, v)) = header.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    if let Ok(len) = v.trim().parse::<usize>() {
                        content_length = Some(len);
                    }
                }
            }
        }
    }

    // 3. Read exact JPEG payload
    let len = match content_length {
        Some(l) if l > 0 && l <= 32 * 1024 * 1024 => l,
        _ => return Ok(false),
    };
    out.resize(len, 0);
    reader.read_exact(out)?;
    Ok(true)
}

fn trim_crlf(bytes: &[u8]) -> &[u8] {
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'\n' || bytes[end - 1] == b'\r') {
        end -= 1;
    }
    &bytes[..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Cursor, Write};
    use std::net::TcpListener;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn parses_two_mjpeg_frames() {
        let frame1 = b"\xff\xd8FRAME_ONE\xff\xd9";
        let frame2 = b"\xff\xd8FRAME_TWO_LONGER\xff\xd9";
        let mut wire = Vec::new();
        wire.extend_from_slice(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ");
        wire.extend_from_slice(frame1.len().to_string().as_bytes());
        wire.extend_from_slice(b"\r\n\r\n");
        wire.extend_from_slice(frame1);
        wire.extend_from_slice(b"\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ");
        wire.extend_from_slice(frame2.len().to_string().as_bytes());
        wire.extend_from_slice(b"\r\n\r\n");
        wire.extend_from_slice(frame2);
        wire.extend_from_slice(b"\r\n");

        let mut reader = BufReader::new(Cursor::new(wire));
        let mut buf = Vec::new();
        assert!(read_next_mjpeg_frame(&mut reader, &mut buf).unwrap());
        assert_eq!(buf.as_slice(), frame1);
        assert!(read_next_mjpeg_frame(&mut reader, &mut buf).unwrap());
        assert_eq!(buf.as_slice(), frame2);
        assert!(!read_next_mjpeg_frame(&mut reader, &mut buf).unwrap());
    }

    #[test]
    fn rejects_empty_and_truncated_streams_cleanly() {
        let mut empty = BufReader::new(Cursor::new(Vec::<u8>::new()));
        let mut buf = Vec::new();
        assert!(!read_next_mjpeg_frame(&mut empty, &mut buf).unwrap());

        let bad = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 999999999\r\n\r\nabc";
        let mut oversized = BufReader::new(Cursor::new(bad.as_slice()));
        assert!(!read_next_mjpeg_frame(&mut oversized, &mut buf).unwrap());

        let trunc = b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 20\r\n\r\nshort";
        let mut truncated = BufReader::new(Cursor::new(trunc.as_slice()));
        assert!(read_next_mjpeg_frame(&mut truncated, &mut buf).is_err());
    }

    #[test]
    fn stop_stream_bounds_stalled_http_reader_thread() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind listener");
        let port = listener.local_addr().unwrap().port();
        let connected = Arc::new(AtomicBool::new(false));
        let release_server = Arc::new(AtomicBool::new(false));
        let conn_srv = Arc::clone(&connected);
        let rel_srv = Arc::clone(&release_server);

        let server = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut req_buf = [0u8; 512];
                let _ = sock.read(&mut req_buf);
                let _ = sock.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n",
                );
                let _ = sock.flush();
                conn_srv.store(true, Ordering::Release);
                // Intentionally hold the socket open with zero body bytes until released.
                while !rel_srv.load(Ordering::Acquire) {
                    thread::sleep(Duration::from_millis(20));
                }
            }
        });

        let mut stream = MjpegStream::new();
        stream.start(format!("http://127.0.0.1:{port}/stream"), Context::default());

        let wait_start = Instant::now();
        while !connected.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(connected.load(Ordering::Acquire), "Client did not connect to stalled server");
        // Give the reader a moment to block inside read_until on the empty stream.
        thread::sleep(Duration::from_millis(50));

        let stop_start = Instant::now();
        // Dropping MjpegStream calls stop_stream() and joins every reader handle.
        drop(stream);
        let elapsed = stop_start.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "Stalled MJPEG reader did not shut down within bounded timeout: took {elapsed:?}"
        );

        release_server.store(true, Ordering::Release);
        let _ = server.join();
    }

    #[test]
    fn stop_stream_interrupts_retry_backoff_immediately() {
        // Reserve an unused port, then drop the listener so connections fail immediately.
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind temp port");
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut stream = MjpegStream::new();
        stream.start(format!("http://127.0.0.1:{port}/closed"), Context::default());
        // Let the worker hit connection refused and enter wait_timeout(RETRY_BACKOFF).
        thread::sleep(Duration::from_millis(40));

        let stop_start = Instant::now();
        drop(stream);
        let elapsed = stop_start.elapsed();
        assert!(
            elapsed < Duration::from_millis(300),
            "Retry backoff was not interrupted promptly: took {elapsed:?}"
        );
    }

    #[test]
    fn streams_valid_jpeg_and_reaps_retiring_workers_on_restart() {
        let img = image::RgbImage::from_pixel(4, 4, image::Rgb([30, 120, 210]));
        let mut jpeg_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut jpeg_bytes), ImageFormat::Jpeg)
            .expect("encode test jpeg");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind stream listener");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).expect("set nonblocking");
        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_srv_bg = Arc::clone(&stop_srv);
        let jpeg_arc = Arc::new(jpeg_bytes);

        let server = thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop_srv_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        let _ = sock.set_nonblocking(false);
                        let stop_conn = Arc::clone(&stop_srv_bg);
                        let frame = Arc::clone(&jpeg_arc);
                        handlers.push(thread::spawn(move || {
                            let mut req_buf = [0u8; 512];
                            let _ = sock.read(&mut req_buf);
                            if sock
                                .write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n",
                                )
                                .is_err()
                            {
                                return;
                            }
                            let mut part = Vec::with_capacity(frame.len() + 64);
                            part.extend_from_slice(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ",
                            );
                            part.extend_from_slice(frame.len().to_string().as_bytes());
                            part.extend_from_slice(b"\r\n\r\n");
                            part.extend_from_slice(&frame);
                            part.extend_from_slice(b"\r\n");
                            while !stop_conn.load(Ordering::Acquire) {
                                if sock.write_all(&part).is_err() || sock.flush().is_err() {
                                    break;
                                }
                                thread::sleep(Duration::from_millis(15));
                            }
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
            for h in handlers {
                let _ = h.join();
            }
        });

        let ctx = Context::default();
        let mut stream = MjpegStream::new();
        stream.start(format!("http://127.0.0.1:{port}/stream?gen=1"), ctx.clone());

        let mut got_frame = false;
        for _ in 0..80 {
            if stream.texture(&ctx, "test_mjpeg").is_some() {
                got_frame = true;
                break;
            }
            thread::sleep(Duration::from_millis(15));
        }
        assert!(got_frame, "Expected decoded frame from local MJPEG stream");
        assert_eq!(stream.frame_size(), Some([4, 4]));

        // Restart stream with a new URL (triggers stop_stream + retiring old worker)
        stream.start(format!("http://127.0.0.1:{port}/stream?gen=2"), ctx.clone());
        let reap_start = Instant::now();
        while !stream.retiring.is_empty() && reap_start.elapsed() < Duration::from_secs(2) {
            stream.reap_finished_workers();
            thread::sleep(Duration::from_millis(15));
        }
        assert!(
            stream.retiring.is_empty(),
            "Expected previous worker thread to exit and be reaped cleanly after restart"
        );

        drop(stream);
        stop_srv.store(true, Ordering::Release);
        let _ = server.join();
    }

    #[test]
    fn keeps_single_connection_across_slow_startup_and_slow_frame_gaps() {
        let img = image::RgbImage::from_pixel(6, 4, image::Rgb([180, 70, 40]));
        let mut jpeg_bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut jpeg_bytes), ImageFormat::Jpeg)
            .expect("encode test jpeg");

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind slow stream listener");
        let port = listener.local_addr().unwrap().port();
        listener.set_nonblocking(true).expect("set nonblocking");
        let stop_srv = Arc::new(AtomicBool::new(false));
        let stop_srv_bg = Arc::clone(&stop_srv);
        let connections = Arc::new(AtomicUsize::new(0));
        let connections_bg = Arc::clone(&connections);
        let jpeg_arc = Arc::new(jpeg_bytes);

        let server = thread::spawn(move || {
            let mut handlers = Vec::new();
            while !stop_srv_bg.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        connections_bg.fetch_add(1, Ordering::SeqCst);
                        let _ = sock.set_nonblocking(false);
                        let stop_conn = Arc::clone(&stop_srv_bg);
                        let frame = Arc::clone(&jpeg_arc);
                        handlers.push(thread::spawn(move || {
                            let mut req_buf = [0u8; 512];
                            let _ = sock.read(&mut req_buf);
                            if sock
                                .write_all(
                                    b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n",
                                )
                                .is_err()
                                || sock.flush().is_err()
                            {
                                return;
                            }
                            let mut part = Vec::with_capacity(frame.len() + 64);
                            part.extend_from_slice(
                                b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ",
                            );
                            part.extend_from_slice(frame.len().to_string().as_bytes());
                            part.extend_from_slice(b"\r\n\r\n");
                            part.extend_from_slice(&frame);
                            part.extend_from_slice(b"\r\n");

                            // Simulate camera startup latency (> 3x STREAM_READ_POLL) before frame 1
                            thread::sleep(Duration::from_millis(950));
                            if stop_conn.load(Ordering::Acquire)
                                || sock.write_all(&part).is_err()
                                || sock.flush().is_err()
                            {
                                return;
                            }
                            // Simulate slow CPU frame gap (> 2x STREAM_READ_POLL) before frame 2
                            thread::sleep(Duration::from_millis(750));
                            if !stop_conn.load(Ordering::Acquire) {
                                let _ = sock.write_all(&part);
                                let _ = sock.flush();
                            }
                            while !stop_conn.load(Ordering::Acquire) {
                                thread::sleep(Duration::from_millis(20));
                            }
                        }));
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
            for h in handlers {
                let _ = h.join();
            }
        });

        let ctx = Context::default();
        let mut stream = MjpegStream::new();
        stream.start(format!("http://127.0.0.1:{port}/slow"), ctx.clone());

        let deadline = Instant::now() + Duration::from_secs(4);
        while stream.frame_counter.load(Ordering::Relaxed) < 2 && Instant::now() < deadline {
            let _ = stream.texture(&ctx, "slow_mjpeg");
            thread::sleep(Duration::from_millis(25));
        }

        assert!(
            stream.frame_counter.load(Ordering::Relaxed) >= 2,
            "Expected >= 2 decoded frames across slow startup & frame gap, got {}",
            stream.frame_counter.load(Ordering::Relaxed)
        );
        assert_eq!(stream.frame_size(), Some([6, 4]));
        assert_eq!(
            connections.load(Ordering::SeqCst),
            1,
            "Slow startup / low-FPS stream should stay on 1 HTTP connection without reconnect-storming"
        );

        drop(stream);
        stop_srv.store(true, Ordering::Release);
        let _ = server.join();
    }

    #[test]
    fn stop_stream_aborts_trickling_http_stream_promptly() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind trickle listener");
        let port = listener.local_addr().unwrap().port();
        let connected = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::new(AtomicBool::new(false));
        let conn_srv = Arc::clone(&connected);
        let stop_srv_bg = Arc::clone(&stop_srv);

        let server = thread::spawn(move || {
            if let Ok((mut sock, _)) = listener.accept() {
                let mut req_buf = [0u8; 512];
                let _ = sock.read(&mut req_buf);
                let _ = sock.write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=frame\r\n\r\n",
                );
                let _ = sock.flush();
                conn_srv.store(true, Ordering::Release);
                // Trickle non-boundary bytes faster than STREAM_READ_POLL without ever completing a frame.
                while !stop_srv_bg.load(Ordering::Acquire) {
                    if sock.write_all(b"x").is_err() || sock.flush().is_err() {
                        break;
                    }
                    thread::sleep(Duration::from_millis(40));
                }
            }
        });

        let mut stream = MjpegStream::new();
        stream.start(format!("http://127.0.0.1:{port}/trickle"), Context::default());

        let wait_start = Instant::now();
        while !connected.load(Ordering::Acquire) && wait_start.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(10));
        }
        assert!(connected.load(Ordering::Acquire), "Client did not connect to trickling server");
        thread::sleep(Duration::from_millis(80));

        let stop_start = Instant::now();
        drop(stream);
        let elapsed = stop_start.elapsed();
        assert!(
            elapsed < Duration::from_millis(800),
            "Trickling MJPEG reader did not shut down promptly: took {elapsed:?}"
        );

        stop_srv.store(true, Ordering::Release);
        let _ = server.join();
    }
}
