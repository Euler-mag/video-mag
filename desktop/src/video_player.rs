use egui::{ColorImage, Context, TextureHandle, TextureOptions};
use gstreamer as gst;
use gstreamer::prelude::*;
use gstreamer_app as gst_app;
use gstreamer_video as gst_video;
use std::path::Path;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct VideoFirstFrame {
    pub image: ColorImage,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_s: f64,
}

/// Converts a filesystem path into a valid `file://` URI for GStreamer `uridecodebin`.
pub fn path_to_uri(path: &Path) -> Result<String, String> {
    let abs = path
        .canonicalize()
        .map_err(|e| format!("Could not resolve video path: {e}"))?;
    let s = abs
        .to_str()
        .ok_or_else(|| "Video path contains invalid UTF-8".to_string())?;
    let encoded: String = s
        .split('/')
        .map(|seg| urlencoding::encode(seg).into_owned())
        .collect::<Vec<_>>()
        .join("/");
    Ok(format!("file://{encoded}"))
}

/// Extracts the first decoded RGBA frame and metadata from a local video file using GStreamer.
pub fn extract_first_frame(path: &Path) -> Result<VideoFirstFrame, String> {
    let uri = path_to_uri(path)?;
    let pipeline = gst::Pipeline::new();
    let src = gst::ElementFactory::make("uridecodebin")
        .property("uri", &uri)
        .build()
        .map_err(|e| format!("GStreamer uridecodebin error: {e}"))?;
    let convert = gst::ElementFactory::make("videoconvert")
        .build()
        .map_err(|e| format!("GStreamer videoconvert error: {e}"))?;
    let caps = gst_video::VideoCapsBuilder::new()
        .format(gst_video::VideoFormat::Rgba)
        .build();
    let sink = gst_app::AppSink::builder()
        .caps(&caps)
        .max_buffers(2)
        .drop(false)
        .sync(false)
        .build();

    pipeline
        .add_many([&src, &convert, sink.upcast_ref()])
        .map_err(|e| format!("Pipeline add error: {e}"))?;
    convert
        .link(&sink)
        .map_err(|e| format!("Failed linking videoconvert -> appsink: {e}"))?;

    let convert_weak = convert.downgrade();
    src.connect_pad_added(move |_, src_pad| {
        let Some(convert) = convert_weak.upgrade() else {
            return;
        };
        let Some(sink_pad) = convert.static_pad("sink") else {
            return;
        };
        if sink_pad.is_linked() {
            return;
        }
        if let Some(caps) = src_pad.current_caps().or_else(|| Some(src_pad.query_caps(None))) {
            if let Some(s) = caps.structure(0) {
                if s.name().starts_with("video/") {
                    let _ = src_pad.link(&sink_pad);
                }
            }
        }
    });

    pipeline
        .set_state(gst::State::Paused)
        .map_err(|e| format!("Could not open video for preview: {e}"))?;

    let sample = sink
        .try_pull_preroll(gst::ClockTime::from_seconds(8))
        .ok_or_else(|| {
            let _ = pipeline.set_state(gst::State::Null);
            "Timed out reading first frame from video".to_string()
        })?;

    let duration_s = pipeline
        .query_duration::<gst::ClockTime>()
        .map(|d| d.nseconds() as f64 / 1e9)
        .unwrap_or(0.0);

    let (image, width, height, fps) = sample_to_color_image(&sample)?;
    let _ = pipeline.set_state(gst::State::Null);

    Ok(VideoFirstFrame {
        image,
        width,
        height,
        fps,
        duration_s,
    })
}

fn sample_to_color_image(sample: &gst::Sample) -> Result<(ColorImage, u32, u32, f64), String> {
    let caps = sample
        .caps()
        .ok_or_else(|| "Decoded sample missing video caps".to_string())?;
    let info = gst_video::VideoInfo::from_caps(caps)
        .map_err(|e| format!("Could not parse VideoInfo: {e}"))?;
    let buffer = sample
        .buffer()
        .ok_or_else(|| "Decoded sample missing buffer".to_string())?;
    let map = buffer
        .map_readable()
        .map_err(|e| format!("Could not map video buffer: {e}"))?;

    let w = info.width() as usize;
    let h = info.height() as usize;
    let stride = info.stride()[0] as usize;
    let row_bytes = w.checked_mul(4).ok_or_else(|| "Video width overflow".to_string())?;
    let total_bytes = row_bytes
        .checked_mul(h)
        .ok_or_else(|| "Video frame size overflow".to_string())?;
    let data = map.as_slice();

    if w == 0 || h == 0 {
        return Err("Decoded video frame has zero dimensions".to_string());
    }

    let rgba: Vec<u8> = if stride == row_bytes {
        if data.len() < total_bytes {
            return Err("Decoded video buffer shorter than expected".to_string());
        }
        data[..total_bytes].to_vec()
    } else {
        if stride < row_bytes {
            return Err("Invalid video row stride".to_string());
        }
        let mut packed = Vec::with_capacity(total_bytes);
        for row in 0..h {
            let start = row * stride;
            let end = start + row_bytes;
            if end > data.len() {
                return Err("Decoded video buffer truncated mid-frame".to_string());
            }
            packed.extend_from_slice(&data[start..end]);
        }
        packed
    };

    let fps_frac = info.fps();
    let fps = if fps_frac.denom() > 0 && fps_frac.numer() > 0 {
        fps_frac.numer() as f64 / fps_frac.denom() as f64
    } else {
        30.0
    };

    let img = ColorImage::from_rgba_unmultiplied([w, h], &rgba);
    Ok((img, info.width(), info.height(), fps))
}

#[derive(Default)]
struct SharedFrame {
    seq: u64,
    image: Option<ColorImage>,
    width: u32,
    height: u32,
    fps: f64,
}

/// Embedded GStreamer video player rendering RGBA frames directly into an egui GPU texture.
pub struct GstClipPlayer {
    pub title: String,
    pub filename: String,
    pub gain: Option<u32>,
    pipeline: gst::Pipeline,
    shared: Arc<Mutex<SharedFrame>>,
    eos: Arc<AtomicBool>,
    error: Arc<Mutex<Option<String>>>,
    texture: Option<TextureHandle>,
    uploaded_seq: u64,
    prerolled: bool,
    want_playing: bool,
    applied_rate: f64,
    pending_seek: Option<(f64, f64, bool)>,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
    pub duration_s: f64,
}

impl GstClipPlayer {
    pub fn open(
        title: String,
        filename: String,
        url: String,
        gain: Option<u32>,
        ctx: Context,
    ) -> Result<Self, String> {
        let pipeline = gst::Pipeline::new();
        let src = gst::ElementFactory::make("uridecodebin")
            .property("uri", &url)
            .build()
            .map_err(|e| format!("Failed creating uridecodebin: {e}"))?;
        let convert = gst::ElementFactory::make("videoconvert")
            .build()
            .map_err(|e| format!("Failed creating videoconvert: {e}"))?;
        let caps = gst_video::VideoCapsBuilder::new()
            .format(gst_video::VideoFormat::Rgba)
            .build();
        let sink = gst_app::AppSink::builder()
            .caps(&caps)
            .max_buffers(2)
            .drop(true)
            .sync(true)
            .build();

        pipeline
            .add_many([&src, &convert, sink.upcast_ref()])
            .map_err(|e| format!("Failed building pipeline: {e}"))?;
        convert
            .link(&sink)
            .map_err(|e| format!("Failed linking videoconvert -> appsink: {e}"))?;

        let convert_weak = convert.downgrade();
        src.connect_pad_added(move |_, src_pad| {
            let Some(convert) = convert_weak.upgrade() else {
                return;
            };
            let Some(sink_pad) = convert.static_pad("sink") else {
                return;
            };
            if sink_pad.is_linked() {
                return;
            }
            if let Some(caps) = src_pad.current_caps().or_else(|| Some(src_pad.query_caps(None))) {
                if let Some(s) = caps.structure(0) {
                    if s.name().starts_with("video/") {
                        let _ = src_pad.link(&sink_pad);
                    }
                }
            }
        });

        let shared = Arc::new(Mutex::new(SharedFrame::default()));
        let frame_seq = Arc::new(AtomicU64::new(0));
        let eos = Arc::new(AtomicBool::new(false));
        let error = Arc::new(Mutex::new(None));

        let push_sample = {
            let shared = Arc::clone(&shared);
            let frame_seq = Arc::clone(&frame_seq);
            let ctx = ctx.clone();
            move |sample: gst::Sample| {
                if let Ok((img, w, h, fps)) = sample_to_color_image(&sample) {
                    let seq = frame_seq.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Ok(mut guard) = shared.lock() {
                        guard.seq = seq;
                        guard.image = Some(img);
                        guard.width = w;
                        guard.height = h;
                        guard.fps = fps;
                    }
                    ctx.request_repaint();
                }
            }
        };

        let push_preroll = push_sample.clone();
        let eos_cb = Arc::clone(&eos);
        let ctx_eos = ctx.clone();

        sink.set_callbacks(
            gst_app::AppSinkCallbacks::builder()
                .new_preroll(move |appsink| {
                    if let Ok(sample) = appsink.pull_preroll() {
                        push_preroll(sample);
                    }
                    Ok(gst::FlowSuccess::Ok)
                })
                .new_sample(move |appsink| {
                    if let Ok(sample) = appsink.pull_sample() {
                        push_sample(sample);
                    }
                    Ok(gst::FlowSuccess::Ok)
                })
                .eos(move |_| {
                    eos_cb.store(true, Ordering::Relaxed);
                    ctx_eos.request_repaint();
                })
                .build(),
        );

        // Start in PAUSED so the first frame prerolls immediately and displays cleanly!
        pipeline
            .set_state(gst::State::Paused)
            .map_err(|e| format!("Failed starting clip player for {filename}: {e}"))?;

        Ok(Self {
            title,
            filename,
            gain,
            pipeline,
            shared,
            eos,
            error,
            texture: None,
            uploaded_seq: 0,
            prerolled: false,
            want_playing: false,
            applied_rate: 1.0,
            pending_seek: None,
            width: 0,
            height: 0,
            fps: 30.0,
            duration_s: 0.0,
        })
    }

    pub fn poll_bus(&mut self) {
        if let Some(bus) = self.pipeline.bus() {
            while let Some(msg) = bus.pop() {
                match msg.view() {
                    gst::MessageView::Error(err) => {
                        if let Ok(mut guard) = self.error.lock() {
                            *guard = Some(format!("{}", err.error()));
                        }
                    }
                    gst::MessageView::Eos(_) => {
                        self.eos.store(true, Ordering::Relaxed);
                    }
                    gst::MessageView::AsyncDone(_) => {
                        self.prerolled = true;
                    }
                    _ => {}
                }
            }
        }
        if self.duration_s <= 0.0 {
            if let Some(dur) = self.pipeline.query_duration::<gst::ClockTime>() {
                self.duration_s = dur.nseconds() as f64 / 1e9;
            }
        }
        if let Ok(guard) = self.shared.lock() {
            if guard.width > 0 {
                self.width = guard.width;
                self.height = guard.height;
                if guard.fps > 1.0 {
                    self.fps = guard.fps;
                }
                if guard.seq > 0 {
                    self.prerolled = true;
                }
            }
        }

        // Flush any seek/rate that was requested before uridecodebin finished prerolling
        if self.prerolled {
            if let Some((pos, rate, accurate)) = self.pending_seek.take() {
                self.execute_seek(pos, rate, accurate);
                if self.want_playing {
                    let _ = self.pipeline.set_state(gst::State::Playing);
                }
            }
        }
    }

    #[cfg(test)]
    pub fn has_decoded_frame(&self) -> bool {
        self.shared
            .lock()
            .map(|g| g.seq > 0)
            .unwrap_or(false)
    }

    pub fn set_playing(&mut self, playing: bool) {
        self.want_playing = playing;
        let target = if playing {
            self.eos.store(false, Ordering::Relaxed);
            gst::State::Playing
        } else {
            gst::State::Paused
        };
        let _ = self.pipeline.set_state(target);
    }

    pub fn seek(&mut self, pos_s: f64, rate: f64) {
        self.seek_with_mode(pos_s, rate, true);
    }

    pub fn seek_fast(&mut self, pos_s: f64, rate: f64) {
        self.seek_with_mode(pos_s, rate, false);
    }

    fn seek_with_mode(&mut self, pos_s: f64, rate: f64, accurate: bool) {
        let clamped = pos_s.max(0.0);
        let rate = rate.clamp(0.1, 4.0);
        self.eos.store(false, Ordering::Relaxed);
        if !self.prerolled {
            self.pending_seek = Some((clamped, rate, accurate));
            return;
        }
        self.execute_seek(clamped, rate, accurate);
    }

    fn execute_seek(&mut self, pos_s: f64, rate: f64, accurate: bool) {
        let pos = gst::ClockTime::from_nseconds((pos_s * 1e9) as u64);
        let flags = if accurate {
            gst::SeekFlags::FLUSH | gst::SeekFlags::ACCURATE
        } else {
            gst::SeekFlags::FLUSH | gst::SeekFlags::KEY_UNIT
        };
        if self
            .pipeline
            .seek(
                rate,
                flags,
                gst::SeekType::Set,
                pos,
                gst::SeekType::None,
                gst::ClockTime::NONE,
            )
            .is_ok()
        {
            self.applied_rate = rate;
        } else {
            self.pending_seek = Some((pos_s, rate, accurate));
        }
    }

    pub fn position_s(&self) -> f64 {
        self.pipeline
            .query_position::<gst::ClockTime>()
            .map(|p| p.nseconds() as f64 / 1e9)
            .unwrap_or(0.0)
    }

    pub fn is_eos(&self) -> bool {
        self.eos.load(Ordering::Relaxed)
    }

    pub fn last_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }

    pub fn texture(&mut self, ctx: &Context) -> Option<&TextureHandle> {
        let maybe_img = if let Ok(mut guard) = self.shared.lock() {
            if guard.width > 0 {
                self.width = guard.width;
                self.height = guard.height;
                if guard.fps > 1.0 {
                    self.fps = guard.fps;
                }
                if guard.seq > 0 {
                    self.prerolled = true;
                }
            }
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
            let name = format!("gst-clip-{}", self.filename);
            match &mut self.texture {
                Some(tex) => tex.set(img, TextureOptions::LINEAR),
                None => {
                    self.texture = Some(ctx.load_texture(name, img, TextureOptions::LINEAR));
                }
            }
        }
        self.texture.as_ref()
    }
}

impl Drop for GstClipPlayer {
    fn drop(&mut self) {
        let _ = self.pipeline.set_state(gst::State::Null);
    }
}

/// Coordinates multiple `GstClipPlayer` instances (e.g. stabilized original + 3 amplified gains)
/// so they play, pause, loop, step, and scrub in tight synchronization.
pub struct SyncVideoGroup {
    pub job_id: String,
    pub clips: Vec<GstClipPlayer>,
    pub playing: bool,
    pub looping: bool,
    pub rate: f64,
    pub position_s: f64,
    pub duration_s: f64,
    last_drift_check: Instant,
    last_seek_at: Instant,
    last_scrub_at: Instant,
}

impl SyncVideoGroup {
    pub fn new() -> Self {
        let past = Instant::now() - Duration::from_secs(5);
        Self {
            job_id: String::new(),
            clips: Vec::new(),
            playing: false,
            looping: true,
            rate: 1.0,
            position_s: 0.0,
            duration_s: 0.0,
            last_drift_check: past,
            last_seek_at: past,
            last_scrub_at: past,
        }
    }

    pub fn clear(&mut self) {
        self.clips.clear();
        self.job_id.clear();
        self.playing = false;
        self.position_s = 0.0;
        self.duration_s = 0.0;
    }

    /// Ensures the player group contains all specified clips (adding any newly completed gains
    /// without interrupting existing clips, or resetting if job_id changed).
    pub fn sync_clips(
        &mut self,
        job_id: &str,
        desired: &[(String, String, String, Option<u32>)],
        ctx: &Context,
    ) {
        if self.job_id != job_id {
            self.clear();
            self.job_id = job_id.to_string();
        }

        for (title, filename, url, gain) in desired {
            if let Some(existing) = self.clips.iter_mut().find(|c| c.filename == *filename) {
                existing.title = title.clone();
                continue;
            }
            if let Ok(mut player) = GstClipPlayer::open(
                title.clone(),
                filename.clone(),
                url.clone(),
                *gain,
                ctx.clone(),
            ) {
                if self.position_s > 0.0 || (self.rate - 1.0).abs() > 0.01 {
                    player.seek(self.position_s, self.rate);
                }
                if self.playing {
                    player.set_playing(true);
                }
                self.clips.push(player);
            }
        }
    }

    pub fn tick(&mut self, ctx: &Context) {
        if self.clips.is_empty() {
            return;
        }
        for clip in &mut self.clips {
            clip.poll_bus();
        }
        if let Some(first) = self.clips.first() {
            if first.duration_s > 0.0 {
                self.duration_s = first.duration_s;
            }
            if self.playing && self.last_seek_at.elapsed() >= Duration::from_millis(80) {
                self.position_s = first.position_s();
            }
        }

        if self.playing {
            let master_eos = self.clips.first().map(|c| c.is_eos()).unwrap_or(false);
            if master_eos {
                if self.looping {
                    self.seek_all(0.0);
                    self.set_playing(true);
                } else {
                    self.set_playing(false);
                }
            } else if self.last_seek_at.elapsed() >= Duration::from_millis(450)
                && self.last_drift_check.elapsed() >= Duration::from_millis(600)
            {
                self.last_drift_check = Instant::now();
                let master_pos = self.position_s;
                for clip in self.clips.iter_mut().skip(1) {
                    if !clip.prerolled {
                        continue;
                    }
                    let drift = (clip.position_s() - master_pos).abs();
                    if drift > 0.12 {
                        clip.seek(master_pos, self.rate);
                    }
                }
            }
            ctx.request_repaint_after(Duration::from_millis(16));
        }
    }

    pub fn set_playing(&mut self, play: bool) {
        self.playing = play;
        if play {
            let any_eos = self.clips.iter().any(|c| c.is_eos());
            let near_end = self.duration_s > 0.0 && self.position_s >= self.duration_s - 0.05;
            let rate_mismatch = self
                .clips
                .iter()
                .any(|c| (c.applied_rate - self.rate).abs() > 0.01);
            if any_eos || near_end {
                self.seek_all(0.0);
            } else if rate_mismatch {
                self.seek_all(self.position_s);
            }
        }
        for clip in &mut self.clips {
            clip.set_playing(play);
        }
    }

    pub fn seek_all(&mut self, pos_s: f64) {
        let clamped = if self.duration_s > 0.0 {
            pos_s.clamp(0.0, self.duration_s)
        } else {
            pos_s.max(0.0)
        };
        self.position_s = clamped;
        self.last_seek_at = Instant::now();
        for clip in &mut self.clips {
            clip.seek(clamped, self.rate);
        }
    }

    /// Lightweight throttled key-unit scrub for smooth live slider dragging.
    pub fn scrub_all(&mut self, pos_s: f64) {
        let clamped = if self.duration_s > 0.0 {
            pos_s.clamp(0.0, self.duration_s)
        } else {
            pos_s.max(0.0)
        };
        self.position_s = clamped;
        if self.last_scrub_at.elapsed() >= Duration::from_millis(40) {
            self.last_scrub_at = Instant::now();
            self.last_seek_at = Instant::now();
            for clip in &mut self.clips {
                clip.seek_fast(clamped, self.rate);
            }
        }
    }

    pub fn set_rate(&mut self, rate: f64) {
        self.rate = rate.clamp(0.25, 2.0);
        let pos = self.position_s;
        self.last_seek_at = Instant::now();
        for clip in &mut self.clips {
            clip.seek(pos, self.rate);
        }
    }

    pub fn step_frames(&mut self, delta: i32) {
        self.set_playing(false);
        let fps = self
            .clips
            .first()
            .map(|c| c.fps)
            .filter(|f| *f > 1.0)
            .unwrap_or(30.0);
        let next = self.position_s + (delta as f64) / fps;
        self.seek_all(next);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    #[test]
    fn gstreamer_extracts_first_frame_and_metadata_from_mp4() {
        gst::init().expect("gst init");
        let tmp = std::env::temp_dir().join("videomag_gst_test.mp4");
        let status = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1.0:size=320x180:rate=30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                tmp.to_str().unwrap(),
            ])
            .status()
            .expect("ffmpeg must be installed");
        assert!(status.success(), "ffmpeg failed generating test video");

        let frame = extract_first_frame(&tmp).expect("extract_first_frame succeeded");
        assert_eq!(frame.width, 320);
        assert_eq!(frame.height, 180);
        assert_eq!(frame.image.size, [320, 180]);
        assert!((frame.fps - 30.0).abs() < 1.0);
        assert!(frame.duration_s >= 0.8);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn path_to_uri_encodes_spaces() {
        let tmp = std::env::temp_dir().join("videomag space test.txt");
        std::fs::write(&tmp, b"ok").unwrap();
        let uri = path_to_uri(&tmp).unwrap();
        assert!(uri.starts_with("file:///"));
        assert!(uri.contains("videomag%20space%20test.txt"));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn sync_video_group_prerolled_seek_and_eos_replay() {
        gst::init().expect("gst init");
        let tmp = std::env::temp_dir().join("videomag_sync_group_test.mp4");
        let status = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=0.6:size=160x120:rate=30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                tmp.to_str().unwrap(),
            ])
            .status()
            .expect("ffmpeg must be installed");
        assert!(status.success());

        let uri = path_to_uri(&tmp).unwrap();
        let ctx = Context::default();
        let mut group = SyncVideoGroup::new();
        group.looping = false;
        group.rate = 1.5;
        group.sync_clips(
            "job1",
            &[
                ("Original".into(), "orig.mp4".into(), uri.clone(), None),
                ("EVM 5x".into(), "evm_5x.mp4".into(), uri.clone(), Some(5)),
            ],
            &ctx,
        );
        assert_eq!(group.clips.len(), 2);

        // Wait for preroll and pending rate seek to flush
        for _ in 0..30 {
            group.tick(&ctx);
            if group.clips.iter().all(|c| c.has_decoded_frame()) && group.duration_s > 0.0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(group.duration_s >= 0.4);
        assert!(group.clips.iter().all(|c| c.last_error().is_none()));

        // Play to EOS (looping = false), then verify Play again replays from 0
        group.set_playing(true);
        for _ in 0..40 {
            group.tick(&ctx);
            if !group.playing {
                break;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
        assert!(!group.playing, "Non-looping playback should stop at EOS");

        group.set_playing(true);
        assert!(group.playing);
        assert!(
            group.position_s < 0.1,
            "Replay after EOS should seek back to start, got {}",
            group.position_s
        );

        group.clear();
        let _ = std::fs::remove_file(&tmp);
    }
}
