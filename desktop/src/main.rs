mod api;
mod app;
mod charts;
mod mjpeg;
mod models;
mod theme;
mod video_player;
mod views;

use app::VideoMagApp;

fn main() -> eframe::Result<()> {
    gstreamer::init().expect("Failed to initialize GStreamer multimedia engine");

    let backend_url = std::env::var("VIDEO_MAG_BACKEND")
        .unwrap_or_else(|_| "http://127.0.0.1:8000".to_string());

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("VideoMag — Native Desktop Lab")
            .with_inner_size([1460.0, 920.0])
            .with_min_inner_size([1024.0, 680.0]),
        ..Default::default()
    };

    eframe::run_native(
        "VideoMag",
        native_options,
        Box::new(move |cc| Ok(Box::new(VideoMagApp::new(cc, backend_url)))),
    )
}
