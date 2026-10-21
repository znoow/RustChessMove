mod app;
mod engine;

use app::RustChessMoveApp;

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 680.0])
            .with_min_inner_size([750.0, 580.0])
            .with_title("RustChessMove"),
        ..Default::default()
    };

    eframe::run_native(
        "RustChessMove",
        native_options,
        Box::new(|cc| Ok(Box::new(RustChessMoveApp::new(cc)))),
    )
}
