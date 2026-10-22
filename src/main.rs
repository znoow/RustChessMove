// Release builds use the GUI subsystem, so Windows does not open a console
// window behind the application. Debug builds keep the console for logging.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod engine;
mod uci_engine;

use app::RustChessMoveApp;

/// Shows an error to the user. Because the release build has no console, a
/// native message box is the only way to make startup failures and crashes visible.
#[cfg(windows)]
fn report_error(message: &str) {
    use std::ffi::c_void;

    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(
            hwnd: *mut c_void,
            text: *const u16,
            caption: *const u16,
            kind: u32,
        ) -> i32;
    }

    fn wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    let text = wide(message);
    let caption = wide("RustChessMove");
    const MB_ICONERROR: u32 = 0x10;
    // SAFETY: both pointers refer to valid NUL-terminated UTF-16 strings that
    // stay alive for the whole duration of the call; a null owner window is allowed.
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            text.as_ptr(),
            caption.as_ptr(),
            MB_ICONERROR,
        );
    }
}

#[cfg(not(windows))]
fn report_error(message: &str) {
    eprintln!("{message}");
}

fn main() -> eframe::Result<()> {
    // The release profile uses `panic = "abort"`; without this hook a crash
    // would close the window with no explanation at all.
    std::panic::set_hook(Box::new(|info| {
        report_error(&format!("RustChessMove crashed:\n\n{info}"));
    }));

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 680.0])
            .with_min_inner_size([750.0, 580.0])
            .with_title("RustChessMove"),
        ..Default::default()
    };

    let result = eframe::run_native(
        "RustChessMove",
        native_options,
        Box::new(|cc| Ok(Box::new(RustChessMoveApp::new(cc)))),
    );

    if let Err(err) = &result {
        report_error(&format!("RustChessMove could not start:\n\n{err}"));
    }
    result
}
