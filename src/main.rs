// Release builds use the GUI subsystem, so Windows does not open a console
// window behind the application. Debug builds keep the console for logging.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod engine;
mod uci_engine;

use app::RustChessMoveApp;
use std::fmt::Arguments;

/// Shows an error to the user. Because the release build has no console, a
/// native message box is the only way to make startup failures and crashes visible.
#[cfg(windows)]
#[allow(unsafe_code, reason = "FFI call to the Win32 MessageBoxW, see the SAFETY comment below")]
fn report_error(args: Arguments<'_>) {
    use std::ffi::c_void;
    use std::fmt::Write as _;

    const MB_ICONERROR: u32 = 0x10;
    /// Null-terminated UTF-16 encoding of `"RustChessMove"`, precomputed at compile time.
    const CAPTION: [u16; 14] = [
        u16::from(b'R'),
        u16::from(b'u'),
        u16::from(b's'),
        u16::from(b't'),
        u16::from(b'C'),
        u16::from(b'h'),
        u16::from(b'e'),
        u16::from(b's'),
        u16::from(b's'),
        u16::from(b'M'),
        u16::from(b'o'),
        u16::from(b'v'),
        u16::from(b'e'),
        0,
    ];

    #[link(name = "user32")]
    unsafe extern "system" {
        fn MessageBoxW(
            hwnd: *mut c_void,
            text: *const u16,
            caption: *const u16,
            kind: u32,
        ) -> i32;
    }

    struct WideBuf(Vec<u16>);
    impl std::fmt::Write for WideBuf {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            self.0.extend(s.encode_utf16());
            Ok(())
        }
    }

    let mut text = WideBuf(Vec::with_capacity(128));
    let _ = text.write_fmt(args);
    text.0.push(0);

    // SAFETY: both pointers refer to valid NUL-terminated UTF-16 strings that
    // stay alive for the whole duration of the call; a null owner window is allowed.
    unsafe {
        MessageBoxW(std::ptr::null_mut(), text.0.as_ptr(), CAPTION.as_ptr(), MB_ICONERROR);
    }
}

#[cfg(not(windows))]
fn report_error(args: Arguments<'_>) {
    eprintln!("{args}");
}

fn main() -> eframe::Result<()> {
    // The release profile uses `panic = "abort"`; without this hook a crash
    // would close the window with no explanation at all.
    std::panic::set_hook(Box::new(|info| {
        report_error(format_args!("RustChessMove crashed:\n\n{info}"));
    }));

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([500.0, 790.0])
            .with_min_inner_size([380.0, 480.0])
            .with_title("RustChessMove"),
        ..Default::default()
    };

    let result = eframe::run_native(
        "RustChessMove",
        native_options,
        Box::new(|cc| Ok(Box::new(RustChessMoveApp::new(cc)))),
    );
    if let Err(err) = &result {
        report_error(format_args!("RustChessMove could not start:\n\n{err}"));
    }
    result
}