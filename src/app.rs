use egui::emath::Numeric as _;
use egui::{Align2, Color32, FontId, Galley, Pos2, Rect, Sense, Vec2};
use shakmaty::fen::Fen;
use shakmaty::san::SanPlus;
use shakmaty::{
    Bitboard, Board, CastlingMode, Chess, Color, File, Move, MoveList, Piece, Position, Rank, Role,
    Setup, Square,
};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::engine::{
    ChessEngine, Progress, ProgressCallback, Score, SearchOptions, SearchResult, SearchStats, Tt,
    logical_threads, tt_mb_for,
};
use crate::native_engine::{BoardKind, NativeEngine, NativeTt};
use crate::uci_engine::{self, UciEngine};

pub struct EngineResult {
    /// Identifies the search this result belongs to, so stale results are ignored.
    search_id: u64,
    /// The position that was searched (needed to print the move in SAN).
    position: Chess,
    result: SearchResult,
    /// Name of the engine that produced the result, for example "Reckless 0.9.0".
    engine_name: String,
    /// Explains why the built-in engine had to step in for Reckless, if it did.
    note: Option<String>,
}

/// What the search thread sends to the UI.
enum EngineMessage {
    /// What the engine has found so far, to show while it is still thinking.
    Progress {
        search_id: u64,
        text: String,
    },
    Done(Box<EngineResult>),
}

/// Which engine calculates the moves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EngineKind {
    Reckless,
    /// The first built-in engine: its own search and evaluation on the shakmaty board.
    Builtin,
    /// The built-in engine on its own copy-make board, with an NNUE evaluation.
    Native,
    /// The same search and network on the gigachess board and move generator.
    Gigachess,
}

/// The engines that can answer a search, shared between the UI and the search threads.
struct Engines {
    /// Reckless executables that exist on disk, best CPU build first.
    candidates: Vec<PathBuf>,
    /// The Reckless process, kept alive between searches (`None`: not started or released).
    reckless: Mutex<Option<UciEngine>>,
    /// Transposition table of the built-in engine and its size in MiB. It is replaced by an
    /// empty one for a new game and when the thinking time (so the right size) changes.
    table: Mutex<(usize, Arc<Tt>)>,
    /// Transposition table of the native engine, created by its first search.
    native_table: Mutex<(BoardKind, usize, Option<Arc<NativeTt>>)>,
    /// Set when a new game starts: the next search tells the engines to forget the old one.
    new_game: AtomicBool,
}

/// The radio buttons that choose the engine. They wrap onto further rows when they do not fit
/// in the width of the dialog (the long names would otherwise push the dialog wider than the
/// lines drawn across it).
fn engine_choice(ui: &mut egui::Ui, kind: &mut EngineKind, reckless_available: bool) {
    const RECKLESS_TIP: &str = "Reckless is a separate program, it is not part of RustChessMove. \
         Its executables (reckless*.exe on Windows) must be in the same folder as the program \
         or in an \"engines\" folder next to it.";

    ui.horizontal_wrapped(|ui| {
        // Without this a long name would be broken inside its own button instead of moving
        // the whole button to the next row.
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);

        ui.label("Engine:");
        ui.add_enabled_ui(reckless_available, |ui| {
            ui.radio_value(kind, EngineKind::Reckless, "Reckless (needs its executables)")
                .on_hover_text(RECKLESS_TIP)
                .on_disabled_hover_text(RECKLESS_TIP);
        });
        ui.radio_value(kind, EngineKind::Native, "Efficiently Updatable Neural Network (NNUE)")
            .on_hover_text(
                "Search, move generation and a small neural-network evaluation are \
                 written for this program; it is the strongest of the built-in engines.",
            );
        ui.radio_value(kind, EngineKind::Gigachess, "Gigachess").on_hover_text(
            "The same search and neural-network evaluation as the NNUE engine, running on the \
             gigachess board and move generator.",
        );
        ui.radio_value(kind, EngineKind::Builtin, "shakmaty").on_hover_text(
            "Search and a classical hand-written evaluation (no neural network) are written \
             for this program; the chess rules and move generation come from the shakmaty crate.",
        );
    });
}

impl Engines {
    fn new(candidates: Vec<PathBuf>, tt_mb: usize) -> Self {
        Self {
            candidates,
            reckless: Mutex::new(None),
            table: Mutex::new((tt_mb, Arc::new(Tt::new(tt_mb)))),
            native_table: Mutex::new((BoardKind::Own, 0, None)),
            new_game: AtomicBool::new(false),
        }
    }

    /// The next search starts a new game: nothing learned in the old one is kept.
    fn request_new_game(&self) {
        self.new_game.store(true, Ordering::Relaxed);
    }

    /// Runs one search with the selected engine and returns the result, the name of the
    /// engine that produced it and a note when the built-in engine had to step in. Reckless
    /// is used when it is selected and available; if it cannot start or stops answering,
    /// the built-in engine takes over so the user always gets a move.
    fn search(
        &self,
        kind: EngineKind,
        pos: &Chess,
        options: SearchOptions,
        stop: &AtomicBool,
        progress: Option<ProgressCallback<'_>>,
    ) -> (SearchResult, String, Option<String>) {
        let new_game = self.new_game.swap(false, Ordering::Relaxed);
        let wanted_mb = tt_mb_for(options.think, options.threads);

        let mut failure = None;
        if kind == EngineKind::Reckless && !self.candidates.is_empty() {
            match self.search_reckless(pos, options, stop, progress, new_game) {
                Ok((result, name)) => return (result, name, None),
                Err(err) => failure = Some(err),
            }
        }
        let note =
            failure.map(|f| format!("Reckless was not available ({f}); used the built-in engine."));

        if kind == EngineKind::Builtin {
            let tt = {
                let mut table =
                    self.table.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if new_game || table.0 != wanted_mb {
                    *table = (wanted_mb, Arc::new(Tt::new(wanted_mb)));
                }
                Arc::clone(&table.1)
            };
            let mut engine = ChessEngine::with_options(options.think, tt, options.threads)
                .with_multi_pv(options.lines);
            if let Some(nodes) = options.nodes {
                engine = engine.with_max_nodes(nodes);
            }
            let result = engine.search_with_progress(pos, stop, progress);
            return (result, "Built-in engine".to_owned(), note);
        }

        // Native and Gigachess engines (the native one also steps in for Reckless). Their tables
        // are not interchangeable: each board hashes positions with its own keys.
        let (board, name) = if kind == EngineKind::Gigachess {
            (BoardKind::Gigachess, "Gigachess engine")
        } else {
            (BoardKind::Own, "Native engine")
        };
        let tt = {
            let mut table =
                self.native_table.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            match &table.2 {
                Some(existing) if !new_game && table.0 == board && table.1 == wanted_mb => {
                    Arc::clone(existing)
                }
                _ => {
                    let fresh = Arc::new(NativeTt::new(wanted_mb));
                    *table = (board, wanted_mb, Some(Arc::clone(&fresh)));
                    fresh
                }
            }
        };
        let mut engine = NativeEngine::with_options(options.think, tt, options.threads)
            .with_board(board)
            .with_multi_pv(options.lines);
        if let Some(nodes) = options.nodes {
            engine = engine.with_max_nodes(nodes);
        }
        let result = engine.search_with_progress(pos, stop, progress);
        (result, name.to_owned(), note)
    }

    fn search_reckless(
        &self,
        pos: &Chess,
        options: SearchOptions,
        stop: &AtomicBool,
        progress: Option<ProgressCallback<'_>>,
        new_game: bool,
    ) -> Result<(SearchResult, String), String> {
        let mut slot = self.reckless.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut error = String::new();
        if slot.is_none() {
            *slot = self.candidates.iter().find_map(|path| {
                UciEngine::start(path, options.threads).map_err(|e| error = e).ok()
            });
        }
        let Some(engine) = slot.as_mut() else {
            return Err(error);
        };
        let outcome = if new_game { engine.new_game() } else { Ok(()) }
            .and_then(|()| engine.search(pos, options, stop, progress));
        match outcome {
            Ok(result) => Ok((result, engine.name().to_owned())),
            Err(err) => {
                *slot = None; // dropping the engine kills the process
                drop(slot);
                Err(err)
            }
        }
    }

    /// Shuts Reckless down after a long pause between searches, which gives back the memory
    /// of its network and hash table. Asks for a repaint when it will be time to check again.
    fn release_idle(&self, ctx: &egui::Context) {
        let Ok(mut slot) = self.reckless.try_lock() else {
            return;
        };
        match slot.as_ref() {
            Some(engine) if engine.idle_for() >= ENGINE_IDLE_RELEASE => *slot = None,
            Some(_) => ctx.request_repaint_after(ENGINE_IDLE_RELEASE),
            None => {}
        }
    }

    fn shut_down(&self) {
        *self.reckless.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

// ---------------------------------------------------------------------------
// Rules of the manual board editor
// ---------------------------------------------------------------------------

/// Both sides must have exactly one king.
fn validate_kings(board: &Board) -> Result<(), String> {
    for color in Color::ALL {
        match board.by_piece(Role::King.of(color)).count() {
            0 => return Err(format!("Position must have exactly 1 {color:?} King!")),
            1 => {}
            _ => return Err(format!("Multiple {color:?} Kings on board!")),
        }
    }
    Ok(())
}

/// An evaluation as the user reads it: "+0.35", "mate in 3" or "mated in 2".
fn format_score(score: Score) -> String {
    match score {
        Score::Mate(n) if n > 0 => format!("mate in {n}"),
        Score::Mate(n) => format!("mated in {}", -n),
        Score::Cp(cp) => format!("{:+.2}", f64::from(cp) / 100.0),
    }
}

/// A count of nodes the way the user reads it: "512", "48k" or "3.4M".
fn format_count(count: u64) -> String {
    if count >= 1_000_000 {
        let tenths = (count + 50_000) / 100_000;
        format!("{}.{}M", tenths / 10, tenths % 10)
    } else if count >= 1_000 {
        format!("{}k", count / 1_000)
    } else {
        count.to_string()
    }
}

/// The depth of a search, with the deepest line looked at when the engine says it: "14/19".
fn format_depth(depth: u32, stats: &SearchStats) -> String {
    match stats.seldepth {
        Some(deepest) if deepest > depth => format!("{depth}/{deepest}"),
        _ => depth.to_string(),
    }
}

/// What an engine reported besides the result, ready to follow "depth .., eval ..": speed, how
/// full the hash table is and tablebase hits, each only when it is known and worth saying.
fn format_stats(stats: &SearchStats) -> String {
    let mut out = String::new();
    if let Some(nps) = stats.nps {
        let _ = write!(out, ", {} nps", format_count(nps));
    }
    if let Some(permille) = stats.hashfull {
        let _ = write!(out, ", hash {}%", permille / 10);
    }
    if let Some(hits) = stats.tbhits.filter(|&hits| hits > 0) {
        let _ = write!(out, ", {} tablebase hits", format_count(hits));
    }
    out
}

/// Nodes per second worked out from a finished search, for an engine that does not report it.
/// A search shorter than 50 ms is too short for the figure to mean anything.
fn nodes_per_second(nodes: u64, elapsed: Duration) -> Option<u64> {
    let millis = elapsed.as_millis();
    if millis < 50 {
        return None;
    }
    u64::try_from(u128::from(nodes) * 1_000 / millis).ok()
}

/// Checks whether placing a piece from the palette stays within the manual placement limits.
fn can_place_from_palette(board: &Board, piece: Piece) -> Result<(), String> {
    let (max_allowed, plural) = match piece.role {
        Role::King => (1, "kings"),
        Role::Queen => (1, "queens"),
        Role::Rook => (2, "rooks"),
        Role::Bishop => (2, "bishops"),
        Role::Knight => (2, "knights"),
        Role::Pawn => (8, "pawns"),
    };
    if board.by_piece(piece).count() < max_allowed {
        return Ok(());
    }
    Err(if piece.role == Role::King {
        format!("Multiple {:?} Kings on board!", piece.color)
    } else {
        format!("Too many {plural} from palette for {:?}", piece.color)
    })
}

/// Thinking time of the engine when the program starts.
const DEFAULT_THINK_TIME_SECS: u64 = 1;

/// Distance (points) of the rank / file labels from the edges of their square.
const COORD_MARGIN: f32 = 3.0;

/// Zoom of the board and of the palettes (percent of `BASE_BOARD_SIZE`).
const DEFAULT_BOARD_SCALE_PCT: u16 = 100;
const MIN_BOARD_SCALE_PCT: u16 = 50;
const MAX_BOARD_SCALE_PCT: u16 = 150;

/// Side of the board in pixels at 100 %. It does not depend on the window size, so
/// resizing the window never changes the board: only the zoom slider does.
const BASE_BOARD_SIZE: f32 = 480.0;

/// The zoom slider moves in steps of this many percent. Fewer distinct sizes also keep
/// the glyph cache of the piece font small.
const BOARD_SCALE_STEP_PCT: f64 = 5.0;

/// Size of the "Calculate next move" button: a bit bigger than "Flip Board" / "Reset Board".
const CALCULATE_BUTTON_WIDTH: f32 = 210.0;
const CALCULATE_BUTTON_HEIGHT: f32 = 48.0;

/// How many points the caption of the Calculate button is moved to the left of the exact centre.
const CALCULATE_CAPTION_SHIFT_LEFT: f32 = 3.0;

/// Space (points) between the "♟" icon and the "Calculate next move" text.
const CALCULATE_ICON_GAP: f32 = 3.0;

/// Below this board width the status box is placed under the Calculate button, not beside it.
const CALCULATE_ROW_MIN_WIDTH: f32 = 400.0;

/// Height of the status box. The column of buttons beside it ("Calculate next move", "Stop",
/// "Engine plays as") has the same height, so nothing moves when "Stop" appears. Long messages
/// scroll inside the box instead of making the window taller.
const STATUS_BOX_HEIGHT: f32 = 116.0;

/// Height of the buttons under the status box (Undo, Redo, FEN, Flip Board, Reset Board).
const BOARD_BUTTON_HEIGHT: f32 = 30.0;

/// Smallest width of Undo / Redo / FEN for the five board buttons to share one row. On a
/// smaller board they go on two rows.
const MIN_SMALL_BUTTON_WIDTH: f32 = 54.0;

/// Width of the "Options & Controls" dialog. It never depends on the size of the board,
/// so a control never moves under the mouse while it is being dragged.
const SETTINGS_DIALOG_WIDTH: f32 = 400.0;

/// Editable copy of the options shown in the "Options & Controls" dialog. The real
/// settings only change when the dialog is closed with "OK"; "Cancel", the X button,
/// Esc and a click outside the dialog throw the copy away.
#[derive(Clone, Copy)]
struct Settings {
    think_time_secs: u64,
    auto_move: bool,
    /// Draw an arrow for the calculated move.
    show_arrow: bool,
    engine_kind: EngineKind,
    board_scale_pct: u16,
    /// How many lines (best moves) the engine looks for.
    lines: u8,
    /// How many threads the engines search with.
    threads: usize,
}

/// Lines (best moves) the engine can be asked for, and how many it gives by default.
const MAX_LINES: u8 = 3;
const DEFAULT_LINES: u8 = 1;

/// The external engine process is shut down after this long without a search, which
/// gives back the memory of its network and hash table. It restarts on the next search.
const ENGINE_IDLE_RELEASE: Duration = Duration::from_secs(30);

/// Pieces offered by the palettes. Kings are not among them: both kings are always on the
/// board and can only be moved around, never added, replaced or removed.
const PALETTE_ROLES: [Role; 5] = [Role::Queen, Role::Rook, Role::Bishop, Role::Knight, Role::Pawn];

/// Square shown at visual position (`row`, `col`), counted from the top left of the board.
#[inline]
const fn square_at(row: u8, col: u8, flipped: bool) -> Square {
    let (rank, file) = if flipped { (row, 7 - col) } else { (7 - row, col) };
    Square::new(rank as u32 * 8 + file as u32)
}

#[inline]
fn square_at_pos(board_rect: Rect, square_size: f32, flipped: bool, pos: Pos2) -> Option<Square> {
    if !board_rect.contains(pos) {
        return None;
    }
    // `Numeric::from_f64` saturates (negative or NaN gives 0); `min(7)` covers the inclusive
    // right/bottom edge of the rectangle.
    let col = u8::from_f64(f64::from(((pos.x - board_rect.min.x) / square_size).floor())).min(7);
    let row = u8::from_f64(f64::from(((pos.y - board_rect.min.y) / square_size).floor())).min(7);
    Some(square_at(row, col, flipped))
}

/// Row and column, counted from the top left of the board, where `sq` is shown. The reverse of
/// `square_at`.
#[inline]
const fn cell_of(sq: Square, flipped: bool) -> (u8, u8) {
    let (rank, file) = (sq.rank() as u8, sq.file() as u8);
    if flipped { (rank, 7 - file) } else { (7 - rank, file) }
}

/// Colour of the arrow of the calculated move (orange).
fn move_arrow_color() -> Color32 {
    Color32::from_rgba_unmultiplied(235, 120, 20, 200)
}

/// Colour of the arrow of the rook when the calculated move is a castling (magenta, so it
/// stands out from the orange arrow of the king).
fn castle_rook_arrow_color() -> Color32 {
    Color32::from_rgba_unmultiplied(200, 40, 160, 215)
}

/// Colour of the two squares of the rook (where it stands and where it lands) when the
/// calculated move is a castling (teal, clearly different from the khaki of the king).
fn castle_rook_square_color() -> Color32 {
    Color32::from_rgba_unmultiplied(40, 130, 140, 190)
}

/// Paints an arrow from `from` to `to` (centres of squares), pointing at the destination.
fn paint_arrow(painter: &egui::Painter, from: Pos2, to: Pos2, square_size: f32, color: Color32) {
    let direction = to - from;
    let length = direction.length();
    if length < 1.0 {
        return;
    }
    let unit = direction / length;
    let head_length = square_size * 0.38;
    let head_half_width = square_size * 0.22;
    let start = from + unit * (square_size * 0.18);
    let neck = to - unit * (head_length * 0.85);
    painter.line_segment([start, neck], egui::Stroke::new(square_size * 0.13, color));
    let side = Vec2::new(-unit.y, unit.x) * head_half_width;
    let base = to - unit * head_length;
    painter.add(egui::Shape::convex_polygon(
        vec![to, base + side, base - side],
        color,
        egui::Stroke::NONE,
    ));
}

#[inline]
const fn role_order_key(role: Role) -> u8 {
    match role {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    }
}

#[inline]
const fn role_galley(galleys: &[Arc<Galley>; 6], role: Role) -> &Arc<Galley> {
    match role {
        Role::Pawn => &galleys[0],
        Role::Knight => &galleys[1],
        Role::Bishop => &galleys[2],
        Role::Rook => &galleys[3],
        Role::Queen => &galleys[4],
        Role::King => &galleys[5],
    }
}

/// Alpha of the legal-move dots: they pulse smoothly between 100% and 50% intensity (1 s down,
/// 1 s up), so a piece under a dot becomes clearly visible while the dot is faint.
#[inline]
fn pulse_alpha(time: f64) -> u8 {
    let pulse = 0.25_f64.mul_add((std::f64::consts::PI * time).cos(), 0.75);
    // `Numeric::from_f64` saturates, so the result is always a valid alpha value.
    u8::from_f64((180.0 * pulse).round())
}

struct BoardSquarePaint<'a> {
    painter: &'a egui::Painter,
    board_rect: Rect,
    square_size: f32,
    bold_offset: f32,
    coord_font: &'a FontId,
    role_galleys: &'a [Arc<Galley>; 6],
    last_move_bb: Bitboard,
    /// Both squares of the rook when the calculated move is a castling.
    castle_rook_bb: Bitboard,
    legal_dests: Bitboard,
    legal_hint_color: Color32,
    /// Square of the piece that is being dragged: the piece is drawn at the pointer instead.
    drag_source: Option<Square>,
}

#[derive(Default)]
struct BoardOrientation {
    /// Mirrored board: White's army stands on the 8th-rank side and moves down, Black's
    /// army stands on the 1st-rank side and moves up (like a screenshot taken from
    /// Black's point of view). It is detected automatically from the piece placement.
    mirrored: bool,
    /// True when the board has changed and `refresh_orientation` needs to run before rendering.
    dirty: bool,
    /// True when the board is visually flipped on screen.
    flipped: bool,
}

/// Everything the user can change by hand, to go back to it with Undo / Redo.
#[derive(Clone)]
struct Snapshot {
    board: Board,
    turn: Color,
    castling: Bitboard,
    ep_square: Option<Square>,
    last_move: Option<(Square, Square)>,
    last_castle_rook: Option<(Square, Square)>,
    mirrored: bool,
}

/// How many steps Undo can go back.
const MAX_UNDO_STEPS: usize = 200;

/// State of the "Position (FEN)" dialog.
struct FenDialog {
    text: String,
    /// Why the text could not be loaded.
    error: Option<String>,
}

pub struct RustChessMoveApp {
    // Game & Board State
    board: Board,
    turn: Color,
    /// Move the ENGINE played or suggests (source, destination). It is the only thing that
    /// gets the yellow highlight: moves made by hand never set it, and any change made
    /// to the board by the user clears it.
    last_move: Option<(Square, Square)>,
    /// When the move the ENGINE played or suggests is a castling: the square the rook leaves
    /// and the square it lands on. It is cleared together with `last_move`.
    last_castle_rook: Option<(Square, Square)>,
    /// Rook squares (corners) of the castling rights the user (or the game so far) still
    /// has. A right is only effective while the king and the rook stand on their original
    /// squares.
    castling: Bitboard,
    /// En passant target square, only known right after a move made via `apply_move`.
    ep_square: Option<Square>,
    orientation: BoardOrientation,

    // UI & Interaction state
    selected_square: Option<Square>,
    /// Cached `(selected_square, legal_moves, legal_destinations_for_selected)` so we do not
    /// re-validate the position and regenerate legal moves on every rendered frame.
    selection_cache: Option<(Square, MoveList, Bitboard)>,
    dragged_piece: Option<(Piece, Option<Square>)>, // (piece, source_square: None if from palette)
    dragged_pos: Option<Pos2>,
    /// States to go back to with Undo (the last one is the most recent), and the ones that
    /// Undo has left behind, for Redo.
    undo_stack: Vec<Snapshot>,
    redo_stack: Vec<Snapshot>,
    /// The "Position (FEN)" dialog, while it is open.
    fen_dialog: Option<FenDialog>,
    /// Zoom of the board and of the piece palettes, in percent (100 = `BASE_BOARD_SIZE`).
    board_scale_pct: u16,
    /// The "Options & Controls" dialog: `Some(edited copy)` while it is open.
    settings_dialog: Option<Settings>,

    // Engine settings
    think_time_secs: u64,
    /// How many lines (best moves) the engine looks for (1 to `MAX_LINES`).
    lines: u8,
    /// How many threads the engines search with (1 to every logical processor).
    threads: usize,
    auto_move: bool,
    /// Draw an arrow on the board for the calculated move.
    show_arrow: bool,
    engine_color: Color, // Color::Black or Color::White
    /// When the running search started (`None`: no search is running).
    calculating_since: Option<Instant>,

    // Status / Validation message
    status_message: String,

    // Engine selection
    engine_kind: EngineKind,
    engines: Arc<Engines>,

    // Async engine search
    search_id: u64,
    stop_flag: Arc<AtomicBool>,
    tx: Sender<EngineMessage>,
    rx: Receiver<EngineMessage>,
}

impl RustChessMoveApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self::with_engines(Engines::new(
            uci_engine::find_reckless_candidates(),
            tt_mb_for(Duration::from_secs(DEFAULT_THINK_TIME_SECS), logical_threads()),
        ))
    }

    fn with_engines(engines: Engines) -> Self {
        let (tx, rx) = channel();
        let engine_kind =
            if engines.candidates.is_empty() { EngineKind::Native } else { EngineKind::Reckless };

        Self {
            board: Board::default(),
            turn: Color::White,
            last_move: None,
            last_castle_rook: None,
            castling: Bitboard::CORNERS,
            ep_square: None,
            orientation: BoardOrientation::default(),
            selected_square: None,
            selection_cache: None,
            dragged_piece: None,
            dragged_pos: None,
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            fen_dialog: None,
            board_scale_pct: DEFAULT_BOARD_SCALE_PCT,
            settings_dialog: None,
            think_time_secs: DEFAULT_THINK_TIME_SECS,
            lines: DEFAULT_LINES,
            threads: logical_threads(),
            auto_move: true,
            show_arrow: true,
            engine_color: Color::Black, // Default: engine plays Black
            calculating_since: None,
            status_message: "RustChessMove ready. Move pieces or click 'Calculate next move'."
                .to_owned(),
            engine_kind,
            engines: Arc::new(engines),
            search_id: 0,
            stop_flag: Arc::new(AtomicBool::new(false)),
            tx,
            rx,
        }
    }

    const fn is_calculating(&self) -> bool {
        self.calculating_since.is_some()
    }

    /// Must be called whenever the pieces on the board change. Forgets the en
    /// passant square and cancels a running search, whose result would be stale.
    fn board_changed(&mut self) {
        self.ep_square = None;
        self.last_move = None; // an engine highlight no longer matches the position
        self.last_castle_rook = None;
        self.selection_cache = None;
        self.orientation.dirty = true;
        if self.is_calculating() {
            self.cancel_search();
            "Position changed: calculation cancelled.".clone_into(&mut self.status_message);
        }
    }

    fn cancel_search(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.search_id += 1; // anything still in flight is now stale
        self.calculating_since = None;
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            board: self.board.clone(),
            turn: self.turn,
            castling: self.castling,
            ep_square: self.ep_square,
            last_move: self.last_move,
            last_castle_rook: self.last_castle_rook,
            mirrored: self.orientation.mirrored,
        }
    }

    /// Remembers `before` as a state Undo can return to. A new change ends the Redo history.
    fn push_undo(&mut self, before: Snapshot) {
        if self.undo_stack.len() >= MAX_UNDO_STEPS {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(before);
        self.redo_stack.clear();
    }

    /// Call before every change the user makes to the position.
    fn record_undo(&mut self) {
        let before = self.snapshot();
        self.push_undo(before);
    }

    fn restore(&mut self, state: Snapshot) {
        if self.is_calculating() {
            self.cancel_search();
        }
        self.board = state.board;
        self.turn = state.turn;
        self.castling = state.castling;
        self.ep_square = state.ep_square;
        self.last_move = state.last_move;
        self.last_castle_rook = state.last_castle_rook;
        self.orientation.mirrored = state.mirrored;
        self.orientation.dirty = false;
        self.selected_square = None;
        self.selection_cache = None;
    }

    fn undo(&mut self) {
        let Some(previous) = self.undo_stack.pop() else {
            "Nothing to undo.".clone_into(&mut self.status_message);
            return;
        };
        self.redo_stack.push(self.snapshot());
        self.restore(previous);
        "Undone.".clone_into(&mut self.status_message);
    }

    fn redo(&mut self) {
        let Some(next) = self.redo_stack.pop() else {
            "Nothing to redo.".clone_into(&mut self.status_message);
            return;
        };
        self.undo_stack.push(self.snapshot());
        self.restore(next);
        "Redone.".clone_into(&mut self.status_message);
    }

    /// FEN of the position on the board, with the side to move (as a normal chess position:
    /// a mirrored board has its colors swapped).
    fn current_fen(&self) -> String {
        let (board, turn) = self.swap_if_mirrored(self.board.clone(), self.turn);
        let mut setup = Setup::empty();
        setup.board = board;
        setup.turn = turn;
        setup.castling_rights = self.effective_castling_rights();
        setup.ep_square = self.ep_square;
        Fen::try_from_setup(setup).map_or_default(|fen| fen.to_string())
    }

    /// Puts the position described by `text` (a FEN) on the board.
    fn load_fen(&mut self, text: &str) -> Result<(), String> {
        let fen: Fen = text.trim().parse().map_err(|e| format!("Not a valid FEN: {e}"))?;
        let setup = Setup::from(fen);
        validate_kings(&setup.board)?;

        self.record_undo();
        if self.is_calculating() {
            self.cancel_search();
        }
        self.board = setup.board;
        self.turn = setup.turn;
        self.castling = setup.castling_rights;
        self.ep_square = setup.ep_square;
        self.last_move = None;
        self.last_castle_rook = None;
        self.selected_square = None;
        self.selection_cache = None;
        // A FEN always describes a normal position (White moves up the board), so the
        // orientation is not guessed from where the pieces stand.
        self.orientation.mirrored = false;
        self.orientation.dirty = false;
        "Position loaded from FEN.".clone_into(&mut self.status_message);
        Ok(())
    }

    /// Lifts the piece off `sq` (if any) and ends the castling rights tied to the square.
    fn take_piece(&mut self, sq: Square) -> Option<Piece> {
        self.board_changed();
        self.note_square_vacated(sq);
        self.board.remove_piece_at(sq)
    }

    /// Puts `piece` on `sq`, replacing whatever stands there.
    fn place_piece(&mut self, sq: Square, piece: Piece) {
        self.board_changed();
        self.note_square_vacated(sq);
        self.board.set_piece_at(sq, piece);
    }

    /// Color whose army stands on the 1st-rank side of the board: White normally,
    /// Black on a mirrored board.
    const fn rank1_color(&self) -> Color {
        if self.orientation.mirrored { Color::Black } else { Color::White }
    }

    /// A mirrored board is handled as a normal one with the colors swapped (the squares
    /// stay the same, so moves can be used on the real board unchanged). Swapping twice
    /// gives the original back, so this converts in both directions.
    fn swap_if_mirrored(&self, board: Board, turn: Color) -> (Board, Color) {
        if self.orientation.mirrored { (board.into_swapped_colors(), !turn) } else { (board, turn) }
    }

    /// Records that a piece left (or was captured on) `sq`, which may end castling rights:
    /// a corner ends its own right, the king's square ends both rights of its rank.
    fn note_square_vacated(&mut self, sq: Square) {
        let lost = match sq {
            Square::E1 => Bitboard::from(Square::A1) | Bitboard::from(Square::H1),
            Square::E8 => Bitboard::from(Square::A8) | Bitboard::from(Square::H8),
            Square::A1 | Square::H1 | Square::A8 | Square::H8 => Bitboard::from(sq),
            _ => return,
        };
        self.castling &= !lost;
    }

    /// Rook squares of the castling rights that are really available on the current board.
    fn effective_castling_rights(&self) -> Bitboard {
        if self.castling.is_empty() {
            return Bitboard::EMPTY;
        }
        let c1 = self.rank1_color();
        let c8 = !c1;
        let kings = self.board.kings();
        let rooks = self.board.rooks();
        let c1_bb = self.board.by_color(c1);
        let c8_bb = self.board.by_color(c8);
        let mut valid = Bitboard::EMPTY;
        if (kings & c1_bb).contains(Square::E1) {
            valid |= rooks & c1_bb & (Bitboard::from(Square::A1) | Bitboard::from(Square::H1));
        }
        if (kings & c8_bb).contains(Square::E8) {
            valid |= rooks & c8_bb & (Bitboard::from(Square::A8) | Bitboard::from(Square::H8));
        }
        self.castling & valid
    }

    /// Detects a mirrored board from the piece placement: the army with the higher
    /// average rank is the one that starts at the top. Sparse positions (endgames) give
    /// no reliable hint, so they keep the current setting.
    fn refresh_orientation(&mut self) {
        let white_bb = self.board.by_color(Color::White);
        let black_bb = self.board.by_color(Color::Black);
        let white_count = u32::try_from(white_bb.count()).unwrap_or(0);
        let black_count = u32::try_from(black_bb.count()).unwrap_or(0);
        if white_count >= 5 && black_count >= 5 {
            let rank_sum =
                |bb: Bitboard| -> u32 { bb.into_iter().map(|sq| u32::from(sq) >> 3).sum() };
            let white_prod = rank_sum(white_bb) * black_count;
            let black_prod = rank_sum(black_bb) * white_count;
            let diff = white_prod.abs_diff(black_prod);
            if 2 * diff >= 3 * white_count * black_count {
                let mirrored = white_prod > black_prod;
                if mirrored != self.orientation.mirrored {
                    // The cached legal moves were generated for the other orientation.
                    self.orientation.mirrored = mirrored;
                    self.selection_cache = None;
                }
            }
        }
        self.orientation.dirty = false;
    }

    /// The rank on which a pawn of `color` has reached its last rank and has to be
    /// replaced (promoted): the side of the board opposite to where its army stands.
    /// Normally White promotes on rank 8 and Black on rank 1; on a mirrored board it is
    /// the other way round. Flipping the board on screen never changes it.
    fn promotion_rank(&self, color: Color) -> Rank {
        if color == self.rank1_color() { Rank::Eighth } else { Rank::First }
    }

    /// True when `sq` holds a pawn standing on the last rank of its own color.
    fn is_pawn_on_last_rank(&self, sq: Square) -> bool {
        matches!(
            self.board.piece_at(sq),
            Some(Piece { color, role: Role::Pawn }) if sq.rank() == self.promotion_rank(color)
        )
    }

    /// Dropping a palette piece of the same color on a pawn that stands on its last
    /// rank replaces that pawn. Any piece but a king is allowed, including another
    /// pawn, and the usual palette limits do not apply (promotion may create extra
    /// queens, rooks...). The number of pawns can only stay equal or decrease, so a
    /// color never ends up with more than 8 pawns.
    fn try_promote_from_palette(&mut self, target: Square, piece: Piece) -> bool {
        if piece.role == Role::King || !self.is_pawn_on_last_rank(target) {
            return false;
        }
        if self.board.piece_at(target).map(|p| p.color) != Some(piece.color) {
            return false;
        }
        self.board_changed();
        self.board.set_piece_at(target, piece);
        self.status_message =
            format!("Pawn on {target:?} replaced with {:?} {:?}.", piece.color, piece.role);
        true
    }

    /// Convert board into current shakmaty Chess position if valid
    fn current_chess_position(&self) -> Result<Chess, String> {
        self.position_for(self.turn)
    }

    /// Like `current_chess_position`, but with `turn` to move. This lets the legal moves of
    /// the side that is not on turn be shown and played (the turn then passes to the other
    /// side). Fails, as any setup does, when the side that would not be on turn is in check.
    fn position_for(&self, turn: Color) -> Result<Chess, String> {
        validate_kings(&self.board)?;

        if (self.board.pawns() & Bitboard::BACKRANKS).any() {
            return Err(
                "A pawn is on its last rank. Drag a piece from the Palette onto it to replace it."
                    .to_owned(),
            );
        }

        // An en passant capture is only possible for the side that is really on turn.
        let ep_square = if turn == self.turn { self.ep_square } else { None };
        let (board, turn) = self.swap_if_mirrored(self.board.clone(), turn);
        let castling_rights = self.effective_castling_rights();

        let build = |ep_square| -> Option<Chess> {
            let mut setup = Setup::empty();
            setup.board = board.clone();
            setup.turn = turn;
            setup.castling_rights = castling_rights;
            setup.ep_square = ep_square;
            setup.position::<Chess>(CastlingMode::Standard).ok()
        };

        // A stale en passant square must never make the position unusable; only retry when
        // `ep_square` was `Some`, avoiding a duplicate validation when it was already `None`.
        build(ep_square).or_else(|| ep_square.and_then(|_| build(None))).ok_or_else(|| {
            "Illegal position on chess board! Check piece placements or invalid checks.".to_owned()
        })
    }

    /// The side whose king is checkmated on the board, if any. Each side is tried as the one
    /// to move: the checkmated side is always a valid "side to move", whoever's turn it is.
    fn checkmated_side(&self) -> Option<Color> {
        Color::ALL
            .into_iter()
            .find(|&color| self.position_for(color).is_ok_and(|pos| pos.is_checkmate()))
    }

    /// The side whose king is in check (but not checkmated) on the board, if any. Only a
    /// side that is to move can stand in check, so each side is tried as the one to move;
    /// with both kings in check no side qualifies and the position is simply illegal.
    fn checked_side(&self) -> Option<Color> {
        Color::ALL
            .into_iter()
            .find(|&color| self.position_for(color).is_ok_and(|pos| pos.is_check()))
    }

    /// Trigger calculation in background thread strictly when 'Calculate next move' is clicked
    fn calculate_next_move(&mut self, ctx: &egui::Context) {
        if self.is_calculating() {
            return;
        }

        // A checkmate is the end of the game: there is no move to calculate, and with the
        // mated side's king in check the position would otherwise be reported as illegal.
        if let Some(loser) = self.checkmated_side() {
            self.selection_cache = None;
            self.status_message = format!(
                "Checkmate! {:?} delivered mate - the {loser:?} king is checkmated. \
                 Game over, there is no next move to calculate.",
                !loser
            );
            return;
        }

        // A king in check must be answered by its own side first. If that is not the side
        // the engine plays, the position is illegal for the engine to move: say why instead
        // of reporting an illegal position.
        if let Some(checked) = self.checked_side()
            && checked != self.engine_color
        {
            self.selection_cache = None;
            self.status_message = format!(
                "Can not calculate a move for {engine:?}: the {checked:?} king is in check, so \
                 {checked:?} has to answer the check first. Move a {checked:?} piece yourself, \
                 or set \"Engine plays as\" to {checked:?} under the Calculate button.",
                engine = self.engine_color
            );
            return;
        }

        // Set turn strictly to engine_color for calculation
        self.turn = self.engine_color;
        self.selection_cache = None;

        let chess_pos = match self.current_chess_position() {
            Ok(pos) => pos,
            Err(err) => {
                self.status_message = format!("Error: {err}");
                return;
            }
        };

        self.search_id += 1;
        self.stop_flag = Arc::new(AtomicBool::new(false));
        let search_id = self.search_id;
        let options = SearchOptions::new(Duration::from_secs(self.think_time_secs))
            .with_lines(usize::from(self.lines))
            .with_threads(self.threads);
        let engines = Arc::clone(&self.engines);
        let stop = Arc::clone(&self.stop_flag);
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let kind = self.engine_kind;

        let spawned = std::thread::Builder::new().name("engine-search".into()).spawn(move || {
            // Every completed depth is shown in the status box while the engine still thinks.
            let on_progress = {
                let (position, tx, ctx) = (chess_pos.clone(), tx.clone(), ctx.clone());
                move |progress: &Progress| {
                    let text = format!(
                        "depth {}, eval {}{}: {}",
                        format_depth(progress.depth, &progress.stats),
                        format_score(progress.score),
                        format_stats(&progress.stats),
                        Self::format_pv(&position, &progress.pv)
                    );
                    let _ = tx.send(EngineMessage::Progress { search_id, text });
                    ctx.request_repaint();
                }
            };
            let (result, engine_name, note) =
                engines.search(kind, &chess_pos, options, &stop, Some(&on_progress));
            let done = EngineResult { search_id, position: chess_pos, result, engine_name, note };
            let _ = tx.send(EngineMessage::Done(Box::new(done)));
            // Wake the UI up so the result shows immediately, even without mouse movement.
            ctx.request_repaint();
        });

        match spawned {
            Ok(_) => {
                self.calculating_since = Some(Instant::now());
                self.status_message = format!(
                    "Calculating next move for {:?} - time limit: {} sec...",
                    self.turn, self.think_time_secs
                );
            }
            Err(err) => self.status_message = format!("Error: could not start engine: {err}"),
        }
    }

    /// Updates board state from an already validated move `m` and its resulting `next_pos`.
    fn commit_played_move(&mut self, m: Move, next_pos: &Chess) {
        self.record_undo();
        let squares = match m {
            Move::Castle { king, rook } => [king, rook],
            _ => [m.from().unwrap_or(Square::A1), m.to()],
        };
        for sq in squares {
            self.note_square_vacated(sq);
        }
        self.board_changed();
        (self.board, self.turn) = self.swap_if_mirrored(next_pos.board().clone(), next_pos.turn());
        self.ep_square = next_pos.legal_ep_square();
        self.selected_square = None;
        self.status_message = format!("Move executed: {m}");
    }

    /// Make a move on board
    fn apply_move(&mut self, m: Move) {
        self.apply_move_for(m, self.turn);
    }

    /// Makes a move of the side `mover`, even if it is not its turn; the turn then passes
    /// to the other side.
    fn apply_move_for(&mut self, m: Move, mover: Color) {
        if let Ok(pos) = self.position_for(mover)
            && let Ok(next_pos) = pos.play(m)
        {
            self.commit_played_move(m, &next_pos);
        }
    }

    /// Square the moving piece really lands on. shakmaty reports a castling move as "king
    /// takes own rook", so for castling this is the king's destination (g- or c-file).
    fn move_target(m: Move) -> Square {
        match m {
            Move::Castle { king, rook } => {
                let file = if rook > king { File::G } else { File::C };
                Square::from_coords(file, king.rank())
            }
            _ => m.to(),
        }
    }

    /// For a castling move: the square the rook leaves and the square it lands on (the
    /// d- or f-file, next to the king). `None` for every other move.
    fn castle_rook_squares(m: Move) -> Option<(Square, Square)> {
        match m {
            Move::Castle { king, rook } => {
                let file = if rook > king { File::F } else { File::D };
                Some((rook, Square::from_coords(file, king.rank())))
            }
            _ => None,
        }
    }

    /// Picks the legal move from `from` to `to`; promotions default to a queen. Castling is
    /// picked by the square the king lands on.
    fn find_legal_move(legal_moves: &MoveList, from: Square, to: Square) -> Option<Move> {
        legal_moves
            .iter()
            .filter(|m| m.from() == Some(from) && Self::move_target(**m) == to)
            .max_by_key(|m| m.promotion().map_or(0, role_order_key))
            .copied()
    }

    fn describe_result(result: &SearchResult) -> String {
        let eval = format_score(result.score);
        let depth = format_depth(result.depth, &result.stats);
        let nodes = format_count(result.nodes);
        let nps = result.stats.nps.or_else(|| nodes_per_second(result.nodes, result.elapsed));
        let extra = format_stats(&SearchStats { nps, ..result.stats });
        format!(
            "depth {depth}, eval {eval}, {nodes} nodes{extra}, thinking time {:.1}s",
            result.elapsed.as_secs_f32()
        )
    }

    /// Principal variation in SAN (first few moves only).
    fn format_pv(pos: &Chess, pv: &[Move]) -> String {
        let mut pos = pos.clone();
        let mut out = String::new();
        for (i, &m) in pv.iter().take(6).enumerate() {
            if i > 0 {
                out.push(' ');
            }
            let san = SanPlus::from_move_and_play_unchecked(&mut pos, m);
            let _ = write!(out, "{san}");
        }
        out
    }

    /// Handles a finished background search.
    fn handle_engine_result(&mut self, res: &EngineResult) {
        if res.search_id != self.search_id {
            return; // stale: the position changed or the search was cancelled
        }
        self.calculating_since = None;

        let Some(m) = res.result.best_move else {
            "Engine: No legal moves available or game ended!".clone_into(&mut self.status_message);
            return;
        };

        let san = SanPlus::from_move(res.position.clone(), m);
        let stats = format!("{}, {}", res.engine_name, Self::describe_result(&res.result));
        let mut line = Self::format_pv(&res.position, &res.result.pv);
        for (i, other) in res.result.alternatives.iter().enumerate() {
            let _ = write!(
                line,
                "\nAlternative {} ({}): {}",
                i + 2,
                format_score(other.score),
                Self::format_pv(&res.position, &other.pv)
            );
        }
        let note = res.note.as_deref().map_or_default(|n| format!("\n{n}"));

        // Either play the move on the board or only suggest it; in both cases highlight it.
        if self.auto_move {
            self.apply_move(m);
        }
        self.last_move = Some((m.from().unwrap_or(Square::A1), Self::move_target(m)));
        // A castling also moves the rook: it gets its own colours (square and arrow).
        self.last_castle_rook = Self::castle_rook_squares(m);
        self.status_message = if self.auto_move {
            format!("Engine calculated & played: {san} ({stats})\nLine: {line}{note}")
        } else {
            format!(
                "Engine calculated move: {san} ({stats}) (Highlighted on board)\nLine: {line}{note}"
            )
        };
    }

    /// Shuts the external engine down after a long pause between searches.
    fn release_idle_engine(&self, ctx: &egui::Context) {
        if !self.is_calculating() {
            self.engines.release_idle(ctx);
        }
    }

    /// Returns solid piece symbol for role
    const fn role_symbol(role: Role) -> &'static str {
        match role {
            Role::King => "♚",
            Role::Queen => "♛",
            Role::Rook => "♜",
            Role::Bishop => "♝",
            Role::Knight => "♞",
            Role::Pawn => "♟",
        }
    }

    /// Builds a pre-laid-out `Galley` for each of the 6 chess roles at `square_size`
    /// so we only lay out 6 glyphs per frame instead of up to 32.
    fn layout_role_galleys(painter: &egui::Painter, square_size: f32) -> [Arc<Galley>; 6] {
        let font = FontId::proportional((square_size * 0.88).round());
        Role::ALL.map(|role| {
            painter.layout_no_wrap(Self::role_symbol(role).to_owned(), font.clone(), Color32::WHITE)
        })
    }

    /// Draws a piece using a pre-laid-out `Galley`.
    fn draw_piece_galley(
        painter: &egui::Painter,
        center: Pos2,
        color: Color,
        galley: &Arc<Galley>,
    ) {
        const AXES: [(f32, f32); 4] = [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)];
        const DIAGONALS: [(f32, f32); 4] = [(-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (1.0, -1.0)];

        let top_left = center - galley.size() / 2.0;
        let white = color == Color::White;

        // White piece: thick black silhouette first, then the white fill on top.
        // Black piece: dark body with a subtle thin light outline.
        let (outline_color, fill_color, reach) = if white {
            (Color32::from_rgb(20, 20, 20), Color32::WHITE, 1.5)
        } else {
            (Color32::from_rgb(220, 220, 220), Color32::from_rgb(15, 15, 15), 1.0)
        };

        for &(dx, dy) in &AXES {
            painter.galley_with_override_text_color(
                top_left + Vec2::new(dx * reach, dy * reach),
                Arc::clone(galley),
                outline_color,
            );
        }
        if white {
            // Diagonals stay at a fixed 1 px offset (NOT multiplied by `reach`): at 1.5 px
            // they land ~2.1 px away and leave a ragged, shadow-like fringe around the glyph.
            for &(dx, dy) in &DIAGONALS {
                painter.galley_with_override_text_color(
                    top_left + Vec2::new(dx, dy),
                    Arc::clone(galley),
                    outline_color,
                );
            }
        }
        painter.galley_with_override_text_color(top_left, Arc::clone(galley), fill_color);
    }

    /// Draw piece with crisp filled graphics and solid White interior.
    fn draw_piece(painter: &egui::Painter, center: Pos2, piece: Piece, square_size: f32) {
        let galley = painter.layout_no_wrap(
            Self::role_symbol(piece.role).to_owned(),
            FontId::proportional((square_size * 0.88).round()),
            Color32::WHITE,
        );
        Self::draw_piece_galley(painter, center, piece.color, &galley);
    }

    /// Paints "♟ Calculate next move" centred (horizontally and vertically) on `response`.
    fn paint_calculate_caption(ui: &egui::Ui, response: &egui::Response) {
        let mut color = ui.visuals().strong_text_color();
        if !response.enabled() {
            color = ui.visuals().gray_out(color);
        }
        let font = FontId::proportional(17.0);
        let painter = ui.painter();
        let icon = painter.layout_no_wrap("♟".to_owned(), font.clone(), color);
        let text = painter.layout_no_wrap("Calculate next move".to_owned(), font, color);
        let gap = CALCULATE_ICON_GAP;
        let total_w = icon.size().x + gap + text.size().x;
        let center = response.rect.center();
        // Nudged a few pixels to the left: the visual weight of the "♟" icon otherwise makes
        // the caption look shifted to the right.
        let left = center.x - total_w / 2.0 - CALCULATE_CAPTION_SHIFT_LEFT;
        let icon_pos = egui::pos2(left, center.y - icon.size().y / 2.0);
        let text_pos = egui::pos2(left + icon.size().x + gap, center.y - text.size().y / 2.0);
        painter.galley(icon_pos, icon, color);
        painter.galley(text_pos, text, color);
    }

    /// Faux-bold text: the same glyph drawn twice, `offset` points apart horizontally.
    fn bold_text(
        painter: &egui::Painter,
        pos: egui::Pos2,
        anchor: Align2,
        text: char,
        font: FontId,
        color: Color32,
        offset: f32,
    ) {
        let galley = painter.layout_no_wrap(text.to_string(), font, color);
        let rect = anchor.anchor_size(pos, galley.size());
        painter.galley(rect.min, Arc::clone(&galley), color);
        painter.galley(rect.min + Vec2::new(offset, 0.0), galley, color);
    }

    /// Renders piece palette with direct drag & drop support
    fn render_palette(&mut self, ui: &mut egui::Ui, color: Color) {
        let scale = self.board_scale();
        ui.horizontal(|ui| {
            // The caption gets the width of the longer one, so the first tile of both
            // palettes starts at exactly the same horizontal position.
            let font = FontId::proportional(14.0);
            let text_color = ui.visuals().text_color();
            let white_galley =
                ui.painter().layout_no_wrap("White Palette: ".to_owned(), font.clone(), text_color);
            let black_galley =
                ui.painter().layout_no_wrap("Black Palette: ".to_owned(), font, text_color);
            let width = white_galley.size().x.max(black_galley.size().x);
            let galley = match color {
                Color::White => white_galley,
                Color::Black => black_galley,
            };
            // The caption cell is as tall as the tiles and the text is centred in it, so it
            // lines up vertically with the five piece tiles on its right.
            let btn_size = Vec2::splat(44.0 * scale);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(width, btn_size.y), Sense::hover());
            let text_pos = egui::pos2(rect.min.x, rect.center().y - galley.size().y / 2.0);
            ui.painter().galley(text_pos, galley, text_color);

            // Mirror images of each other: Black pieces on light squares, White
            // pieces on dark squares. The tile itself is the button, so there is no
            // second rectangle drawn around the glyph.
            let (glyph_color, tile_color) = if color == Color::White {
                (Color32::WHITE, Color32::from_gray(40))
            } else {
                (Color32::BLACK, Color32::from_gray(200))
            };
            let btn_font = FontId::proportional((28.0 * scale).round());
            let stroke = egui::Stroke::new(1.0, Color32::from_gray(110));

            let (primary_down, interact_pos) =
                ui.input(|i| (i.pointer.primary_down(), i.pointer.interact_pos()));

            for role in PALETTE_ROLES {
                let piece = role.of(color);
                let piece_text = egui::RichText::new(Self::role_symbol(role))
                    .font(btn_font.clone())
                    .color(glyph_color);

                let piece_btn = ui.add(
                    egui::Button::new(piece_text)
                        .fill(tile_color)
                        .stroke(stroke)
                        .min_size(btn_size)
                        .sense(Sense::click_and_drag()),
                );

                // Direct Drag & Drop or Click from palette (left mouse button only)
                if (piece_btn.drag_started_by(egui::PointerButton::Primary)
                    || piece_btn.clicked()
                    || (piece_btn.is_pointer_button_down_on() && primary_down))
                    && self.dragged_piece.is_none()
                {
                    self.dragged_piece = Some((piece, None));
                    self.selected_square = None;
                    self.selection_cache = None;
                    if let Some(pos) = interact_pos {
                        self.dragged_pos = Some(pos);
                    }
                    self.status_message =
                        format!("Dragging {:?} {:?} from palette.", piece.color, piece.role);
                }
            }

            if let Some((p, None)) = self.dragged_piece
                && p.color == color
                && ui.button("X Cancel").clicked()
            {
                self.dragged_piece = None;
            }
        });
    }

    /// Zoom factor of the board and palettes (1.0 = `BASE_BOARD_SIZE`).
    fn board_scale(&self) -> f32 {
        let clamped = self.board_scale_pct.clamp(MIN_BOARD_SCALE_PCT, MAX_BOARD_SCALE_PCT);
        f32::from(clamped) / 100.0
    }

    /// Updates and returns the cached `(legal_moves, legal_dests_for_selected)` for the
    /// currently selected square, avoiding position reconstruction on every frame.
    fn ensure_selection_cache(&mut self) {
        let Some(sel_sq) = self.selected_square else {
            self.selection_cache = None;
            return;
        };
        if self.selection_cache.as_ref().is_some_and(|(cached_sq, _, _)| *cached_sq == sel_sq) {
            return;
        }
        let Some(piece) = self.board.piece_at(sel_sq) else {
            self.selection_cache = None;
            return;
        };
        // Moves are generated for the color of the selected piece, whoever is on turn.
        let legal_moves = self.position_for(piece.color).map_or_default(|pos| pos.legal_moves());
        let dests: Bitboard = legal_moves
            .iter()
            .filter(|m| m.from() == Some(sel_sq))
            .copied()
            .map(Self::move_target)
            .collect();
        self.selection_cache = Some((sel_sq, legal_moves, dests));
    }

    /// Mouse input on the board: picking up, dropping, clicking and clearing pieces.
    fn handle_board_input(
        &mut self,
        response: &egui::Response,
        hovered_square: Option<Square>,
        any_released: bool,
    ) {
        // Drag start on board square
        // Only the left button drags pieces; the right button is for removing them.
        if response.drag_started_by(egui::PointerButton::Primary)
            && let Some(clicked_sq) = hovered_square
            && let Some(piece) = self.board.piece_at(clicked_sq)
        {
            // The piece stays where it is (it is only not drawn there) until it is dropped on
            // another square: lifting a piece and putting it back changes nothing.
            self.dragged_piece = Some((piece, Some(clicked_sq)));
            self.selected_square = None;
            self.selection_cache = None;
        }

        // Drag release
        if any_released && let Some((piece, src_sq)) = self.dragged_piece.take() {
            self.drop_piece(piece, src_sq, hovered_square);
        }

        // Regular clicks (Select / Move)
        if response.clicked()
            && let Some(clicked_sq) = hovered_square
        {
            self.click_square(clicked_sq);
        }

        // Secondary click / Right click to clear square
        if response.secondary_clicked()
            && let Some(clicked_sq) = hovered_square
        {
            self.remove_piece(clicked_sq);
        }
    }

    fn is_king_at(&self, sq: Square) -> bool {
        self.board.piece_at(sq).is_some_and(|p| p.role == Role::King)
    }

    /// Handles a piece released after a drag. `src` is the square it was lifted from, or
    /// `None` when it comes from a palette; `target` is the square under the pointer.
    /// A king is never removed (dropped off the board) and never replaced: it stays where
    /// it came from. So does any piece dropped on the square it came from: nothing changes.
    fn drop_piece(&mut self, piece: Piece, src: Option<Square>, target: Option<Square>) {
        if let Some(from) = src {
            if target == Some(from) {
                return;
            }
            if self.board.piece_at(from) != Some(piece) {
                "The board changed while the piece was being dragged: nothing was moved."
                    .clone_into(&mut self.status_message);
                return;
            }
        }

        let target_is_king = target.is_some_and(|sq| self.is_king_at(sq));
        if target_is_king || (target.is_none() && piece.role == Role::King) {
            "Kings can not be removed or replaced.".clone_into(&mut self.status_message);
            return;
        }

        match (target, src) {
            // Palette piece dropped on the board: check palette limits
            (Some(target_sq), None) => {
                let before = self.snapshot();
                if self.try_promote_from_palette(target_sq, piece) {
                    // Pawn on its last rank replaced, nothing else to do
                    self.push_undo(before);
                } else if let Err(err) = can_place_from_palette(&self.board, piece) {
                    self.status_message = format!("Error: {err}");
                } else {
                    self.push_undo(before);
                    self.place_piece(target_sq, piece);
                    self.status_message = format!("Placed {piece:?} on {target_sq:?}");
                }
            }
            // Freely place/reposition piece on board square
            (Some(target_sq), Some(from_sq)) => {
                self.record_undo();
                self.take_piece(from_sq);
                self.place_piece(target_sq, piece);
                self.status_message = format!("Moved {piece:?} from {from_sq:?} to {target_sq:?}");
            }
            // Released OFF-BOARD: Remove piece permanently!
            (None, Some(from_sq)) => {
                self.record_undo();
                self.take_piece(from_sq);
                self.status_message = format!("Removed {piece:?} from board.");
            }
            (None, None) => "Cancelled piece placement.".clone_into(&mut self.status_message),
        }
    }

    /// Simple left click on a square. With a piece selected, only a square marked with a
    /// green dot is accepted; a click on another piece selects that piece instead, and any
    /// other square is refused. Moving a piece anywhere needs a press and drag.
    fn click_square(&mut self, clicked_sq: Square) {
        let Some(sel_sq) = self.selected_square else {
            if self.board.piece_at(clicked_sq).is_some() {
                self.selected_square = Some(clicked_sq);
                self.ensure_selection_cache();
            }
            return;
        };

        if sel_sq == clicked_sq {
            self.selected_square = None;
            self.selection_cache = None;
            return;
        }

        let Some(selected) = self.board.piece_at(sel_sq) else {
            self.selected_square = None;
            self.selection_cache = None;
            return;
        };

        self.ensure_selection_cache();
        let found_move = self
            .selection_cache
            .as_ref()
            .and_then(|(_, moves, _)| Self::find_legal_move(moves, sel_sq, clicked_sq));

        if let Some(m) = found_move {
            self.apply_move_for(m, selected.color);
        } else if self.board.piece_at(clicked_sq).is_some() {
            // Another piece: show its moves; nothing is moved or removed.
            self.selected_square = Some(clicked_sq);
            self.selection_cache = None;
            self.ensure_selection_cache();
        } else {
            self.status_message = match self.position_for(selected.color) {
                Err(err) => format!("Illegal move: {err}"),
                Ok(_) => format!(
                    "Illegal move: {:?} {:?} can not go from {sel_sq:?} to {clicked_sq:?}. \
                     Click a square with a green dot, or press and drag the piece to move it freely.",
                    selected.color, selected.role
                ),
            };
        }
    }

    /// Right click: clears a square, except the squares of the kings.
    fn remove_piece(&mut self, sq: Square) {
        if self.is_king_at(sq) {
            "Kings can not be removed or replaced.".clone_into(&mut self.status_message);
            return;
        }
        if self.board.piece_at(sq).is_some() {
            self.record_undo();
        }
        self.take_piece(sq);
        self.status_message = format!("Removed piece from {sq:?}");
    }

    fn paint_board_square(&self, ctx: &BoardSquarePaint<'_>, row: u8, col: u8) {
        let light_square_color = Color32::from_rgb(240, 217, 181);
        let dark_square_color = Color32::from_rgb(181, 136, 99);
        let highlight_move_color = Color32::from_rgba_unmultiplied(205, 210, 106, 180);
        let selected_square_color = Color32::from_rgba_unmultiplied(100, 110, 255, 180);

        let sq = square_at(row, col, self.orientation.flipped);
        let is_light = (row + col) & 1 == 0;
        let sq_color = if is_light { light_square_color } else { dark_square_color };

        let sq_min =
            ctx.board_rect.min + Vec2::new(f32::from(col), f32::from(row)) * ctx.square_size;
        let sq_rect = Rect::from_min_size(sq_min, Vec2::splat(ctx.square_size));

        ctx.painter.rect_filled(sq_rect, 0.0, sq_color);

        if ctx.last_move_bb.contains(sq) {
            ctx.painter.rect_filled(sq_rect, 0.0, highlight_move_color);
        }
        if ctx.castle_rook_bb.contains(sq) {
            ctx.painter.rect_filled(sq_rect, 0.0, castle_rook_square_color());
        }
        if self.selected_square == Some(sq) {
            ctx.painter.rect_filled(sq_rect, 0.0, selected_square_color);
        }

        let label_color = if is_light { dark_square_color } else { light_square_color };
        let coord_margin_vec = Vec2::splat(COORD_MARGIN);
        if col == 0 {
            Self::bold_text(
                ctx.painter,
                sq_rect.min + coord_margin_vec,
                Align2::LEFT_TOP,
                sq.rank().char(),
                ctx.coord_font.clone(),
                label_color,
                ctx.bold_offset,
            );
        }
        if row == 7 {
            Self::bold_text(
                ctx.painter,
                sq_rect.max - coord_margin_vec,
                Align2::RIGHT_BOTTOM,
                sq.file().char(),
                ctx.coord_font.clone(),
                label_color,
                ctx.bold_offset,
            );
        }

        if let Some(piece) = self.board.piece_at(sq).filter(|_| ctx.drag_source != Some(sq)) {
            let galley = role_galley(ctx.role_galleys, piece.role);
            Self::draw_piece_galley(ctx.painter, sq_rect.center(), piece.color, galley);
        }

        if ctx.legal_dests.contains(sq) {
            ctx.painter.circle_filled(
                sq_rect.center(),
                ctx.square_size * 0.18,
                ctx.legal_hint_color,
            );
        }
    }

    /// Render 8x8 Chess Board. Its size comes only from the zoom slider.
    fn render_board(&mut self, ui: &mut egui::Ui) {
        let board_size = BASE_BOARD_SIZE * self.board_scale();
        let (response, painter) =
            ui.allocate_painter(Vec2::splat(board_size), Sense::click_and_drag());
        let board_rect = response.rect;
        let square_size = board_size / 8.0;
        let flipped = self.orientation.flipped;

        // Read pointer state and animation time in a single lock of `egui::Context`.
        let (pointer_pos, any_released, time) = ui.input(|i| {
            (
                i.pointer.interact_pos().or_else(|| i.pointer.latest_pos()),
                i.pointer.any_released(),
                i.time,
            )
        });
        if let Some(pos) = pointer_pos {
            self.dragged_pos = Some(pos);
        }

        let hovered_square =
            pointer_pos.and_then(|pos| square_at_pos(board_rect, square_size, flipped, pos));

        self.handle_board_input(&response, hovered_square, any_released);

        self.ensure_selection_cache();
        let legal_dests =
            self.selection_cache.as_ref().map_or(Bitboard::EMPTY, |(_, _, dests)| *dests);

        let legal_hint_color = Color32::from_rgba_unmultiplied(40, 180, 40, pulse_alpha(time));
        if legal_dests.any() {
            // Keep animating, but only while there are dots to animate.
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
        }

        let role_galleys = Self::layout_role_galleys(&painter, square_size);
        let coord_font = FontId::proportional(14.0);
        let bold_offset = 1.0 / ui.ctx().pixels_per_point();
        let last_move_bb = self
            .last_move
            .map_or(Bitboard::EMPTY, |(from, to)| Bitboard::from(from) | Bitboard::from(to));
        let castle_rook_bb = self
            .last_castle_rook
            .map_or(Bitboard::EMPTY, |(from, to)| Bitboard::from(from) | Bitboard::from(to));

        let paint_ctx = BoardSquarePaint {
            painter: &painter,
            board_rect,
            square_size,
            bold_offset,
            coord_font: &coord_font,
            role_galleys: &role_galleys,
            last_move_bb,
            castle_rook_bb,
            legal_dests,
            legal_hint_color,
            drag_source: self.dragged_piece.and_then(|(_, source)| source),
        };

        for row in 0u8..8 {
            for col in 0u8..8 {
                self.paint_board_square(&paint_ctx, row, col);
            }
        }

        // An arrow from the square of the calculated move to the square it lands on; for a
        // castling, a second arrow of another colour for the rook.
        if self.show_arrow
            && let Some((from, to)) = self.last_move
        {
            let center = |sq| {
                let (row, col) = cell_of(sq, flipped);
                board_rect.min + Vec2::new(f32::from(col) + 0.5, f32::from(row) + 0.5) * square_size
            };
            let (mut king_from, mut king_to) = (center(from), center(to));
            if let Some((rook_from, rook_to)) = self.last_castle_rook {
                // The king and the rook move along the same row, so the two arrows are
                // moved apart: the king's towards the edge of the board, the rook's
                // towards the middle of it.
                let (row, _) = cell_of(from, flipped);
                let shift = Vec2::new(0.0, if row < 4 { 0.25 } else { -0.25 }) * square_size;
                king_from -= shift;
                king_to -= shift;
                paint_arrow(
                    &painter,
                    center(rook_from) + shift,
                    center(rook_to) + shift,
                    square_size,
                    castle_rook_arrow_color(),
                );
            }
            paint_arrow(&painter, king_from, king_to, square_size, move_arrow_color());
        }

        // Render dragged piece at cursor position if currently dragging
        if let Some((drag_piece, _)) = self.dragged_piece
            && let Some(pos) = self.dragged_pos
        {
            Self::draw_piece(&painter, pos, drag_piece, square_size * 1.175);
        }
    }

    /// Whether the board already shows the starting position of a game.
    fn is_start_position(&self) -> bool {
        self.board == Board::default()
            && self.turn == Color::White
            && self.castling == Bitboard::CORNERS
            && self.ep_square.is_none()
            && self.last_move.is_none()
            && self.last_castle_rook.is_none()
            && !self.orientation.mirrored
    }

    fn reset_board(&mut self) {
        if self.is_calculating() {
            self.cancel_search();
        }
        if !self.is_start_position() {
            self.record_undo();
        }
        self.engines.request_new_game();
        self.board = Board::default();
        self.turn = Color::White;
        self.last_move = None;
        self.last_castle_rook = None;
        self.selected_square = None;
        self.selection_cache = None;
        self.castling = Bitboard::CORNERS;
        self.ep_square = None;
        self.orientation.mirrored = false;
        self.orientation.dirty = false;
        "Board reset to initial position.".clone_into(&mut self.status_message);
    }

    /// Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) for Undo / Redo, and Ctrl+V to load a FEN from the
    /// clipboard. Ignored while a dialog is open or a piece is being dragged.
    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        if self.settings_dialog.is_some()
            || self.fen_dialog.is_some()
            || self.dragged_piece.is_some()
        {
            return;
        }
        let (undo, redo, pasted) = ctx.input_mut(|input| {
            // The most specific shortcut first: Ctrl+Shift+Z would also match Ctrl+Z.
            let redo = input
                .consume_key(egui::Modifiers::COMMAND | egui::Modifiers::SHIFT, egui::Key::Z)
                || input.consume_key(egui::Modifiers::COMMAND, egui::Key::Y);
            let undo = !redo && input.consume_key(egui::Modifiers::COMMAND, egui::Key::Z);
            let pasted = input.events.iter().find_map(|event| match event {
                egui::Event::Paste(text) => Some(text.clone()),
                _ => None,
            });
            (undo, redo, pasted)
        });
        if undo {
            self.undo();
        } else if redo {
            self.redo();
        } else if let Some(text) = pasted
            && let Err(err) = self.load_fen(&text)
        {
            self.status_message = format!("Pasted text was not loaded: {err}");
        }
    }

    /// The "Position (FEN)" dialog: shows the FEN of the board, and loads a pasted one.
    fn render_fen_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut dialog) = self.fen_dialog.take() else {
            return;
        };
        let (mut load, mut close) = (false, false);

        let modal = egui::Modal::new(egui::Id::unique("fen_dialog")).show(ctx, |ui| {
            ui.set_width(SETTINGS_DIALOG_WIDTH);
            ui.heading("Position (FEN)");
            ui.separator();
            ui.add(
                egui::TextEdit::singleline(&mut dialog.text)
                    .desired_width(f32::INFINITY)
                    .hint_text("Paste a FEN here"),
            );
            if let Some(err) = &dialog.error {
                ui.colored_label(Color32::LIGHT_RED, err);
            }
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if ui.button("Copy").clicked() {
                    ui.ctx().copy_text(dialog.text.clone());
                }
                if ui.button("Load").on_hover_text("Put this position on the board").clicked() {
                    load = true;
                }
                if ui.button("Close").clicked() {
                    close = true;
                }
            });
        });
        if modal.should_close() {
            close = true;
        }

        if load {
            match self.load_fen(&dialog.text) {
                Ok(()) => close = true,
                Err(err) => dialog.error = Some(err),
            }
        }
        if !close {
            self.fen_dialog = Some(dialog);
        }
    }

    /// The options as they are right now, to start editing them in the dialog.
    const fn current_settings(&self) -> Settings {
        Settings {
            think_time_secs: self.think_time_secs,
            auto_move: self.auto_move,
            show_arrow: self.show_arrow,
            engine_kind: self.engine_kind,
            board_scale_pct: self.board_scale_pct,
            lines: self.lines,
            threads: self.threads,
        }
    }

    fn apply_settings(&mut self, s: Settings) {
        self.think_time_secs = s.think_time_secs;
        self.auto_move = s.auto_move;
        self.show_arrow = s.show_arrow;
        self.engine_kind = s.engine_kind;
        self.lines = s.lines.clamp(1, MAX_LINES);
        self.threads = s.threads.clamp(1, logical_threads());
        self.board_scale_pct = s.board_scale_pct.clamp(MIN_BOARD_SCALE_PCT, MAX_BOARD_SCALE_PCT);
    }

    /// The "Options & Controls" dialog (opened with the gear next to the title).
    fn render_settings_dialog(&mut self, ctx: &egui::Context) {
        let Some(mut draft) = self.settings_dialog else {
            return;
        };

        let reckless_available = !self.engines.candidates.is_empty();
        let (mut ok, mut cancel) = (false, false);

        let modal = egui::Modal::new(egui::Id::unique("settings_dialog")).show(ctx, |ui| {
            ui.set_width(SETTINGS_DIALOG_WIDTH);

            // Title bar with the X button on the right
            ui.horizontal(|ui| {
                ui.heading("Options & Controls");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("✖").on_hover_text("Close without saving").clicked() {
                        cancel = true;
                    }
                });
            });
            ui.separator();

            // Thinking time slider (1 to 30 seconds)
            ui.horizontal(|ui| {
                ui.label("Thinking time (seconds):");
                ui.add(egui::Slider::new(&mut draft.think_time_secs, 1..=30));
            });
            ui.add_space(5.0);

            ui.horizontal(|ui| {
                ui.label("Best moves to show:");
                ui.add(egui::Slider::new(&mut draft.lines, 1..=MAX_LINES));
            });
            ui.horizontal(|ui| {
                ui.label("Search threads:");
                ui.add(egui::Slider::new(&mut draft.threads, 1..=logical_threads())).on_hover_text(
                    "Both engines search with this many threads. More threads reach \
                         deeper in the same time, and every thread also needs its own memory \
                         (about 6 MB in Reckless). The default uses every logical processor.",
                );
            });
            ui.add_space(5.0);

            ui.checkbox(
                &mut draft.auto_move,
                "Move the piece automatically for the calculated move",
            );
            ui.checkbox(&mut draft.show_arrow, "Show an arrow for the calculated move");
            ui.add_space(10.0);

            // Which engine calculates the moves
            engine_choice(ui, &mut draft.engine_kind, reckless_available);
            if !reckless_available {
                ui.label(
                    egui::RichText::new(
                        "Reckless executables not found next to the program: the NNUE engine is used instead.",
                    )
                    .small(),
                );
            }
            ui.add_space(10.0);

            // Zoom of the board and of the White / Black palettes
            ui.horizontal(|ui| {
                ui.label("Board & palette size:");
                ui.add(
                    egui::Slider::new(
                        &mut draft.board_scale_pct,
                        MIN_BOARD_SCALE_PCT..=MAX_BOARD_SCALE_PCT,
                    )
                    .step_by(BOARD_SCALE_STEP_PCT)
                    .suffix(" %"),
                );
                if ui.small_button("Reset").clicked() {
                    draft.board_scale_pct = DEFAULT_BOARD_SCALE_PCT;
                }
            });
            ui.add_space(10.0);
            ui.separator();

            // OK / Cancel at the bottom right
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let size = Vec2::new(80.0, 28.0);
                if ui.add(egui::Button::new("Cancel").min_size(size)).clicked() {
                    cancel = true;
                }
                if ui.add(egui::Button::new("OK").min_size(size)).clicked() {
                    ok = true;
                }
            });
        });

        // Esc and a click outside the dialog also count as "Cancel"
        if modal.should_close() {
            cancel = true;
        }

        if ok {
            self.apply_settings(draft);
            self.settings_dialog = None;
        } else if cancel {
            self.settings_dialog = None;
        } else {
            self.settings_dialog = Some(draft);
        }
    }

    /// Everything under the bottom palette: the "Calculate next move" button (with "Stop"
    /// while searching) and "Engine plays as" in a column, the status box beside it, then one
    /// row of board buttons. Everything is at most as wide as the board, so the window can be
    /// as narrow as the board itself. On a small board the status box goes below the buttons
    /// instead of beside them, and the board buttons use two rows.
    fn render_action_bar(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let row_width = BASE_BOARD_SIZE * self.board_scale();
        let spacing = ui.spacing().item_spacing.x;
        let side_by_side = row_width >= CALCULATE_ROW_MIN_WIDTH;
        let calc_width = if side_by_side { CALCULATE_BUTTON_WIDTH } else { row_width };
        let status_width = if side_by_side { row_width - calc_width - spacing } else { row_width };
        let layout = if side_by_side {
            egui::Layout::left_to_right(egui::Align::TOP)
        } else {
            egui::Layout::top_down(egui::Align::Min)
        };

        ui.allocate_ui_with_layout(Vec2::new(row_width, 0.0), layout, |ui| {
            ui.vertical(|ui| self.render_calculate_column(ui, ctx, calc_width, side_by_side));
            self.render_status_box(ui, status_width);
        });

        ui.add_space(8.0);
        self.render_board_buttons(ui, row_width);
    }

    /// "Calculate next move", "Stop" (only while searching) and "Engine plays as", top to
    /// bottom. With the status box beside it, the column is as high as that box and
    /// "Engine plays as" sits at its bottom edge, below "Stop" when that is shown.
    fn render_calculate_column(
        &mut self,
        ui: &mut egui::Ui,
        ctx: &egui::Context,
        width: f32,
        side_by_side: bool,
    ) {
        // The button is drawn empty and its caption is painted by hand: the "♟" comes from a
        // fallback font whose line metrics are different from the text font, which pushed
        // the whole label off-centre inside a normal button. Icon and text are laid out
        // separately, each centred on the vertical middle of the button.
        let calculate = egui::Button::new("").min_size(Vec2::new(width, CALCULATE_BUTTON_HEIGHT));
        let response = ui.add_enabled(!self.is_calculating(), calculate);
        Self::paint_calculate_caption(ui, &response);
        if response.clicked() {
            self.calculate_next_move(ctx);
        }

        // Stop button: ends the search early and keeps the best move so far. In a vertical
        // column a button's text would sit at the left edge; the centred layout puts it in
        // the middle like the other buttons.
        if self.is_calculating() {
            let layout = egui::Layout::top_down(egui::Align::Center);
            let stop = ui.allocate_ui_with_layout(Vec2::new(width, 28.0), layout, |ui| {
                wide_button(ui, true, "Stop", width, 28.0)
            });
            if stop.inner {
                self.stop_flag.store(true, Ordering::Relaxed);
            }
        }

        if side_by_side {
            let free = STATUS_BOX_HEIGHT - ui.min_rect().height() - ui.spacing().interact_size.y;
            ui.add_space(free.max(ui.spacing().item_spacing.y));
        }
        self.render_engine_side(ui);
    }

    /// "Engine plays as: Black / White". The side cannot change while a search runs, because
    /// that search is for the side it was started for.
    fn render_engine_side(&mut self, ui: &mut egui::Ui) {
        ui.add_enabled_ui(!self.is_calculating(), |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Engine plays as:");
                ui.radio_value(&mut self.engine_color, Color::Black, "Black");
                ui.radio_value(&mut self.engine_color, Color::White, "White");
            });
        });
    }

    /// The status box: `width` wide and `STATUS_BOX_HEIGHT` high. The message wraps inside
    /// it (inside a left-to-right row a label would not wrap by default, and a long message
    /// would push the box wider than the board) and scrolls when it is too long for the box.
    fn render_status_box(&self, ui: &mut egui::Ui, width: f32) {
        let frame = egui::Frame::group(ui.style());
        let margin = frame.total_margin().sum();
        frame.show(ui, |ui| {
            let inner = Vec2::new(width, STATUS_BOX_HEIGHT) - margin;
            ui.set_min_size(inner);
            ui.set_max_width(inner.x);
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new("Status / Info:").strong());
                    if self.is_calculating() {
                        ui.spinner();
                    }
                });
                let body = inner.y - ui.min_rect().height() - ui.spacing().item_spacing.y;
                egui::ScrollArea::vertical()
                    .id_salt("status_scroll")
                    .auto_shrink([false, false])
                    .max_height(body.max(0.0))
                    .show(ui, |ui| {
                        ui.add(egui::Label::new(&self.status_message).wrap());
                    });
            });
        });
    }

    /// Undo, Redo, FEN, Flip Board and Reset Board in one row as wide as the board. The two
    /// long labels get the width they need and the others share the rest; when that is too
    /// little for Undo / Redo / FEN (a small board), the buttons use two rows.
    fn render_board_buttons(&mut self, ui: &mut egui::Ui, row_width: f32) {
        let spacing = ui.spacing().item_spacing.x;
        let wide = natural_button_width(ui, FLIP_LABEL).max(natural_button_width(ui, RESET_LABEL));
        let free = 2.0_f32.mul_add(-wide, 4.0_f32.mul_add(-spacing, row_width));
        let small = (free / 3.0).floor();

        if small >= MIN_SMALL_BUTTON_WIDTH {
            ui.horizontal(|ui| {
                self.history_buttons(ui, small);
                self.board_buttons(ui, wide);
            });
        } else {
            let half = ((row_width - spacing) / 2.0).clamp(80.0, 200.0);
            let third = (2.0_f32.mul_add(-spacing, row_width) / 3.0).clamp(60.0, 130.0);
            ui.horizontal(|ui| self.board_buttons(ui, half));
            ui.add_space(4.0);
            ui.horizontal(|ui| self.history_buttons(ui, third));
        }
    }

    /// Undo, Redo and FEN, each `width` wide.
    fn history_buttons(&mut self, ui: &mut egui::Ui, width: f32) {
        let size = Vec2::new(width, BOARD_BUTTON_HEIGHT);
        let undo =
            ui.add_enabled(!self.undo_stack.is_empty(), egui::Button::new("Undo").min_size(size));
        if undo.on_hover_text("Ctrl+Z").clicked() {
            self.undo();
        }
        let redo =
            ui.add_enabled(!self.redo_stack.is_empty(), egui::Button::new("Redo").min_size(size));
        if redo.on_hover_text("Ctrl+Y").clicked() {
            self.redo();
        }
        if wide_button(ui, true, "FEN", width, BOARD_BUTTON_HEIGHT) {
            self.fen_dialog = Some(FenDialog { text: self.current_fen(), error: None });
        }
    }

    /// Flip Board and Reset Board, each `width` wide.
    fn board_buttons(&mut self, ui: &mut egui::Ui, width: f32) {
        if wide_button(ui, true, FLIP_LABEL, width, BOARD_BUTTON_HEIGHT) {
            self.orientation.flipped = !self.orientation.flipped;
        }
        if wide_button(ui, true, RESET_LABEL, width, BOARD_BUTTON_HEIGHT) {
            self.reset_board();
        }
    }
}

const FLIP_LABEL: &str = "🔄 Flip Board";
const RESET_LABEL: &str = "♻ Reset Board";

/// The width a button needs for `text`, so a button given exactly this much never grows.
fn natural_button_width(ui: &egui::Ui, text: &str) -> f32 {
    let font = egui::TextStyle::Button.resolve(ui.style());
    let galley = ui.painter().layout_no_wrap(text.to_owned(), font, egui::Color32::PLACEHOLDER);
    ui.spacing().button_padding.x.mul_add(2.0, galley.size().x.ceil() + 2.0)
}

/// A button of the given minimum size; returns true when it was clicked.
fn wide_button(ui: &mut egui::Ui, enabled: bool, text: &str, width: f32, height: f32) -> bool {
    ui.add_enabled(enabled, egui::Button::new(text).min_size(Vec2::new(width, height))).clicked()
}

impl Drop for RustChessMoveApp {
    fn drop(&mut self) {
        // Make sure the external engine process does not outlive the program.
        self.stop_flag.store(true, Ordering::Relaxed);
        self.engines.shut_down();
    }
}

impl eframe::App for RustChessMoveApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Handle incoming background engine calculation results
        let mut changed = false;
        while let Ok(message) = self.rx.try_recv() {
            match message {
                EngineMessage::Done(res) => self.handle_engine_result(&res),
                EngineMessage::Progress { search_id, text } => {
                    if search_id == self.search_id && self.is_calculating() {
                        self.status_message =
                            format!("Calculating next move for {:?}...\n{text}", self.turn);
                    }
                }
            }
            changed = true;
        }
        if changed {
            ctx.request_repaint();
        }
        self.release_idle_engine(ctx);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_shortcuts(&ctx);
        if self.orientation.dirty {
            self.refresh_orientation();
        }

        egui::CentralPanel::default_margins().show(ui, |ui| {
            // Title with the gear that opens the "Options & Controls" dialog
            ui.horizontal(|ui| {
                ui.heading("RustChessMove");
                let gear = egui::Button::new(egui::RichText::new("⚙").size(20.0));
                if ui.add(gear).on_hover_text("Options & Controls").clicked() {
                    self.settings_dialog = Some(self.current_settings());
                }
            });
            ui.separator();

            // The board can be larger than the window: scroll instead of clipping.
            egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
                // Top piece palette (Black if not flipped, White if flipped)
                let top_color = if self.orientation.flipped { Color::White } else { Color::Black };
                self.render_palette(ui, top_color);
                ui.add_space(5.0);

                self.render_board(ui);
                ui.add_space(5.0);

                self.render_palette(ui, !top_color);
                ui.add_space(10.0);

                self.render_action_bar(ui, &ctx);
            });
        });

        self.render_settings_dialog(&ctx);
        self.render_fen_dialog(&ctx);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Waits for the finished search, skipping the progress reports on the way.
    fn wait_for_result(app: &RustChessMoveApp, timeout: Duration) -> Box<EngineResult> {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match app.rx.recv_timeout(left).expect("engine result") {
                EngineMessage::Done(res) => return res,
                EngineMessage::Progress { .. } => {}
            }
        }
    }

    fn position_from_fen(fen: &str) -> Chess {
        crate::engine::position(fen)
    }

    fn test_app() -> RustChessMoveApp {
        let mut app = RustChessMoveApp::with_engines(Engines::new(Vec::new(), 1));
        app.engine_kind = EngineKind::Builtin; // deterministic, no external process
        app.auto_move = false; // most tests inspect the engine's suggestion
        app
    }

    #[test]
    fn test_initial_board_kings() {
        assert!(validate_kings(Chess::default().board()).is_ok());
    }

    #[test]
    fn test_palette_limits() {
        let white_queen = Role::Queen.of(Color::White);
        assert!(can_place_from_palette(&Board::default(), white_queen).is_err());

        let mut empty = Board::empty();
        assert!(can_place_from_palette(&empty, white_queen).is_ok());
        empty.set_piece_at(Square::D1, white_queen);
        let err = can_place_from_palette(&empty, white_queen).unwrap_err();
        assert!(err.contains("queens") && err.contains("White"), "{err}");
    }

    #[test]
    fn test_palettes_offer_no_kings() {
        assert_eq!(PALETTE_ROLES.len(), 5);
        assert!(!PALETTE_ROLES.contains(&Role::King));
    }

    #[test]
    fn test_kings_can_never_be_removed_or_replaced() {
        let mut app = test_app();
        let (white_king, black_king) = (Role::King.of(Color::White), Role::King.of(Color::Black));

        // Dragged off the board: the king stays and keeps its castling rights.
        let king = app.board.piece_at(Square::E1).unwrap();
        app.drop_piece(king, Some(Square::E1), None);
        assert_eq!(app.board.piece_at(Square::E1), Some(white_king));
        assert_eq!(app.castling, Bitboard::CORNERS);

        // Right click on a king does nothing.
        app.remove_piece(Square::E8);
        assert_eq!(app.board.piece_at(Square::E8), Some(black_king));

        // A palette piece or a piece lifted from the board can not replace a king.
        app.drop_piece(Role::Queen.of(Color::White), None, Some(Square::E8));
        assert_eq!(app.board.piece_at(Square::E8), Some(black_king));

        let rook = app.board.piece_at(Square::H1).unwrap();
        app.drop_piece(rook, Some(Square::H1), Some(Square::E8));
        assert_eq!(app.board.piece_at(Square::H1), Some(rook));
        assert_eq!(app.board.piece_at(Square::E8), Some(black_king));
        assert_eq!(app.castling, Bitboard::CORNERS);

        // A king can still be moved to an empty square.
        let king = app.board.piece_at(Square::E1).unwrap();
        app.drop_piece(king, Some(Square::E1), Some(Square::E4));
        assert_eq!(app.board.piece_at(Square::E4), Some(white_king));
        assert_eq!(app.board.piece_at(Square::E1), None);
    }

    #[test]
    fn test_black_piece_shows_and_plays_legal_moves_on_whites_turn() {
        let mut app = test_app();
        assert_eq!(app.turn, Color::White);

        app.click_square(Square::E7);
        let dests = app.selection_cache.as_ref().map(|(_, _, d)| *d).unwrap();
        assert!(dests.contains(Square::E6) && dests.contains(Square::E5));
        assert_eq!(dests.count(), 2);

        app.click_square(Square::E5);
        assert_eq!(app.board.piece_at(Square::E5), Some(Role::Pawn.of(Color::Black)));
        assert_eq!(app.turn, Color::White);
    }

    #[test]
    fn test_click_off_green_dots_is_refused_and_keeps_selection() {
        let mut app = test_app();
        app.click_square(Square::E2);
        app.click_square(Square::E5); // empty square without a dot
        assert!(app.status_message.starts_with("Illegal move"), "{}", app.status_message);
        assert_eq!(app.selected_square, Some(Square::E2));
        assert_eq!(app.board.piece_at(Square::E2), Some(Role::Pawn.of(Color::White)));

        // a click on a piece that is not a legal target only selects that piece
        app.click_square(Square::D7);
        assert_eq!(app.selected_square, Some(Square::D7));
        assert_eq!(app.board.piece_at(Square::E2), Some(Role::Pawn.of(Color::White)));
        assert_eq!(app.board.piece_at(Square::D7), Some(Role::Pawn.of(Color::Black)));

        // clicking another piece of the same color switches the selection
        app.click_square(Square::B1);
        assert_eq!(app.selected_square, Some(Square::B1));
        assert!(app.selection_cache.as_ref().unwrap().2.contains(Square::C3));
    }

    #[test]
    fn test_default_settings() {
        let app = RustChessMoveApp::with_engines(Engines::new(Vec::new(), 1));
        assert_eq!(app.think_time_secs, 1);
        assert!(app.auto_move);
        assert!(app.show_arrow, "the arrow is on by default");
        assert_eq!(app.board_scale_pct, 100);
    }

    #[test]
    fn test_settings_dialog_copy_is_applied_only_by_ok() {
        let mut app = test_app();
        let before = app.current_settings();
        assert!(app.settings_dialog.is_none());

        // Editing the copy (what the dialog does) never touches the real settings.
        let mut draft = before;
        draft.think_time_secs = 7;
        draft.auto_move = !before.auto_move;
        draft.show_arrow = !before.show_arrow;
        draft.threads = 1;
        draft.board_scale_pct = 10_000;
        app.settings_dialog = Some(draft);
        assert_eq!(app.think_time_secs, before.think_time_secs);
        assert_eq!(app.auto_move, before.auto_move);

        // "OK" applies the copy (the zoom stays inside its range).
        app.apply_settings(draft);
        assert_eq!(app.think_time_secs, 7);
        assert_eq!(app.auto_move, draft.auto_move);
        assert_eq!(app.show_arrow, draft.show_arrow);
        assert_eq!(app.threads, 1);
        assert_eq!(app.board_scale_pct, MAX_BOARD_SCALE_PCT);
    }

    /// Width taken by the action bar (buttons + status box) in the very first frame.
    fn action_bar_width(app: &mut RustChessMoveApp, message: &str) -> f32 {
        app.status_message = message.to_owned();
        let ctx = egui::Context::default();
        let mut width = 0.0;
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1200.0))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                let before = ui.min_rect().width();
                app.render_action_bar(ui, &ctx);
                width = ui.min_rect().width() - before.min(0.0);
            });
            // epaint panics (debug builds) if texture updates are dropped without being handled.
            output.textures_delta.clear();
        }
        width
    }

    #[test]
    fn test_status_box_never_gets_wider_than_the_board() {
        let long = "RustChessMove ready. Move pieces or click 'Calculate next move'. \
                    Engine suggests e2e4, evaluation +0.35, depth 24, 1.2 million nodes.";
        for pct in [MIN_BOARD_SCALE_PCT, 75, 100, 125, MAX_BOARD_SCALE_PCT] {
            let mut app = test_app();
            app.board_scale_pct = pct;
            let board = BASE_BOARD_SIZE * app.board_scale();
            let w = action_bar_width(&mut app, long);
            assert!(w <= board + 1.0, "zoom {pct} %: bar {w} px wider than board {board} px");
        }
    }

    #[test]
    fn test_engine_choice_wraps_inside_the_dialog_width() {
        // The long engine names do not fit in one row of the dialog. They must move to the next
        // row instead of pushing the dialog wider than the lines drawn across it.
        for reckless_available in [true, false] {
            let ctx = egui::Context::default();
            let mut kind = EngineKind::Native;
            let mut size = Vec2::ZERO;
            for _ in 0..2 {
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1200.0))),
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| {
                    ui.scope(|ui| {
                        ui.set_width(SETTINGS_DIALOG_WIDTH);
                        let origin = ui.cursor().min;
                        engine_choice(ui, &mut kind, reckless_available);
                        size = ui.min_rect().max - origin;
                    });
                });
                output.textures_delta.clear();
            }
            assert!(
                size.x <= SETTINGS_DIALOG_WIDTH + 0.5,
                "the engine choice is {} px wide in a dialog of {SETTINGS_DIALOG_WIDTH} px",
                size.x
            );
            assert!(size.y > 40.0, "the engine choice did not wrap: {} px high", size.y);
        }
    }

    /// Width and height that `render` takes in the very first frames.
    fn measure(
        app: &mut RustChessMoveApp,
        render: impl Fn(&mut RustChessMoveApp, &mut egui::Ui, &egui::Context),
    ) -> Vec2 {
        let ctx = egui::Context::default();
        let mut size = Vec2::ZERO;
        for _ in 0..2 {
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1200.0))),
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| {
                let origin = ui.cursor().min;
                render(app, ui, &ctx);
                size = ui.min_rect().max - origin;
            });
            output.textures_delta.clear();
        }
        size
    }

    #[test]
    fn test_action_bar_keeps_its_height_when_stop_appears() {
        // With the status box beside the buttons (a board of at least `CALCULATE_ROW_MIN_WIDTH`
        // points). On a smaller board the status box is below them and "Stop" adds a row, but
        // there the board leaves plenty of room in the window.
        for pct in [85, 100, 125, MAX_BOARD_SCALE_PCT] {
            let mut app = test_app();
            app.board_scale_pct = pct;
            let idle = measure(&mut app, RustChessMoveApp::render_action_bar);
            app.calculating_since = Some(Instant::now());
            let busy = measure(&mut app, RustChessMoveApp::render_action_bar);
            assert!(
                (idle.y - busy.y).abs() < 1.0,
                "zoom {pct} %: {} px idle, {} px while calculating",
                idle.y,
                busy.y
            );
        }
    }

    #[test]
    fn test_action_bar_is_not_taller_than_the_window_allows() {
        // The window is 822 points high and fits the board, both palettes and this bar. The
        // bar was about 178 points high with the two rows of board buttons it used to have.
        let mut app = test_app();
        let size = measure(&mut app, RustChessMoveApp::render_action_bar);
        assert!(size.y <= 170.0, "action bar is {} px high", size.y);
        assert!(size.y >= STATUS_BOX_HEIGHT, "action bar is {} px high", size.y);
    }

    #[test]
    fn test_board_buttons_share_one_row_only_on_a_wide_enough_board() {
        let mut app = test_app();
        let wide = measure(&mut app, |app, ui, _| app.render_board_buttons(ui, 480.0));
        let narrow = measure(&mut app, |app, ui, _| app.render_board_buttons(ui, 240.0));
        // One row of buttons, as wide as the board (and no wider) ...
        assert!(wide.y <= BOARD_BUTTON_HEIGHT + 8.0, "{wide:?}");
        assert!(wide.x <= 480.0 + 1.0 && wide.x >= 470.0, "{wide:?}");
        // ... and two rows when the small buttons would get too narrow.
        assert!(narrow.y >= 2.0 * BOARD_BUTTON_HEIGHT, "{narrow:?}");
        assert!(narrow.x <= 240.0 + 1.0, "{narrow:?}");
    }

    #[test]
    fn test_engine_side_is_part_of_the_main_window_and_not_of_the_dialog() {
        // The dialog edits a copy of the settings; "Engine plays as" is not among them.
        let mut app = test_app();
        app.engine_color = Color::White;
        let copy = app.current_settings();
        app.engine_color = Color::Black;
        app.apply_settings(copy);
        assert_eq!(app.engine_color, Color::Black);
    }

    #[test]
    fn test_board_scale_is_clamped() {
        let mut app = test_app();
        app.board_scale_pct = 1;
        assert!((app.board_scale() - f32::from(MIN_BOARD_SCALE_PCT) / 100.0).abs() < f32::EPSILON);
        app.board_scale_pct = 10_000;
        assert!((app.board_scale() - f32::from(MAX_BOARD_SCALE_PCT) / 100.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_engine_move_is_highlighted_with_and_without_auto_move() {
        for auto in [false, true] {
            let mut app = test_app();
            app.auto_move = auto;
            app.think_time_secs = 1;
            app.engine_color = Color::White;

            app.calculate_next_move(&egui::Context::default());
            let res = wait_for_result(&app, Duration::from_secs(10));
            let m = res.result.best_move.expect("a move");
            app.handle_engine_result(&res);

            assert_eq!(app.last_move, Some((m.from().unwrap(), m.to())), "auto_move = {auto}");
            // auto_move really plays the move, otherwise only suggests it
            assert_eq!(app.board.piece_at(m.from().unwrap()).is_none(), auto);
        }
    }

    #[test]
    fn test_manual_moves_never_highlight_and_clear_the_engine_highlight() {
        let mut app = test_app();
        app.last_move = Some((Square::E2, Square::E4)); // pretend the engine suggested it

        // a legal move made by the user (click-to-move path)
        let legal = app.current_chess_position().unwrap().legal_moves();
        let m = RustChessMoveApp::find_legal_move(&legal, Square::D2, Square::D4).unwrap();
        app.apply_move(m);
        assert_eq!(app.last_move, None);

        // free editing (drag & drop path) also leaves nothing highlighted
        app.board_changed();
        let piece = app.board.remove_piece_at(Square::A7).unwrap();
        app.board.set_piece_at(Square::A5, piece);
        assert_eq!(app.last_move, None);
    }

    #[test]
    fn test_apply_move_does_not_highlight() {
        let mut app = test_app();
        let chess = app.current_chess_position().unwrap();
        let m = chess.legal_moves()[0];
        app.apply_move(m);
        assert_eq!(app.last_move, None);
        assert_eq!(app.turn, Color::Black);
    }

    #[test]
    fn test_free_piece_repositioning_and_removal() {
        let mut app = test_app();

        // Initially White Pawn on A2 (Square::A2)
        assert!(app.board.piece_at(Square::A2).is_some());

        // Remove piece from A2 (simulating dragging off-board)
        let piece = app.board.remove_piece_at(Square::A2).unwrap();
        assert!(app.board.piece_at(Square::A2).is_none());

        // Place piece on E4 freely
        app.board.set_piece_at(Square::E4, piece);
        assert_eq!(app.board.piece_at(Square::E4), Some(piece));
    }

    #[test]
    fn test_calculate_on_checkmate_reports_the_mate() {
        // Black king h8 mated by Qg7 (supported by Kf6); then White king h1 mated by Qg2.
        for (loser, winner, pieces) in [
            (
                Color::Black,
                Color::White,
                [
                    (Square::H8, Role::King.of(Color::Black)),
                    (Square::F6, Role::King.of(Color::White)),
                    (Square::G7, Role::Queen.of(Color::White)),
                ],
            ),
            (
                Color::White,
                Color::Black,
                [
                    (Square::H1, Role::King.of(Color::White)),
                    (Square::F3, Role::King.of(Color::Black)),
                    (Square::G2, Role::Queen.of(Color::Black)),
                ],
            ),
        ] {
            for engine_color in Color::ALL {
                let mut app = test_app();
                app.board = Board::empty();
                for (sq, piece) in pieces {
                    app.board.set_piece_at(sq, piece);
                }
                app.engine_color = engine_color;

                assert_eq!(app.checkmated_side(), Some(loser));
                app.calculate_next_move(&egui::Context::default());
                assert!(!app.is_calculating());
                assert!(app.status_message.starts_with("Checkmate!"), "{}", app.status_message);
                assert!(app.status_message.contains(&format!("{winner:?} delivered mate")));
            }
        }
    }

    #[test]
    fn test_calculate_after_a_real_game_ends_in_mate() {
        // Fool's mate played with clicks: 1.f3 e5 2.g4 Qh4# (Black wins), then the mirror
        // image: 1.e4 f6 2.d4 g5 3.Qh5# (White wins).
        let games: [(&[(Square, Square)], &str); 2] = [
            (
                &[
                    (Square::F2, Square::F3),
                    (Square::E7, Square::E5),
                    (Square::G2, Square::G4),
                    (Square::D8, Square::H4),
                ],
                "Black delivered mate",
            ),
            (
                &[
                    (Square::E2, Square::E4),
                    (Square::F7, Square::F6),
                    (Square::D2, Square::D4),
                    (Square::G7, Square::G5),
                    (Square::D1, Square::H5),
                ],
                "White delivered mate",
            ),
        ];

        for (moves, expected) in games {
            for engine_color in Color::ALL {
                let mut app = test_app();
                app.engine_color = engine_color;
                for &(from, to) in moves {
                    app.click_square(from);
                    app.click_square(to);
                }
                app.calculate_next_move(&egui::Context::default());
                assert!(!app.is_calculating());
                assert!(app.status_message.starts_with("Checkmate!"), "{}", app.status_message);
                assert!(app.status_message.contains(expected), "{}", app.status_message);
            }
        }
    }

    #[test]
    fn test_calculate_with_the_opponent_in_check_explains_it() {
        // 1.e4 f6 2.Qh5+ : Black is in check (not mate) and has to move.
        let mut app = test_app();
        for (from, to) in
            [(Square::E2, Square::E4), (Square::F7, Square::F6), (Square::D1, Square::H5)]
        {
            app.click_square(from);
            app.click_square(to);
        }
        assert_eq!(app.checked_side(), Some(Color::Black));
        assert_eq!(app.checkmated_side(), None);

        // The engine plays White, but Black must answer the check first.
        app.engine_color = Color::White;
        app.calculate_next_move(&egui::Context::default());
        assert!(!app.is_calculating());
        assert!(app.status_message.starts_with("Can not calculate a move for White"));
        assert!(app.status_message.contains("Black king is in check"), "{}", app.status_message);
        assert!(!app.status_message.contains("Illegal position"));

        // The engine plays Black: it is the side in check, so it simply calculates.
        app.engine_color = Color::Black;
        app.calculate_next_move(&egui::Context::default());
        assert!(app.is_calculating(), "{}", app.status_message);
    }

    #[test]
    fn test_castling_dot_is_on_the_kings_destination() {
        let mut app = test_app();
        for sq in [Square::F1, Square::G1, Square::B1, Square::C1, Square::D1] {
            app.take_piece(sq);
        }
        app.click_square(Square::E1);
        let dests = app.selection_cache.as_ref().map(|(_, _, d)| *d).unwrap();
        assert!(dests.contains(Square::G1) && dests.contains(Square::C1));
        assert!(!dests.contains(Square::H1) && !dests.contains(Square::A1));

        app.click_square(Square::G1);
        assert_eq!(app.board.piece_at(Square::G1), Some(Role::King.of(Color::White)));
        assert_eq!(app.board.piece_at(Square::F1), Some(Role::Rook.of(Color::White)));
    }

    #[test]
    fn test_castling_rights_follow_the_pieces() {
        let mut app = test_app();
        // Clear the squares between king and rooks so castling becomes possible.
        for sq in [Square::F1, Square::G1, Square::B1, Square::C1, Square::D1] {
            let _ = app.board.remove_piece_at(sq);
        }
        let pos = app.current_chess_position().unwrap();
        let castles = pos.legal_moves().iter().filter(|m| m.is_castle()).count();
        assert_eq!(castles, 2, "both White castling moves should be available");

        // Moving the king away and back must end both rights.
        app.note_square_vacated(Square::E1);
        let pos = app.current_chess_position().unwrap();
        assert_eq!(pos.legal_moves().iter().filter(|m| m.is_castle()).count(), 0);
    }

    #[test]
    fn test_castling_flag_without_pieces_is_ignored() {
        let mut app = test_app();
        let _ = app.board.remove_piece_at(Square::H1);
        // Flags are still set but the rook is gone: the position must stay valid.
        assert!(app.current_chess_position().is_ok());
        assert!(!app.effective_castling_rights().contains(Square::H1));
    }

    #[test]
    fn test_promotion_defaults_to_queen() {
        let mut app = test_app();
        app.board = Board::empty();
        app.board.set_piece_at(Square::E1, Role::King.of(Color::White));
        app.board.set_piece_at(Square::H1, Role::King.of(Color::Black));
        app.board.set_piece_at(Square::A7, Role::Pawn.of(Color::White));
        app.castling = Bitboard::EMPTY;

        let pos = app.current_chess_position().unwrap();
        let legal = pos.legal_moves();
        let m = RustChessMoveApp::find_legal_move(&legal, Square::A7, Square::A8).unwrap();
        assert_eq!(m.promotion(), Some(Role::Queen));
    }

    fn bare_kings() -> RustChessMoveApp {
        let mut app = test_app();
        app.board = Board::empty();
        app.board.set_piece_at(Square::E1, Role::King.of(Color::White));
        app.board.set_piece_at(Square::E8, Role::King.of(Color::Black));
        app.castling = Bitboard::EMPTY;
        app
    }

    #[test]
    fn test_white_pawn_on_last_rank_can_be_replaced_by_any_piece() {
        for role in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight, Role::Pawn] {
            for sq in [Square::A8, Square::C8, Square::H8] {
                let mut app = bare_kings();
                let white_pawn = Role::Pawn.of(Color::White);
                app.board.set_piece_at(sq, white_pawn);
                assert!(app.is_pawn_on_last_rank(sq));
                assert!(app.current_chess_position().is_err(), "pawn on last rank is illegal");

                let piece = role.of(Color::White);
                assert!(app.try_promote_from_palette(sq, piece));
                assert_eq!(app.board.piece_at(sq), Some(piece));
            }
        }
    }

    #[test]
    fn test_black_pawn_on_last_rank_can_be_replaced_by_any_piece() {
        for role in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight, Role::Pawn] {
            let mut app = bare_kings();
            app.board.set_piece_at(Square::B1, Role::Pawn.of(Color::Black));
            let piece = role.of(Color::Black);
            assert!(app.try_promote_from_palette(Square::B1, piece));
            assert_eq!(app.board.piece_at(Square::B1), Some(piece));
        }
    }

    #[test]
    fn test_promotion_rank_ignores_board_flip() {
        let mut app = bare_kings();
        app.board.set_piece_at(Square::C8, Role::Pawn.of(Color::White));
        app.board.set_piece_at(Square::D1, Role::Pawn.of(Color::Black));
        for flipped in [false, true] {
            app.orientation.flipped = flipped;
            assert!(app.is_pawn_on_last_rank(Square::C8));
            assert!(app.is_pawn_on_last_rank(Square::D1));
        }
    }

    #[test]
    fn test_pawns_on_their_own_start_side_are_not_promotable() {
        let mut app = bare_kings();
        // a white pawn on rank 1 / black pawn on rank 8 are not "last rank" squares for them
        app.board.set_piece_at(Square::C7, Role::Pawn.of(Color::White));
        app.board.set_piece_at(Square::C2, Role::Pawn.of(Color::Black));
        assert!(!app.is_pawn_on_last_rank(Square::C7));
        assert!(!app.is_pawn_on_last_rank(Square::C2));
        assert!(!app.try_promote_from_palette(Square::C7, Role::Queen.of(Color::White)));
    }

    #[test]
    fn test_promotion_ignores_palette_limits_but_never_exceeds_eight_pawns() {
        let mut app = bare_kings();
        // already a queen on the board: normal palette placement would be refused
        app.board.set_piece_at(Square::D1, Role::Queen.of(Color::White));
        let queen = Role::Queen.of(Color::White);
        assert!(can_place_from_palette(&app.board, queen).is_err());

        app.board.set_piece_at(Square::A8, Role::Pawn.of(Color::White));
        assert!(app.try_promote_from_palette(Square::A8, queen), "extra queen via promotion");

        // 8 white pawns, one of them on the last rank: replacing it with a pawn keeps 8
        let mut app = bare_kings();
        for file in 0..7u32 {
            app.board.set_piece_at(Square::new(8 + file), Role::Pawn.of(Color::White));
        }
        app.board.set_piece_at(Square::C8, Role::Pawn.of(Color::White));
        let pawn = Role::Pawn.of(Color::White);
        assert_eq!(app.board.by_piece(pawn).count(), 8);
        assert!(can_place_from_palette(&app.board, pawn).is_err(), "9th pawn is refused");
        assert!(app.try_promote_from_palette(Square::C8, pawn));
        assert_eq!(app.board.by_piece(pawn).count(), 8);
    }

    #[test]
    fn test_promotion_rejects_kings_and_wrong_colors() {
        let mut app = bare_kings();
        app.board.set_piece_at(Square::C8, Role::Pawn.of(Color::White));
        assert!(!app.try_promote_from_palette(Square::C8, Role::King.of(Color::White)));
        assert!(!app.try_promote_from_palette(Square::C8, Role::Queen.of(Color::Black)));
        assert_eq!(app.board.piece_at(Square::C8), Some(Role::Pawn.of(Color::White)));
    }

    fn mirrored_start() -> RustChessMoveApp {
        let mut app = test_app();
        let mut board = Board::default();
        board.flip_vertical(); // White army on ranks 7-8, Black army on ranks 1-2
        app.board = board;
        app.refresh_orientation();
        app
    }

    #[test]
    fn test_mirrored_board_is_detected_and_reset() {
        let mut app = mirrored_start();
        assert!(app.orientation.mirrored);
        app.reset_board();
        assert!(!app.orientation.mirrored);
        app.refresh_orientation();
        assert!(!app.orientation.mirrored);
    }

    #[test]
    fn test_selection_cache_follows_board_edits_and_orientation() {
        let dests = |app: &RustChessMoveApp| app.selection_cache.as_ref().map(|(_, _, d)| *d);

        let mut app = test_app();
        app.selected_square = Some(Square::E2);
        app.ensure_selection_cache();
        assert_eq!(dests(&app), Some(Bitboard::from(Square::E3) | Bitboard::from(Square::E4)));

        // Editing the board drops the cache; the next call sees the blocked pawn.
        let pawn = app.take_piece(Square::D2).unwrap();
        app.place_piece(Square::E3, pawn);
        assert!(app.selection_cache.is_none());
        app.ensure_selection_cache();
        assert_eq!(dests(&app), Some(Bitboard::EMPTY));

        // A change of the detected orientation also invalidates the legal moves.
        let mut app = test_app();
        app.selected_square = Some(Square::E2);
        app.ensure_selection_cache();
        assert!(app.selection_cache.is_some());
        app.board.flip_vertical();
        app.refresh_orientation();
        assert!(app.orientation.mirrored);
        assert!(app.selection_cache.is_none());
    }

    #[test]
    fn test_sparse_positions_keep_the_orientation() {
        let mut app = bare_kings();
        app.orientation.mirrored = true;
        app.refresh_orientation();
        assert!(app.orientation.mirrored);

        app.orientation.mirrored = false;
        app.refresh_orientation();
        assert!(!app.orientation.mirrored);
    }

    #[test]
    fn test_mirrored_pawns_move_towards_the_opposite_side() {
        let mut app = mirrored_start();
        // Black (bottom) pawns move up, White (top) pawns move down.
        app.turn = Color::Black;
        let legal = app.current_chess_position().unwrap().legal_moves();
        assert!(RustChessMoveApp::find_legal_move(&legal, Square::E2, Square::E4).is_some());

        app.turn = Color::White;
        let legal = app.current_chess_position().unwrap().legal_moves();
        assert!(RustChessMoveApp::find_legal_move(&legal, Square::E7, Square::E5).is_some());
        assert!(RustChessMoveApp::find_legal_move(&legal, Square::E7, Square::E8).is_none());
    }

    #[test]
    fn test_mirrored_apply_move_keeps_real_colors() {
        let mut app = mirrored_start();
        app.turn = Color::Black;
        let legal = app.current_chess_position().unwrap().legal_moves();
        let m = RustChessMoveApp::find_legal_move(&legal, Square::E2, Square::E4).unwrap();
        app.apply_move(m);
        assert_eq!(app.board.piece_at(Square::E4), Some(Role::Pawn.of(Color::Black)));
        assert_eq!(app.turn, Color::White);
        assert_eq!(app.last_move, None);
    }

    #[test]
    fn test_mirrored_last_ranks_for_promotion() {
        let mut app = mirrored_start();
        let _ = app.board.remove_piece_at(Square::C8);
        // Black army is at the bottom: its pawns advance to rank 8
        app.board.set_piece_at(Square::C8, Role::Pawn.of(Color::Black));
        // White army is at the top: its pawns advance to rank 1
        app.board.set_piece_at(Square::D1, Role::Pawn.of(Color::White));
        // ... and the usual last ranks are NOT last ranks for the opposite colors
        app.board.set_piece_at(Square::F8, Role::Pawn.of(Color::White));
        app.board.set_piece_at(Square::G1, Role::Pawn.of(Color::Black));

        for flipped in [false, true] {
            app.orientation.flipped = flipped;
            assert!(app.is_pawn_on_last_rank(Square::C8));
            assert!(app.is_pawn_on_last_rank(Square::D1));
            assert!(!app.is_pawn_on_last_rank(Square::F8));
            assert!(!app.is_pawn_on_last_rank(Square::G1));
        }

        let black_queen = Role::Queen.of(Color::Black);
        assert!(app.try_promote_from_palette(Square::C8, black_queen));
        let white_pawn = Role::Pawn.of(Color::White);
        assert!(app.try_promote_from_palette(Square::D1, white_pawn));
    }

    #[test]
    fn test_mirrored_castling() {
        let mut app = mirrored_start();
        app.turn = Color::Black;
        for sq in [Square::F1, Square::G1] {
            let _ = app.board.remove_piece_at(sq);
        }
        let legal = app.current_chess_position().unwrap().legal_moves();
        assert!(legal.iter().any(|m| m.is_castle()), "Black castles on rank 1 when mirrored");

        // lifting the black king from E1 ends the black rights, not the white ones
        app.note_square_vacated(Square::E1);
        assert!(!app.castling.contains(Square::A1) && !app.castling.contains(Square::H1));
        assert!(app.castling.contains(Square::A8) && app.castling.contains(Square::H8));
    }

    #[test]
    fn test_mirrored_engine_plays_a_legal_move_for_the_bottom_army() {
        let mut app = mirrored_start();
        app.engine_color = Color::Black;
        app.think_time_secs = 1;

        app.calculate_next_move(&egui::Context::default());
        let res = wait_for_result(&app, Duration::from_secs(10));
        let m = res.result.best_move.expect("a move");
        // Black's army is at the bottom, so its first move starts on rank 1 or 2
        assert!(matches!(m.from().unwrap().rank(), Rank::First | Rank::Second));
        app.handle_engine_result(&res);
        assert!(app.last_move.is_some());
    }

    #[test]
    fn test_missing_reckless_falls_back_to_the_built_in_engine() {
        let mut app = test_app();
        app.engine_kind = EngineKind::Reckless;
        app.engines =
            Arc::new(Engines::new(vec![PathBuf::from("/definitely/not/here/reckless")], 1));
        app.think_time_secs = 1;
        app.engine_color = Color::White;

        app.calculate_next_move(&egui::Context::default());
        let res = wait_for_result(&app, Duration::from_secs(15));
        assert_eq!(res.engine_name, "Native engine");
        assert!(res.note.is_some());
        assert!(res.result.best_move.is_some());
    }

    #[test]
    fn test_reckless_through_the_app_when_available() {
        let candidates = uci_engine::find_reckless_candidates();
        if candidates.is_empty() {
            return; // no Reckless binary available in this environment
        }

        let mut app = test_app();
        app.engine_kind = EngineKind::Reckless;
        app.engines = Arc::new(Engines::new(candidates, 1));
        app.think_time_secs = 1;
        app.engine_color = Color::White;
        let ctx = egui::Context::default();

        // Two searches in a row reuse the same engine process.
        for _ in 0..2 {
            app.calculate_next_move(&ctx);
            let res = wait_for_result(&app, Duration::from_secs(20));
            assert!(res.engine_name.contains("Reckless"), "engine: {}", res.engine_name);
            assert!(res.note.is_none());
            app.handle_engine_result(&res);
            assert!(app.last_move.is_some());
            app.reset_board();
            app.engine_color = Color::White;
        }
    }

    #[test]
    fn test_reckless_plays_a_mirrored_board() {
        let candidates = uci_engine::find_reckless_candidates();
        if candidates.is_empty() {
            return;
        }

        let mut app = mirrored_start();
        app.engine_kind = EngineKind::Reckless;
        app.engines = Arc::new(Engines::new(candidates, 1));
        app.engine_color = Color::Black;
        app.think_time_secs = 1;

        app.calculate_next_move(&egui::Context::default());
        let res = wait_for_result(&app, Duration::from_secs(20));
        let m = res.result.best_move.expect("a move");
        assert!(matches!(m.from().unwrap().rank(), Rank::First | Rank::Second));
    }

    #[test]
    fn test_counts_are_shortened_for_reading() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1_000), "1k");
        assert_eq!(format_count(48_500), "48k");
        assert_eq!(format_count(1_000_000), "1.0M");
        assert_eq!(format_count(3_449_999), "3.4M");
        assert_eq!(format_count(3_450_000), "3.5M");
    }

    #[test]
    fn test_engine_statistics_are_described_only_when_known() {
        assert_eq!(format_stats(&SearchStats::default()), "");

        let stats = SearchStats {
            seldepth: Some(19),
            nps: Some(3_400_000),
            hashfull: Some(127),
            tbhits: Some(0),
        };
        // No tablebase hits is not worth saying.
        assert_eq!(format_stats(&stats), ", 3.4M nps, hash 12%");
        let with_hits = SearchStats { tbhits: Some(1_500), ..stats };
        assert_eq!(format_stats(&with_hits), ", 3.4M nps, hash 12%, 1k tablebase hits");

        assert_eq!(format_depth(14, &stats), "14/19");
        assert_eq!(format_depth(14, &SearchStats { seldepth: Some(14), ..stats }), "14");
        assert_eq!(format_depth(14, &SearchStats::default()), "14");
    }

    #[test]
    fn test_speed_is_worked_out_for_engines_that_do_not_report_it() {
        assert_eq!(nodes_per_second(500_000, Duration::from_millis(500)), Some(1_000_000));
        assert_eq!(nodes_per_second(10, Duration::from_millis(49)), None);
        assert_eq!(nodes_per_second(10, Duration::ZERO), None);

        let m = Chess::default().legal_moves()[0];
        let mut result = SearchResult {
            best_move: Some(m),
            score: Score::Cp(35),
            depth: 9,
            nodes: 2_000_000,
            elapsed: Duration::from_secs(1),
            pv: vec![m],
            alternatives: Vec::new(),
            stats: SearchStats::default(),
        };
        let built_in = RustChessMoveApp::describe_result(&result);
        assert_eq!(built_in, "depth 9, eval +0.35, 2.0M nodes, 2.0M nps, thinking time 1.0s");

        // What an external engine reports wins over the worked-out speed.
        result.stats = SearchStats {
            seldepth: Some(12),
            nps: Some(1_900_000),
            hashfull: Some(40),
            tbhits: None,
        };
        let external = RustChessMoveApp::describe_result(&result);
        assert_eq!(
            external,
            "depth 9/12, eval +0.35, 2.0M nodes, 1.9M nps, hash 4%, thinking time 1.0s"
        );
    }

    #[test]
    fn test_stale_engine_results_are_ignored() {
        let mut app = test_app();
        app.calculating_since = Some(Instant::now());
        app.search_id = 5;

        let chess = Chess::default();
        let m = chess.legal_moves()[0];
        let result = SearchResult {
            best_move: Some(m),
            score: Score::Cp(0),
            depth: 1,
            nodes: 1,
            elapsed: Duration::ZERO,
            pv: vec![m],
            alternatives: Vec::new(),
            stats: SearchStats::default(),
        };
        app.handle_engine_result(&EngineResult {
            search_id: 4,
            position: chess,
            result,
            engine_name: "test".to_owned(),
            note: None,
        });

        assert!(app.is_calculating(), "a stale result must not finish the current search");
        assert!(app.last_move.is_none());
    }

    #[test]
    fn test_editing_board_cancels_running_search() {
        let mut app = test_app();
        app.calculating_since = Some(Instant::now());
        let id = app.search_id;
        app.board_changed();
        assert!(!app.is_calculating());
        assert_ne!(app.search_id, id);
        assert!(app.stop_flag.load(Ordering::Relaxed));
    }

    #[test]
    fn test_engine_round_trip_through_channel() {
        let mut app = test_app();
        app.think_time_secs = 1;
        let ctx = egui::Context::default();
        app.engine_color = Color::White;
        app.calculate_next_move(&ctx);
        assert!(app.is_calculating());

        let res = wait_for_result(&app, Duration::from_secs(10));
        app.handle_engine_result(&res);
        assert!(!app.is_calculating());
        assert!(app.last_move.is_some());
    }

    #[test]
    fn test_dropping_a_piece_on_its_own_square_changes_nothing() {
        let mut app = test_app();
        app.ep_square = Some(Square::E3);
        app.last_move = Some((Square::E2, Square::E4));
        let castling = app.castling;
        let board = app.board.clone();

        for sq in [Square::E1, Square::H1, Square::A8, Square::E8] {
            let piece = app.board.piece_at(sq).unwrap();
            app.drop_piece(piece, Some(sq), Some(sq));
        }
        assert_eq!(app.board, board);
        assert_eq!(app.castling, castling);
        assert_eq!(app.ep_square, Some(Square::E3));
        assert_eq!(app.last_move, Some((Square::E2, Square::E4)));
        assert!(app.undo_stack.is_empty(), "nothing happened, so there is nothing to undo");
    }

    #[test]
    fn test_undo_and_redo_walk_through_the_edits() {
        let mut app = test_app();
        let start = app.board.clone();
        let knight = app.board.piece_at(Square::G1).unwrap();

        app.drop_piece(knight, Some(Square::G1), Some(Square::F3));
        let after_first = app.board.clone();
        let pawn = app.board.piece_at(Square::E7).unwrap();
        app.drop_piece(pawn, Some(Square::E7), None);
        assert_ne!(app.board, after_first);
        assert_eq!(app.undo_stack.len(), 2);

        app.undo();
        assert_eq!(app.board, after_first);
        app.undo();
        assert_eq!(app.board, start);
        assert_eq!(app.castling, Bitboard::CORNERS);
        app.undo();
        assert_eq!(app.status_message, "Nothing to undo.");

        app.redo();
        assert_eq!(app.board, after_first);
        // A new edit ends the redo history.
        let bishop = app.board.piece_at(Square::C8).unwrap();
        app.drop_piece(bishop, Some(Square::C8), None);
        assert!(app.redo_stack.is_empty());
        app.redo();
        assert_eq!(app.status_message, "Nothing to redo.");
    }

    #[test]
    fn test_undo_goes_back_before_a_played_move_and_a_reset() {
        let mut app = test_app();
        app.click_square(Square::E2);
        app.click_square(Square::E4);
        assert_eq!(app.turn, Color::Black);
        app.reset_board();
        assert_eq!(app.board, Board::default());

        app.undo();
        assert_eq!(app.turn, Color::Black);
        assert!(app.board.piece_at(Square::E4).is_some());
        app.undo();
        assert_eq!(app.turn, Color::White);
        assert_eq!(app.board, Board::default());
        assert_eq!(app.ep_square, None);
    }

    #[test]
    fn test_fen_of_the_board_and_loading_one() {
        let mut app = test_app();
        assert_eq!(app.current_fen(), "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");

        assert!(app.load_fen("  4k3/8/8/8/8/8/4P3/R3K2R b K - 0 1  ").is_ok());
        assert_eq!(app.turn, Color::Black);
        assert_eq!(app.board.occupied().count(), 5);
        assert_eq!(app.castling, Bitboard::from(Square::H1));
        assert_eq!(app.current_fen(), "4k3/8/8/8/8/8/4P3/R3K2R b K - 0 1");

        // Loading can be undone, and a bad text changes nothing.
        let loaded = app.board.clone();
        assert!(app.load_fen("this is not a fen").is_err());
        assert!(app.load_fen("8/8/8/8/8/8/8/8 w - - 0 1").is_err(), "no kings");
        assert_eq!(app.board, loaded);
        app.undo();
        assert_eq!(app.board, Board::default());
    }

    #[test]
    fn test_arrow_cells_match_the_squares_of_the_board() {
        for flipped in [false, true] {
            for row in 0..8 {
                for col in 0..8 {
                    assert_eq!(cell_of(square_at(row, col, flipped), flipped), (row, col));
                }
            }
        }
    }

    #[test]
    fn test_reset_board_makes_the_engines_forget_the_old_game() {
        let mut app = test_app();
        assert!(!app.engines.new_game.load(Ordering::Relaxed));
        app.reset_board();
        assert!(app.engines.new_game.load(Ordering::Relaxed));
    }

    #[test]
    fn test_several_lines_are_shown_for_the_engine_suggestion() {
        let mut app = test_app();
        app.think_time_secs = 1;
        app.lines = 3;
        app.engine_color = Color::White;
        app.calculate_next_move(&egui::Context::default());
        let res = wait_for_result(&app, Duration::from_secs(10));
        assert_eq!(res.result.alternatives.len(), 2);
        app.handle_engine_result(&res);
        assert!(app.status_message.contains("Alternative 2"), "{}", app.status_message);
        assert!(app.status_message.contains("Alternative 3"), "{}", app.status_message);
    }

    #[test]
    fn test_castling_suggestion_points_at_the_kings_landing_square() {
        let mut app = test_app();
        let pos = position_from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        let castle = pos
            .legal_moves()
            .into_iter()
            .find(|m| matches!(m, Move::Castle { rook, .. } if *rook == Square::H1))
            .unwrap();
        app.board = pos.board().clone();
        app.last_move = None;
        let res = EngineResult {
            search_id: app.search_id,
            position: pos,
            result: SearchResult {
                best_move: Some(castle),
                score: Score::Cp(10),
                depth: 1,
                nodes: 1,
                elapsed: Duration::ZERO,
                pv: vec![castle],
                alternatives: Vec::new(),
                stats: SearchStats::default(),
            },
            engine_name: "test".to_owned(),
            note: None,
        };
        app.calculating_since = Some(Instant::now());
        app.handle_engine_result(&res);
        assert_eq!(app.last_move, Some((Square::E1, Square::G1)));
        // the rook gets its own squares (where it stands and where it lands)
        assert_eq!(app.last_castle_rook, Some((Square::H1, Square::F1)));
    }

    #[test]
    fn test_castling_rook_squares_for_both_castlings_and_other_moves() {
        let pos = position_from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        for (rook, expected) in
            [(Square::H1, (Square::H1, Square::F1)), (Square::A1, (Square::A1, Square::D1))]
        {
            let castle = pos
                .legal_moves()
                .into_iter()
                .find(|m| matches!(m, Move::Castle { rook: r, .. } if *r == rook))
                .unwrap();
            assert_eq!(RustChessMoveApp::castle_rook_squares(castle), Some(expected));
        }
        let normal = pos.legal_moves().into_iter().find(|m| !m.is_castle()).unwrap();
        assert_eq!(RustChessMoveApp::castle_rook_squares(normal), None);
    }

    #[test]
    fn test_castling_rook_colours_follow_the_calculated_move_like_the_king() {
        let mut app = test_app();
        let pos = position_from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        let castle = pos
            .legal_moves()
            .into_iter()
            .find(|m| matches!(m, Move::Castle { rook, .. } if *rook == Square::A1))
            .unwrap();
        app.board = pos.board().clone();
        let res = EngineResult {
            search_id: app.search_id,
            position: pos,
            result: SearchResult {
                best_move: Some(castle),
                score: Score::Cp(10),
                depth: 1,
                nodes: 1,
                elapsed: Duration::ZERO,
                pv: vec![castle],
                alternatives: Vec::new(),
                stats: SearchStats::default(),
            },
            engine_name: "test".to_owned(),
            note: None,
        };
        app.calculating_since = Some(Instant::now());
        app.handle_engine_result(&res);
        assert_eq!(app.last_castle_rook, Some((Square::A1, Square::D1)));

        // any change of the board (or Undo / a new position) removes the rook colours too
        app.board_changed();
        assert_eq!(app.last_castle_rook, None);
        assert_eq!(app.last_move, None);
    }

    #[test]
    fn test_a_loaded_fen_keeps_its_orientation_whatever_the_piece_placement() {
        let mut app = test_app();
        app.orientation.mirrored = true;
        // White pieces far up the board, Black pieces far down: the guess made for hand-made
        // boards would call this one mirrored.
        assert!(app.load_fen("8/KPPPP3/8/8/8/8/ppppk3/8 w - - 0 1").is_ok());
        assert!(!app.orientation.mirrored);
        assert!(!app.orientation.dirty);
        // The position really would fool that guess, so the test proves something.
        app.refresh_orientation();
        assert!(app.orientation.mirrored);
    }

    #[test]
    fn test_resetting_a_board_that_is_already_at_the_start_leaves_nothing_to_undo() {
        let mut app = test_app();
        app.reset_board();
        app.reset_board();
        assert!(app.undo_stack.is_empty());

        app.click_square(Square::E2);
        app.click_square(Square::E4);
        app.reset_board();
        app.reset_board();
        assert_eq!(app.undo_stack.len(), 2, "the move and the first reset, not the second one");
    }

    #[test]
    fn test_the_built_in_table_is_sized_by_the_search_and_renewed_for_a_new_game() {
        let engines = Engines::new(Vec::new(), 1);
        let request = SearchOptions::new(Duration::from_millis(100)).with_threads(3);
        let search = || {
            engines.search(
                EngineKind::Builtin,
                &Chess::default(),
                request,
                &AtomicBool::new(false),
                None,
            );
            let table = engines.table.lock().unwrap();
            (table.0, Arc::clone(&table.1))
        };

        let (mb, first) = search();
        assert_eq!(mb, tt_mb_for(request.think, request.threads));
        // The same search keeps the table (what it learned stays useful).
        let (_, second) = search();
        assert!(Arc::ptr_eq(&first, &second));
        // A new game starts with an empty one.
        engines.request_new_game();
        let (_, third) = search();
        assert!(!Arc::ptr_eq(&second, &third));
    }

    #[test]
    fn test_every_logical_thread_is_used_unless_told_otherwise() {
        let mut app = test_app();
        assert_eq!(app.threads, logical_threads());

        // Values outside what the machine has are brought back into range.
        let mut draft = app.current_settings();
        draft.threads = 0;
        app.apply_settings(draft);
        assert_eq!(app.threads, 1);
        draft.threads = logical_threads() + 50;
        app.apply_settings(draft);
        assert_eq!(app.threads, logical_threads());
    }
}
