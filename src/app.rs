use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Vec2};
use shakmaty::san::SanPlus;
use shakmaty::{
    Bitboard, Board, CastlingMode, Chess, Color, File, Move, MoveList, Piece, Position, Rank,
    Role, Setup, Square,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::engine::{
    ChessEngine, DEFAULT_TT_MB, SearchResult, Tt, can_place_from_palette, default_thread_count,
    validate_kings,
};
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

/// Which engine calculates the moves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EngineKind {
    Reckless,
    Builtin,
}

/// Shared slot that keeps the external engine process alive between searches.
type UciSlot = Arc<Mutex<Option<UciEngine>>>;

/// Runs one search with the selected engine. Reckless is used when it is selected and
/// available; if it cannot start or stops answering, the built-in engine takes over so
/// the user always gets a move.
fn run_search(
    kind: EngineKind,
    candidates: &[PathBuf],
    slot: &UciSlot,
    tt: Arc<Tt>,
    pos: &Chess,
    think: Duration,
    stop: &AtomicBool,
) -> EngineResult {
    let mut failure: Option<String> = None;

    if kind == EngineKind::Reckless && !candidates.is_empty() {
        let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());

        if guard.is_none() {
            for path in candidates {
                match UciEngine::start(path, uci_engine::default_threads(), uci_engine::HASH_MB) {
                    Ok(engine) => {
                        *guard = Some(engine);
                        break;
                    }
                    Err(err) => failure = Some(err),
                }
            }
        }

        if let Some(engine) = guard.as_mut() {
            match engine.search(pos, think, stop) {
                Ok(result) => {
                    return EngineResult {
                        search_id: 0,
                        position: pos.clone(),
                        result,
                        engine_name: engine.name().to_string(),
                        note: None,
                    };
                }
                Err(err) => {
                    failure = Some(err);
                    *guard = None; // dropping the engine kills the process
                }
            }
        }
    }

    let mut engine = ChessEngine::with_options(think, tt, default_thread_count());
    let result = engine.search(pos, stop);
    EngineResult {
        search_id: 0,
        position: pos.clone(),
        result,
        engine_name: "Built-in engine".to_string(),
        note: failure.map(|f| format!("Reckless was not available ({f}); used the built-in engine.")),
    }
}

/// Thinking time of the engine when the program starts.
const DEFAULT_THINK_TIME_SECS: u64 = 1;

/// Zoom of the board and of the palettes (percent of the size that fits the window).
const DEFAULT_BOARD_SCALE_PCT: u32 = 100;
const MIN_BOARD_SCALE_PCT: u32 = 50;
const MAX_BOARD_SCALE_PCT: u32 = 300;

/// Width reserved for the "Options & Controls" panel when the board size is computed.
const SIDE_PANEL_WIDTH: f32 = 340.0;

/// Castling right flags, in the order used by `RustChessMoveApp::castling`.
const WHITE_KINGSIDE: usize = 0;
const WHITE_QUEENSIDE: usize = 1;
const BLACK_KINGSIDE: usize = 2;
const BLACK_QUEENSIDE: usize = 3;

pub struct RustChessMoveApp {
    // Game & Board State
    board: Board,
    turn: Color,
    /// Move the ENGINE played or suggests (source, destination). It is the only thing that
    /// gets the yellow highlight: moves made by hand never set it, and any change made
    /// to the board by the user clears it.
    last_move: Option<(Square, Square)>,
    /// Castling rights the user (or the game so far) still has. A right is only
    /// effective while the king and the rook stand on their original squares.
    castling: [bool; 4],
    /// En passant target square, only known right after a move made via `apply_move`.
    ep_square: Option<Square>,
    /// Mirrored board: White's army stands on the 8th-rank side and moves down, Black's
    /// army stands on the 1st-rank side and moves up (like a screenshot taken from
    /// Black's point of view). It is detected automatically from the piece placement
    /// and can be toggled by hand. Flipping the board on screen never changes it.
    mirrored: bool,

    // UI & Interaction state
    selected_square: Option<Square>,
    dragged_piece: Option<(Piece, Option<Square>)>, // (piece, source_square: None if from palette)
    dragged_pos: Option<Pos2>,
    flipped: bool,
    /// Zoom of the board and of the piece palettes, in percent (100 = fit the window).
    board_scale_pct: u32,

    // Engine settings
    think_time_secs: u64,
    auto_move: bool,
    engine_color: Color, // Color::Black or Color::White
    is_calculating: bool,

    // Status / Validation message
    status_message: String,

    // Engine selection
    engine_kind: EngineKind,
    reckless_candidates: Vec<PathBuf>,
    uci_slot: UciSlot,

    // Async engine search
    tt: Arc<Tt>,
    search_id: u64,
    stop_flag: Arc<AtomicBool>,
    tx: Sender<EngineResult>,
    rx: Receiver<EngineResult>,
}

impl RustChessMoveApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self::with_tt(Arc::new(Tt::new(DEFAULT_TT_MB)))
    }

    fn with_tt(tt: Arc<Tt>) -> Self {
        let (tx, rx) = channel();
        let reckless_candidates = uci_engine::find_reckless_candidates();
        let engine_kind = if reckless_candidates.is_empty() {
            EngineKind::Builtin
        } else {
            EngineKind::Reckless
        };

        Self {
            board: Board::default(),
            turn: Color::White,
            last_move: None,
            castling: [true; 4],
            ep_square: None,
            mirrored: false,
            selected_square: None,
            dragged_piece: None,
            dragged_pos: None,
            flipped: false,
            board_scale_pct: DEFAULT_BOARD_SCALE_PCT,
            think_time_secs: DEFAULT_THINK_TIME_SECS,
            auto_move: true,
            engine_color: Color::Black, // Default: engine plays Black
            is_calculating: false,
            status_message: "RustChessMove ready. Move pieces or click 'Calculate next move'."
                .to_string(),
            engine_kind,
            reckless_candidates,
            uci_slot: Arc::new(Mutex::new(None)),
            tt,
            search_id: 0,
            stop_flag: Arc::new(AtomicBool::new(false)),
            tx,
            rx,
        }
    }

    /// Must be called whenever the pieces on the board change. Forgets the en
    /// passant square and cancels a running search, whose result would be stale.
    fn board_changed(&mut self) {
        self.ep_square = None;
        self.last_move = None; // an engine highlight no longer matches the position
        if self.is_calculating {
            self.cancel_search();
            self.status_message = "Position changed: calculation cancelled.".to_string();
        }
    }

    fn cancel_search(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.search_id += 1; // anything still in flight is now stale
        self.is_calculating = false;
    }

    /// Color whose army stands on the 1st-rank side of the board: White normally,
    /// Black on a mirrored board.
    fn rank1_color(&self) -> Color {
        if self.mirrored { Color::Black } else { Color::White }
    }

    fn castling_flag(color: Color, kingside: bool) -> usize {
        match (color, kingside) {
            (Color::White, true) => WHITE_KINGSIDE,
            (Color::White, false) => WHITE_QUEENSIDE,
            (Color::Black, true) => BLACK_KINGSIDE,
            (Color::Black, false) => BLACK_QUEENSIDE,
        }
    }

    /// Records that a piece left (or was captured on) `sq`, which may end a castling right.
    fn note_square_vacated(&mut self, sq: Square) {
        let color = match sq.rank() {
            Rank::First => self.rank1_color(),
            Rank::Eighth => !self.rank1_color(),
            _ => return,
        };
        match sq.file() {
            File::E => {
                self.castling[Self::castling_flag(color, true)] = false;
                self.castling[Self::castling_flag(color, false)] = false;
            }
            File::H => self.castling[Self::castling_flag(color, true)] = false,
            File::A => self.castling[Self::castling_flag(color, false)] = false,
            _ => {}
        }
    }

    /// Rook squares of the castling rights that are really available on the current board.
    fn effective_castling_rights(&self) -> Bitboard {
        let mut rights = Bitboard::EMPTY;
        for color in Color::ALL {
            let rank = if color == self.rank1_color() { Rank::First } else { Rank::Eighth };
            let king_sq = Square::from_coords(File::E, rank);
            if self.board.piece_at(king_sq) != Some(Piece { color, role: Role::King }) {
                continue;
            }
            for (kingside, file) in [(true, File::H), (false, File::A)] {
                let rook_sq = Square::from_coords(file, rank);
                if self.castling[Self::castling_flag(color, kingside)]
                    && self.board.piece_at(rook_sq) == Some(Piece { color, role: Role::Rook })
                {
                    rights.add(rook_sq);
                }
            }
        }
        rights
    }

    /// Detects a mirrored board from the piece placement: the army with the higher
    /// average rank is the one that starts at the top. Sparse positions (endgames) give
    /// no reliable hint, so they keep the current setting.
    fn refresh_orientation(&mut self) {
        let mean = |color: Color| {
            let bb = self.board.by_color(color);
            let sum: f32 = bb.into_iter().map(|sq| (sq as usize / 8) as f32).sum();
            (bb.count(), sum / bb.count().max(1) as f32)
        };
        let (white_count, white_mean) = mean(Color::White);
        let (black_count, black_mean) = mean(Color::Black);
        if white_count >= 5 && black_count >= 5 && (white_mean - black_mean).abs() >= 1.5 {
            self.mirrored = white_mean > black_mean;
        }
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
        self.status_message = format!(
            "Pawn on {target:?} replaced with {:?} {:?}.",
            piece.color, piece.role
        );
        true
    }

    /// Convert board into current shakmaty Chess position if valid
    fn current_chess_position(&self) -> Result<Chess, String> {
        validate_kings(&self.board).map_err(|e| e.to_string())?;

        if (self.board.pawns() & Bitboard::BACKRANKS).any() {
            return Err(
                "A pawn is on its last rank. Drag a piece from the Palette onto it to replace it."
                    .to_string(),
            );
        }

        // A mirrored board is searched as a normal one with the colors swapped: the
        // squares stay the same, so moves can be used on the real board unchanged.
        let mut setup = Setup::empty();
        if self.mirrored {
            setup.board = self.board.clone().into_swapped_colors();
            setup.turn = !self.turn;
        } else {
            setup.board = self.board.clone();
            setup.turn = self.turn;
        }
        setup.castling_rights = self.effective_castling_rights();
        setup.ep_square = self.ep_square;

        let build = |setup: Setup| setup.position::<Chess>(CastlingMode::Standard);

        match build(setup.clone()) {
            Ok(chess) => Ok(chess),
            // A stale en passant square must never make the position unusable.
            Err(_) if setup.ep_square.is_some() => {
                let mut without_ep = setup;
                without_ep.ep_square = None;
                build(without_ep).map_err(|_| illegal_position_message())
            }
            Err(_) => Err(illegal_position_message()),
        }
    }

    /// Trigger calculation in background thread strictly when 'Calculate next move' is clicked
    fn calculate_next_move(&mut self, ctx: &egui::Context) {
        if self.is_calculating {
            return;
        }

        // Set turn strictly to engine_color for calculation
        self.turn = self.engine_color;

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
        let think_time = Duration::from_secs(self.think_time_secs);
        let tt = Arc::clone(&self.tt);
        let stop = Arc::clone(&self.stop_flag);
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        let kind = self.engine_kind;
        let candidates = self.reckless_candidates.clone();
        let slot = Arc::clone(&self.uci_slot);

        let spawned = std::thread::Builder::new()
            .name("engine-search".into())
            .spawn(move || {
                let mut result =
                    run_search(kind, &candidates, &slot, tt, &chess_pos, think_time, &stop);
                result.search_id = search_id;
                let _ = tx.send(result);
                // Wake the UI up so the result shows immediately, even without mouse movement.
                ctx.request_repaint();
            });

        match spawned {
            Ok(_) => {
                self.is_calculating = true;
                self.status_message = format!(
                    "Calculating next move for {:?} - time limit: {} sec...",
                    self.turn, self.think_time_secs
                );
            }
            Err(err) => self.status_message = format!("Error: could not start engine: {err}"),
        }
    }

    /// Make a move on board
    fn apply_move(&mut self, m: Move) {
        let from = m.from().unwrap_or(Square::A1);
        let to = m.to();

        if let Ok(pos) = self.current_chess_position()
            && let Ok(next_pos) = pos.play(m)
        {
            match m {
                Move::Castle { king, rook } => {
                    self.note_square_vacated(king);
                    self.note_square_vacated(rook);
                }
                _ => {
                    self.note_square_vacated(from);
                    self.note_square_vacated(to);
                }
            }
            self.board_changed();
            if self.mirrored {
                self.board = next_pos.board().clone().into_swapped_colors();
                self.turn = !next_pos.turn();
            } else {
                self.board = next_pos.board().clone();
                self.turn = next_pos.turn();
            }
            self.ep_square = next_pos.legal_ep_square();
            self.selected_square = None;
            self.status_message = format!("Move executed: {m}");
        }
    }

    /// Picks the legal move from `from` to `to`; promotions default to a queen.
    fn find_legal_move(legal_moves: &MoveList, from: Square, to: Square) -> Option<Move> {
        legal_moves
            .iter()
            .filter(|m| m.from() == Some(from) && m.to() == to)
            .max_by_key(|m| m.promotion().map_or(0, |r| r as u8))
            .copied()
    }

    fn describe_result(result: &SearchResult) -> String {
        let eval = match result.mate_in() {
            Some(n) if n > 0 => format!("mate in {n}"),
            Some(n) => format!("mated in {}", -n),
            None => format!("{:+.2}", f64::from(result.score) / 100.0),
        };
        let nodes = if result.nodes >= 1_000_000 {
            format!("{:.1}M nodes", result.nodes as f64 / 1e6)
        } else {
            format!("{}k nodes", result.nodes / 1000)
        };
        format!(
            "depth {}, eval {eval}, {nodes}, {:.1}s",
            result.depth,
            result.elapsed.as_secs_f32()
        )
    }

    /// Principal variation in SAN (first few moves only).
    fn format_pv(pos: &Chess, pv: &[Move]) -> String {
        let mut pos = pos.clone();
        pv.iter()
            .take(6)
            .map(|&m| SanPlus::from_move_and_play_unchecked(&mut pos, m).to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// Handles a finished background search.
    fn handle_engine_result(&mut self, res: EngineResult) {
        if res.search_id != self.search_id {
            return; // stale: the position changed or the search was cancelled
        }
        self.is_calculating = false;

        let Some(m) = res.result.best_move else {
            self.status_message = "Engine: No legal moves available or game ended!".to_string();
            return;
        };

        let san = SanPlus::from_move(res.position.clone(), m);
        let stats = format!("{}, {}", res.engine_name, Self::describe_result(&res.result));
        let line = Self::format_pv(&res.position, &res.result.pv);
        let note = res.note.as_deref().map(|n| format!("\n{n}")).unwrap_or_default();

        if self.auto_move {
            // Automatically execute move on board, then highlight what the engine did
            self.apply_move(m);
            self.last_move = Some((m.from().unwrap_or(Square::A1), m.to()));
            self.status_message =
                format!("Engine calculated & played: {san} ({stats})\nLine: {line}{note}");
        } else {
            // Highlight move source & destination WITHOUT moving piece on board!
            let from = m.from().unwrap_or(Square::A1);
            self.last_move = Some((from, m.to()));
            self.status_message = format!(
                "Engine calculated move: {san} ({stats}) (Highlighted on board)\nLine: {line}{note}"
            );
        }
    }

    /// Returns solid piece symbol for role
    fn role_symbol(role: Role) -> &'static str {
        match role {
            Role::King => "♚",
            Role::Queen => "♛",
            Role::Rook => "♜",
            Role::Bishop => "♝",
            Role::Knight => "♞",
            Role::Pawn => "♟",
        }
    }

    /// Draw piece with crisp filled graphics and solid White interior.
    /// The glyph is laid out once and re-used for the outline and the fill.
    fn draw_piece(painter: &egui::Painter, center: Pos2, piece: Piece, square_size: f32) {
        let galley = painter.layout_no_wrap(
            Self::role_symbol(piece.role).to_owned(),
            FontId::proportional(square_size * 0.72),
            Color32::WHITE,
        );
        let top_left = center - galley.size() / 2.0;

        let (outline_color, fill_color, offsets): (Color32, Color32, &[(f32, f32)]) =
            if piece.color == Color::White {
                // White Piece: black silhouette first, then white fill on top
                (
                    Color32::from_rgb(20, 20, 20),
                    Color32::WHITE,
                    &[
                        (-1.5, 0.0),
                        (1.5, 0.0),
                        (0.0, -1.5),
                        (0.0, 1.5),
                        (-1.0, -1.0),
                        (1.0, 1.0),
                        (-1.0, 1.0),
                        (1.0, -1.0),
                    ],
                )
            } else {
                // Black Piece: dark body with subtle light outline
                (
                    Color32::from_rgb(220, 220, 220),
                    Color32::from_rgb(15, 15, 15),
                    &[(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)],
                )
            };

        for &(dx, dy) in offsets {
            painter.galley_with_override_text_color(
                top_left + Vec2::new(dx, dy),
                galley.clone(),
                outline_color,
            );
        }
        painter.galley_with_override_text_color(top_left, galley, fill_color);
    }

    /// Renders piece palette with direct drag & drop support
    fn render_palette(&mut self, ui: &mut egui::Ui, color: Color) {
        let scale = self.board_scale();
        ui.horizontal(|ui| {
            ui.label(format!("{color:?} Palette: "));

            let roles = [
                Role::King,
                Role::Queen,
                Role::Rook,
                Role::Bishop,
                Role::Knight,
                Role::Pawn,
            ];

            for role in roles {
                let piece = Piece { color, role };
                let symbol = Self::role_symbol(role);

                // Mirror images of each other: Black pieces on light squares, White
                // pieces on dark squares. The tile itself is the button, so there is no
                // second rectangle drawn around the glyph.
                let (glyph_color, tile_color) = if color == Color::White {
                    (Color32::WHITE, Color32::from_gray(40))
                } else {
                    (Color32::BLACK, Color32::from_gray(200))
                };
                let piece_text = egui::RichText::new(symbol)
                    .font(FontId::proportional(28.0 * scale))
                    .color(glyph_color);

                let piece_btn = ui.add(
                    egui::Button::new(piece_text)
                        .fill(tile_color)
                        .stroke(egui::Stroke::new(1.0, Color32::from_gray(110)))
                        .min_size(Vec2::splat(44.0 * scale))
                        .sense(Sense::click_and_drag()),
                );

                // Direct Drag & Drop or Click from palette
                if (piece_btn.drag_started()
                    || piece_btn.clicked()
                    || piece_btn.is_pointer_button_down_on())
                    && self.dragged_piece.is_none()
                {
                    self.dragged_piece = Some((piece, None));
                    if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                        self.dragged_pos = Some(pos);
                    }
                    self.status_message = format!(
                        "Dragging {:?} {:?} from palette.",
                        piece.color, piece.role
                    );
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

    /// Zoom factor of the board and palettes (1.0 = the size that fits the window).
    fn board_scale(&self) -> f32 {
        self.board_scale_pct.clamp(MIN_BOARD_SCALE_PCT, MAX_BOARD_SCALE_PCT) as f32 / 100.0
    }

    /// Render 8x8 Chess Board. `fit_size` is the side that fits the window at 100 %.
    fn render_board(&mut self, ui: &mut egui::Ui, fit_size: f32) {
        let board_size = (fit_size * self.board_scale()).max(160.0);
        let (response, painter) =
            ui.allocate_painter(Vec2::splat(board_size), Sense::click_and_drag());
        let board_rect = response.rect;
        let square_size = board_size / 8.0;
        let flipped = self.flipped;

        // Colors
        let light_square_color = Color32::from_rgb(240, 217, 181);
        let dark_square_color = Color32::from_rgb(181, 136, 99);
        let highlight_move_color = Color32::from_rgba_unmultiplied(205, 210, 106, 180);
        let selected_square_color = Color32::from_rgba_unmultiplied(100, 110, 255, 180);
        let legal_hint_color = Color32::from_rgba_unmultiplied(40, 180, 40, 180);

        // Map visual (row, col) -> Square
        let get_square = |row: usize, col: usize| -> Square {
            let (rank_idx, file_idx) = if !flipped { (7 - row, col) } else { (row, 7 - col) };
            Square::new((rank_idx * 8 + file_idx) as u32)
        };

        // Legal moves are only needed while a piece is selected (hints and the second click).
        let legal_moves = if self.selected_square.is_some() {
            self.current_chess_position()
                .map(|pos| pos.legal_moves())
                .unwrap_or_default()
        } else {
            MoveList::new()
        };

        let mut legal_dests_for_selected = Bitboard::EMPTY;
        if let Some(sel_sq) = self.selected_square {
            for m in &legal_moves {
                if m.from() == Some(sel_sq) {
                    legal_dests_for_selected.add(m.to());
                }
            }
        }

        // Pointer position; fall back to the last known one when it left the window.
        let pointer_pos = ui.input(|i| i.pointer.interact_pos().or(i.pointer.latest_pos()));
        if let Some(pos) = pointer_pos {
            self.dragged_pos = Some(pos);
        }

        let hovered_square = pointer_pos.and_then(|pos| {
            if !board_rect.contains(pos) {
                return None;
            }
            let col = ((pos.x - board_rect.min.x) / square_size).floor() as usize;
            let row = ((pos.y - board_rect.min.y) / square_size).floor() as usize;
            (col < 8 && row < 8).then(|| get_square(row, col))
        });

        // Drag start on board square
        if response.drag_started()
            && let Some(clicked_sq) = hovered_square
            && let Some(piece) = self.board.piece_at(clicked_sq)
        {
            // Pick up piece from board
            self.board_changed();
            self.note_square_vacated(clicked_sq);
            self.dragged_piece = Some((piece, Some(clicked_sq)));
            let _ = self.board.remove_piece_at(clicked_sq);
            self.selected_square = None;
        }

        // Drag release
        if ui.input(|i| i.pointer.any_released())
            && let Some((piece, src_sq)) = self.dragged_piece.take()
        {
            match (hovered_square, src_sq) {
                // Palette piece dropped on the board: check palette limits
                (Some(target_sq), None) => {
                    if self.try_promote_from_palette(target_sq, piece) {
                        // Pawn on its last rank replaced, nothing else to do
                    } else if let Err(err) = can_place_from_palette(&self.board, piece) {
                        self.status_message = format!("Error: {err}");
                    } else {
                        self.board_changed();
                        if self.board.piece_at(target_sq).is_some() {
                            self.note_square_vacated(target_sq);
                        }
                        self.board.set_piece_at(target_sq, piece);
                        self.status_message = format!("Placed {piece:?} on {target_sq:?}");
                    }
                }
                // Freely place/reposition piece on board square
                (Some(target_sq), Some(from_sq)) => {
                    self.board_changed();
                    if self.board.piece_at(target_sq).is_some() {
                        self.note_square_vacated(target_sq);
                    }
                    self.board.set_piece_at(target_sq, piece);
                    self.status_message =
                        format!("Moved {piece:?} from {from_sq:?} to {target_sq:?}");
                }
                // Released OFF-BOARD: Remove piece permanently!
                (None, Some(_)) => {
                    self.status_message = format!("Removed {piece:?} from board.");
                }
                (None, None) => {
                    self.status_message = "Cancelled piece placement.".to_string();
                }
            }
        }

        // Regular clicks (Select / Move)
        if response.clicked()
            && let Some(clicked_sq) = hovered_square
        {
            if let Some(sel_sq) = self.selected_square {
                if sel_sq == clicked_sq {
                    self.selected_square = None;
                } else if let Some(found_move) =
                    Self::find_legal_move(&legal_moves, sel_sq, clicked_sq)
                {
                    // Legal move
                    self.apply_move(found_move);
                } else if let Some(piece) = self.board.piece_at(sel_sq) {
                    // Move freely to square
                    self.board_changed();
                    self.note_square_vacated(sel_sq);
                    if self.board.piece_at(clicked_sq).is_some() {
                        self.note_square_vacated(clicked_sq);
                    }
                    let _ = self.board.remove_piece_at(sel_sq);
                    self.board.set_piece_at(clicked_sq, piece);
                    self.selected_square = None;
                    self.status_message = format!("Free move from {sel_sq:?} to {clicked_sq:?}");
                } else {
                    self.selected_square = None;
                }
            } else if self.board.piece_at(clicked_sq).is_some() {
                self.selected_square = Some(clicked_sq);
            }
        }

        // Secondary click / Right click to clear square
        if response.secondary_clicked()
            && let Some(clicked_sq) = hovered_square
        {
            self.board_changed();
            self.note_square_vacated(clicked_sq);
            let _ = self.board.remove_piece_at(clicked_sq);
            self.status_message = format!("Removed piece from {clicked_sq:?}");
        }

        // Render board grid
        for row in 0..8 {
            for col in 0..8 {
                let sq = get_square(row, col);
                let is_light = (row + col) % 2 == 0;
                let sq_color = if is_light { light_square_color } else { dark_square_color };

                let sq_min = Pos2::new(
                    board_rect.min.x + col as f32 * square_size,
                    board_rect.min.y + row as f32 * square_size,
                );
                let sq_rect = Rect::from_min_size(sq_min, Vec2::splat(square_size));

                // Paint square base
                painter.rect_filled(sq_rect, 0.0, sq_color);

                // Last move highlight (Source & Destination)
                if let Some((from_sq, to_sq)) = self.last_move
                    && (sq == from_sq || sq == to_sq)
                {
                    painter.rect_filled(sq_rect, 0.0, highlight_move_color);
                }

                // Selected square highlight
                if self.selected_square == Some(sq) {
                    painter.rect_filled(sq_rect, 0.0, selected_square_color);
                }

                // Pawn on its last rank: waiting to be replaced from the Palette
                if self.is_pawn_on_last_rank(sq) {
                    painter.rect_filled(
                        sq_rect,
                        0.0,
                        Color32::from_rgba_unmultiplied(235, 120, 40, 150),
                    );
                }

                // Legal destination hint
                if legal_dests_for_selected.contains(sq) {
                    painter.circle_filled(sq_rect.center(), square_size * 0.18, legal_hint_color);
                }

                // Render piece if present
                if let Some(piece) = self.board.piece_at(sq) {
                    Self::draw_piece(&painter, sq_rect.center(), piece, square_size);
                }

                // Coordinate annotations on board edges
                if col == 0 {
                    let rank_char = if !flipped {
                        (b'1' + (7 - row) as u8) as char
                    } else {
                        (b'1' + row as u8) as char
                    };
                    painter.text(
                        Pos2::new(sq_rect.min.x + 4.0, sq_rect.min.y + 4.0),
                        Align2::LEFT_TOP,
                        rank_char.to_string(),
                        FontId::proportional(12.0),
                        Color32::GRAY,
                    );
                }
                if row == 7 {
                    let file_char = if !flipped {
                        (b'a' + col as u8) as char
                    } else {
                        (b'a' + (7 - col) as u8) as char
                    };
                    painter.text(
                        Pos2::new(sq_rect.max.x - 10.0, sq_rect.max.y - 14.0),
                        Align2::LEFT_TOP,
                        file_char.to_string(),
                        FontId::proportional(12.0),
                        Color32::GRAY,
                    );
                }
            }
        }

        // Render dragged piece at cursor position if currently dragging
        if let Some((drag_piece, _)) = self.dragged_piece
            && let Some(pos) = self.dragged_pos
        {
            Self::draw_piece(&painter, pos, drag_piece, square_size * 1.1);
        }
    }

    fn reset_board(&mut self) {
        if self.is_calculating {
            self.cancel_search();
        }
        self.board = Board::default();
        self.turn = Color::White;
        self.last_move = None;
        self.selected_square = None;
        self.castling = [true; 4];
        self.ep_square = None;
        self.mirrored = false;
        self.status_message = "Board reset to initial position.".to_string();
    }
}

fn illegal_position_message() -> String {
    "Illegal position on chess board! Check piece placements or invalid checks.".to_string()
}

impl Drop for RustChessMoveApp {
    fn drop(&mut self) {
        // Make sure the external engine process does not outlive the program.
        self.stop_flag.store(true, Ordering::Relaxed);
        let mut guard = self.uci_slot.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
}

impl eframe::App for RustChessMoveApp {
    fn logic(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Handle incoming background engine calculation results
        let mut got_result = false;
        while let Ok(res) = self.rx.try_recv() {
            self.handle_engine_result(res);
            got_result = true;
        }
        if got_result {
            ctx.request_repaint();
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.refresh_orientation();

        egui::CentralPanel::default_margins().show(ui, |ui| {
            ui.heading("RustChessMove");
            ui.separator();

            // Side of the board that fits the window at 100 % zoom. It has to be measured
            // before the scroll area below, whose content area is unbounded.
            let avail = ui.available_size();
            let fit_size = (avail.x - SIDE_PANEL_WIDTH).min(avail.y - 130.0).max(320.0);

            // A zoomed board can be larger than the window: scroll instead of clipping.
            egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
                ui.horizontal(|ui| {
                    // Main board and palettes panel on left
                    ui.vertical(|ui| {
                        // Top piece palette (Black if not flipped, White if flipped)
                        let top_color = if !self.flipped { Color::Black } else { Color::White };
                        self.render_palette(ui, top_color);

                        ui.add_space(5.0);

                        // Board
                        self.render_board(ui, fit_size);

                        ui.add_space(5.0);

                        // Bottom piece palette (White if not flipped, Black if flipped)
                        let bottom_color = if !self.flipped { Color::White } else { Color::Black };
                        self.render_palette(ui, bottom_color);
                    });

                    ui.add_space(15.0);

                    // Control panel on right
                    ui.vertical(|ui| {
                        ui.group(|ui| {
                            ui.heading("Options & Controls");
                            ui.separator();

                            // Thinking time slider (1 to 30 seconds)
                            ui.horizontal(|ui| {
                                ui.label("Thinking time (seconds):");
                                ui.add(egui::Slider::new(&mut self.think_time_secs, 1..=30));
                            });

                            ui.add_space(5.0);

                            // Move automatically checkbox
                            ui.checkbox(&mut self.auto_move, "Move automatically");

                            ui.add_space(10.0);

                            // Engine side selector (Black or White)
                            ui.horizontal(|ui| {
                                ui.label("Engine plays as:");
                                ui.radio_value(&mut self.engine_color, Color::Black, "Black");
                                ui.radio_value(&mut self.engine_color, Color::White, "White");
                            });

                            ui.add_space(10.0);

                            // Which engine calculates the moves
                            ui.horizontal(|ui| {
                                ui.label("Engine:");
                                ui.add_enabled_ui(!self.reckless_candidates.is_empty(), |ui| {
                                    ui.radio_value(
                                        &mut self.engine_kind,
                                        EngineKind::Reckless,
                                        "Reckless",
                                    );
                                });
                                ui.radio_value(&mut self.engine_kind, EngineKind::Builtin, "Built-in");
                            });
                            if self.reckless_candidates.is_empty() {
                                ui.label(
                                    egui::RichText::new(
                                        "Reckless not found next to the program: using the built-in engine.",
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
                                        &mut self.board_scale_pct,
                                        MIN_BOARD_SCALE_PCT..=MAX_BOARD_SCALE_PCT,
                                    )
                                    .suffix(" %"),
                                );
                                if ui.small_button("Reset").clicked() {
                                    self.board_scale_pct = DEFAULT_BOARD_SCALE_PCT;
                                }
                            });

                            ui.add_space(15.0);

                            // Calculate next move button
                            if ui
                                .add_enabled(
                                    !self.is_calculating,
                                    egui::Button::new("♟ Calculate next move")
                                        .min_size(Vec2::new(200.0, 40.0)),
                                )
                                .clicked()
                            {
                                self.calculate_next_move(&ctx);
                            }

                            // Stop button: ends the search early and keeps the best move so far
                            if self.is_calculating
                                && ui
                                    .add(egui::Button::new("Stop").min_size(Vec2::new(200.0, 24.0)))
                                    .clicked()
                            {
                                self.stop_flag.store(true, Ordering::Relaxed);
                            }

                            ui.add_space(15.0);

                            // Flip Board and Reset Board buttons stacked vertically
                            if ui
                                .add(egui::Button::new("🔄 Flip Board").min_size(Vec2::new(200.0, 32.0)))
                                .clicked()
                            {
                                self.flipped = !self.flipped;
                            }

                            ui.add_space(5.0);

                            if ui
                                .add(egui::Button::new("Reset Board").min_size(Vec2::new(200.0, 32.0)))
                                .clicked()
                            {
                                self.reset_board();
                            }
                        });

                        ui.add_space(10.0);

                        // Status box
                        ui.group(|ui| {
                            ui.label(egui::RichText::new("Status / Info:").strong());
                            ui.label(&self.status_message);

                            if self.is_calculating {
                                ui.spinner();
                            }
                        });
                    });
                });
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_app() -> RustChessMoveApp {
        let mut app = RustChessMoveApp::with_tt(Arc::new(Tt::new(1)));
        app.engine_kind = EngineKind::Builtin; // deterministic, no external process
        app.auto_move = false; // most tests inspect the engine's suggestion
        app
    }

    #[test]
    fn test_default_settings() {
        let app = RustChessMoveApp::with_tt(Arc::new(Tt::new(1)));
        assert_eq!(app.think_time_secs, 1);
        assert!(app.auto_move);
        assert_eq!(app.board_scale_pct, 100);
    }

    #[test]
    fn test_board_scale_is_clamped() {
        let mut app = test_app();
        app.board_scale_pct = 1;
        assert_eq!(app.board_scale(), MIN_BOARD_SCALE_PCT as f32 / 100.0);
        app.board_scale_pct = 10_000;
        assert_eq!(app.board_scale(), MAX_BOARD_SCALE_PCT as f32 / 100.0);
    }

    #[test]
    fn test_engine_move_is_highlighted_with_and_without_auto_move() {
        for auto in [false, true] {
            let mut app = test_app();
            app.auto_move = auto;
            app.think_time_secs = 1;
            app.engine_color = Color::White;
            app.calculate_next_move(&egui::Context::default());
            let res = app.rx.recv_timeout(Duration::from_secs(10)).expect("engine result");
            let m = res.result.best_move.expect("a move");
            app.handle_engine_result(res);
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
        app.board.set_piece_at(Square::E1, Piece { color: Color::White, role: Role::King });
        app.board.set_piece_at(Square::H1, Piece { color: Color::Black, role: Role::King });
        app.board.set_piece_at(Square::A7, Piece { color: Color::White, role: Role::Pawn });
        app.castling = [false; 4];
        let pos = app.current_chess_position().unwrap();
        let legal = pos.legal_moves();
        let m = RustChessMoveApp::find_legal_move(&legal, Square::A7, Square::A8).unwrap();
        assert_eq!(m.promotion(), Some(Role::Queen));
    }

    fn bare_kings() -> RustChessMoveApp {
        let mut app = test_app();
        app.board = Board::empty();
        app.board.set_piece_at(Square::E1, Piece { color: Color::White, role: Role::King });
        app.board.set_piece_at(Square::E8, Piece { color: Color::Black, role: Role::King });
        app.castling = [false; 4];
        app
    }

    #[test]
    fn test_white_pawn_on_last_rank_can_be_replaced_by_any_piece() {
        for role in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight, Role::Pawn] {
            for sq in [Square::A8, Square::C8, Square::H8] {
                let mut app = bare_kings();
                let white_pawn = Piece { color: Color::White, role: Role::Pawn };
                app.board.set_piece_at(sq, white_pawn);
                assert!(app.is_pawn_on_last_rank(sq));
                assert!(app.current_chess_position().is_err(), "pawn on last rank is illegal");

                let piece = Piece { color: Color::White, role };
                assert!(app.try_promote_from_palette(sq, piece));
                assert_eq!(app.board.piece_at(sq), Some(piece));
            }
        }
    }

    #[test]
    fn test_black_pawn_on_last_rank_can_be_replaced_by_any_piece() {
        for role in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight, Role::Pawn] {
            let mut app = bare_kings();
            app.board.set_piece_at(Square::B1, Piece { color: Color::Black, role: Role::Pawn });
            let piece = Piece { color: Color::Black, role };
            assert!(app.try_promote_from_palette(Square::B1, piece));
            assert_eq!(app.board.piece_at(Square::B1), Some(piece));
        }
    }

    #[test]
    fn test_promotion_rank_ignores_board_flip() {
        let mut app = bare_kings();
        app.board.set_piece_at(Square::C8, Piece { color: Color::White, role: Role::Pawn });
        app.board.set_piece_at(Square::D1, Piece { color: Color::Black, role: Role::Pawn });
        for flipped in [false, true] {
            app.flipped = flipped;
            assert!(app.is_pawn_on_last_rank(Square::C8));
            assert!(app.is_pawn_on_last_rank(Square::D1));
        }
    }

    #[test]
    fn test_pawns_on_their_own_start_side_are_not_promotable() {
        let mut app = bare_kings();
        // a white pawn on rank 1 / black pawn on rank 8 are not "last rank" squares for them
        app.board.set_piece_at(Square::C7, Piece { color: Color::White, role: Role::Pawn });
        app.board.set_piece_at(Square::C2, Piece { color: Color::Black, role: Role::Pawn });
        assert!(!app.is_pawn_on_last_rank(Square::C7));
        assert!(!app.is_pawn_on_last_rank(Square::C2));
        assert!(!app.try_promote_from_palette(
            Square::C7,
            Piece { color: Color::White, role: Role::Queen }
        ));
    }

    #[test]
    fn test_promotion_ignores_palette_limits_but_never_exceeds_eight_pawns() {
        let mut app = bare_kings();
        // already a queen on the board: normal palette placement would be refused
        app.board.set_piece_at(Square::D1, Piece { color: Color::White, role: Role::Queen });
        let queen = Piece { color: Color::White, role: Role::Queen };
        assert!(can_place_from_palette(&app.board, queen).is_err());
        app.board.set_piece_at(Square::A8, Piece { color: Color::White, role: Role::Pawn });
        assert!(app.try_promote_from_palette(Square::A8, queen), "extra queen via promotion");

        // 8 white pawns, one of them on the last rank: replacing it with a pawn keeps 8
        let mut app = bare_kings();
        for file in 0..7u32 {
            app.board.set_piece_at(
                Square::new(8 + file),
                Piece { color: Color::White, role: Role::Pawn },
            );
        }
        app.board.set_piece_at(Square::C8, Piece { color: Color::White, role: Role::Pawn });
        let pawn = Piece { color: Color::White, role: Role::Pawn };
        assert_eq!(app.board.by_piece(pawn).count(), 8);
        assert!(can_place_from_palette(&app.board, pawn).is_err(), "9th pawn is refused");
        assert!(app.try_promote_from_palette(Square::C8, pawn));
        assert_eq!(app.board.by_piece(pawn).count(), 8);
    }

    #[test]
    fn test_promotion_rejects_kings_and_wrong_colors() {
        let mut app = bare_kings();
        app.board.set_piece_at(Square::C8, Piece { color: Color::White, role: Role::Pawn });
        assert!(!app.try_promote_from_palette(
            Square::C8,
            Piece { color: Color::White, role: Role::King }
        ));
        assert!(!app.try_promote_from_palette(
            Square::C8,
            Piece { color: Color::Black, role: Role::Queen }
        ));
        assert_eq!(
            app.board.piece_at(Square::C8),
            Some(Piece { color: Color::White, role: Role::Pawn })
        );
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
        assert!(app.mirrored);
        app.reset_board();
        assert!(!app.mirrored);
        app.refresh_orientation();
        assert!(!app.mirrored);
    }

    #[test]
    fn test_sparse_positions_keep_the_orientation() {
        let mut app = bare_kings();
        app.mirrored = true;
        app.refresh_orientation();
        assert!(app.mirrored);
        app.mirrored = false;
        app.refresh_orientation();
        assert!(!app.mirrored);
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
        assert_eq!(
            app.board.piece_at(Square::E4),
            Some(Piece { color: Color::Black, role: Role::Pawn })
        );
        assert_eq!(app.turn, Color::White);
        assert_eq!(app.last_move, None);
    }

    #[test]
    fn test_mirrored_last_ranks_for_promotion() {
        let mut app = mirrored_start();
        let _ = app.board.remove_piece_at(Square::C8);
        // Black army is at the bottom: its pawns advance to rank 8
        app.board.set_piece_at(Square::C8, Piece { color: Color::Black, role: Role::Pawn });
        // White army is at the top: its pawns advance to rank 1
        app.board.set_piece_at(Square::D1, Piece { color: Color::White, role: Role::Pawn });
        // ... and the usual last ranks are NOT last ranks for the opposite colors
        app.board.set_piece_at(Square::F8, Piece { color: Color::White, role: Role::Pawn });
        app.board.set_piece_at(Square::G1, Piece { color: Color::Black, role: Role::Pawn });
        for flipped in [false, true] {
            app.flipped = flipped;
            assert!(app.is_pawn_on_last_rank(Square::C8));
            assert!(app.is_pawn_on_last_rank(Square::D1));
            assert!(!app.is_pawn_on_last_rank(Square::F8));
            assert!(!app.is_pawn_on_last_rank(Square::G1));
        }
        let black_queen = Piece { color: Color::Black, role: Role::Queen };
        assert!(app.try_promote_from_palette(Square::C8, black_queen));
        let white_pawn = Piece { color: Color::White, role: Role::Pawn };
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
        assert!(!app.castling[BLACK_KINGSIDE] && !app.castling[BLACK_QUEENSIDE]);
        assert!(app.castling[WHITE_KINGSIDE] && app.castling[WHITE_QUEENSIDE]);
    }

    #[test]
    fn test_mirrored_engine_plays_a_legal_move_for_the_bottom_army() {
        let mut app = mirrored_start();
        app.engine_color = Color::Black;
        app.think_time_secs = 1;
        app.calculate_next_move(&egui::Context::default());
        let res = app.rx.recv_timeout(Duration::from_secs(10)).expect("engine result");
        let m = res.result.best_move.expect("a move");
        // Black's army is at the bottom, so its first move starts on rank 1 or 2
        assert!(matches!(m.from().unwrap().rank(), Rank::First | Rank::Second));
        app.handle_engine_result(res);
        assert!(app.last_move.is_some());
    }

    #[test]
    fn test_missing_reckless_falls_back_to_the_built_in_engine() {
        let mut app = test_app();
        app.engine_kind = EngineKind::Reckless;
        app.reckless_candidates = vec![PathBuf::from("/definitely/not/here/reckless")];
        app.think_time_secs = 1;
        app.engine_color = Color::White;
        app.calculate_next_move(&egui::Context::default());
        let res = app.rx.recv_timeout(Duration::from_secs(15)).expect("engine result");
        assert_eq!(res.engine_name, "Built-in engine");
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
        app.reckless_candidates = candidates;
        app.think_time_secs = 1;
        app.engine_color = Color::White;
        let ctx = egui::Context::default();

        // Two searches in a row reuse the same engine process.
        for _ in 0..2 {
            app.calculate_next_move(&ctx);
            let res = app.rx.recv_timeout(Duration::from_secs(20)).expect("engine result");
            assert!(res.engine_name.contains("Reckless"), "engine: {}", res.engine_name);
            assert!(res.note.is_none());
            app.handle_engine_result(res);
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
        app.reckless_candidates = candidates;
        app.engine_color = Color::Black;
        app.think_time_secs = 1;
        app.calculate_next_move(&egui::Context::default());
        let res = app.rx.recv_timeout(Duration::from_secs(20)).expect("engine result");
        let m = res.result.best_move.expect("a move");
        assert!(matches!(m.from().unwrap().rank(), Rank::First | Rank::Second));
    }

    #[test]
    fn test_stale_engine_results_are_ignored() {
        let mut app = test_app();
        app.is_calculating = true;
        app.search_id = 5;
        let chess = Chess::default();
        let m = chess.legal_moves()[0];
        let result = SearchResult {
            best_move: Some(m),
            score: 0,
            depth: 1,
            nodes: 1,
            elapsed: Duration::ZERO,
            pv: vec![m],
        };
        app.handle_engine_result(EngineResult {
            search_id: 4,
            position: chess,
            result,
            engine_name: "test".to_string(),
            note: None,
        });
        assert!(app.is_calculating, "a stale result must not finish the current search");
        assert!(app.last_move.is_none());
    }

    #[test]
    fn test_editing_board_cancels_running_search() {
        let mut app = test_app();
        app.is_calculating = true;
        let id = app.search_id;
        app.board_changed();
        assert!(!app.is_calculating);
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
        assert!(app.is_calculating);
        let res = app.rx.recv_timeout(Duration::from_secs(10)).expect("engine result");
        app.handle_engine_result(res);
        assert!(!app.is_calculating);
        assert!(app.last_move.is_some());
    }
}
