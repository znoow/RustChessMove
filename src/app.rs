use shakmaty::san::SanPlus;
use shakmaty::{Chess, Color, Move, MoveList, Piece, Position, Role, Square};
#[cfg(test)]
use shakmaty::{Board, Rank};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::engine::{
    ChessEngine, DEFAULT_TT_MB, SearchResult, Tt, can_place_from_palette, default_thread_count,
};
use crate::game_state::GameState;
use crate::uci_engine::{self, UciEngine};

pub struct EngineResult {
    search_id: u64,
    position: Chess,
    result: SearchResult,
    engine_name: String,
    note: Option<String>,
}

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
                match UciEngine::start(path, uci_engine::default_threads()) {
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


#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EngineKind {
    Reckless,
    Builtin,
}

type UciSlot = Arc<Mutex<Option<UciEngine>>>;

struct EngineReceiver(Mutex<Receiver<EngineResult>>);

impl EngineReceiver {
    fn new(receiver: Receiver<EngineResult>) -> Self {
        Self(Mutex::new(receiver))
    }

    fn try_recv(&self) -> Result<EngineResult, std::sync::mpsc::TryRecvError> {
        self.0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .try_recv()
    }

    #[cfg(test)]
    fn recv_timeout(
        &self,
        timeout: Duration,
    ) -> Result<EngineResult, std::sync::mpsc::RecvTimeoutError> {
        self.0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .recv_timeout(timeout)
    }
}

const DEFAULT_THINK_TIME_SECS: u64 = 1;
pub(crate) const DEFAULT_BOARD_SCALE_PCT: u32 = 100;
pub(crate) const MIN_BOARD_SCALE_PCT: u32 = 50;
pub(crate) const MAX_BOARD_SCALE_PCT: u32 = 150;
pub(crate) const BASE_BOARD_SIZE: f32 = 480.0;
pub(crate) const ENGINE_IDLE_RELEASE: Duration = Duration::from_secs(60);
#[cfg(test)]
const WHITE_KINGSIDE: usize = 0;
#[cfg(test)]
const WHITE_QUEENSIDE: usize = 1;
#[cfg(test)]
const BLACK_KINGSIDE: usize = 2;
#[cfg(test)]
const BLACK_QUEENSIDE: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SurfaceTarget {
    Board(Square),
    Palette(Piece),
    Outside,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SurfaceButton {
    Primary,
    Secondary,
}

pub(crate) struct RustChessMoveApp {
    pub(crate) state: GameState,
    pub(crate) flipped: bool,
    pub(crate) board_scale_pct: u32,
    pub(crate) think_time_secs: u64,
    pub(crate) auto_move: bool,
    pub(crate) engine_color: Color,
    pub(crate) is_calculating: bool,
    pub(crate) status_message: String,
    pub(crate) engine_kind: EngineKind,
    reckless_candidates: Vec<PathBuf>,
    uci_slot: UciSlot,
    tt: Arc<Tt>,
    search_id: u64,
    stop_flag: Arc<AtomicBool>,
    tx: Sender<EngineResult>,
    rx: EngineReceiver,
}

impl std::ops::Deref for RustChessMoveApp {
    type Target = GameState;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl std::ops::DerefMut for RustChessMoveApp {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.state
    }
}

impl RustChessMoveApp {
    pub(crate) fn new() -> Self {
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
            state: GameState::default(),
            flipped: false,
            board_scale_pct: DEFAULT_BOARD_SCALE_PCT,
            think_time_secs: DEFAULT_THINK_TIME_SECS,
            auto_move: true,
            engine_color: Color::Black,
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
            rx: EngineReceiver::new(rx),
        }
    }

    fn board_changed(&mut self) {
        self.ep_square = None;
        self.last_move = None;
        if self.is_calculating {
            self.cancel_search();
            self.status_message = "Position changed: calculation cancelled.".to_string();
        }
    }

    fn cancel_search(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.search_id += 1;
        self.is_calculating = false;
    }

    fn take_piece(&mut self, sq: Square) -> Option<Piece> {
        self.board_changed();
        self.note_square_vacated(sq);
        let piece = self.board.remove_piece_at(sq);
        self.refresh_orientation();
        piece
    }

    fn place_piece(&mut self, sq: Square, piece: Piece) {
        self.board_changed();
        if self.board.piece_at(sq).is_some() {
            self.note_square_vacated(sq);
        }
        self.board.set_piece_at(sq, piece);
        self.refresh_orientation();
    }

    pub(crate) fn try_promote_from_palette(&mut self, target: Square, piece: Piece) -> bool {
        if piece.role == Role::King
            || !self.is_pawn_on_last_rank(target)
            || self.board.piece_at(target).map(|p| p.color) != Some(piece.color)
        {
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

    fn place_from_palette(&mut self, target: Square, piece: Piece) {
        if self.try_promote_from_palette(target, piece) {
            return;
        }
        if let Err(err) = can_place_from_palette(&self.board, piece) {
            self.status_message = format!("Error: {err}");
        } else {
            self.place_piece(target, piece);
            self.status_message = format!("Placed {piece:?} on {target:?}");
        }
    }

    /// Apply a click or a completed drag from the board or either palette.
    pub(crate) fn handle_surface_gesture(
        &mut self,
        source: SurfaceTarget,
        destination: SurfaceTarget,
        moved: bool,
        button: SurfaceButton,
    ) {
        if button == SurfaceButton::Secondary {
            if let SurfaceTarget::Board(square) = destination {
                self.take_piece(square);
                self.status_message = format!("Removed piece from {square:?}");
            }
            return;
        }

        if moved {
            match (source, destination) {
                (SurfaceTarget::Palette(piece), SurfaceTarget::Board(target)) => {
                    self.place_from_palette(target, piece);
                    self.selected_palette_piece = None;
                }
                (SurfaceTarget::Board(from), SurfaceTarget::Board(to)) => {
                    if let Some(piece) = self.take_piece(from) {
                        self.place_piece(to, piece);
                        self.selected_square = None;
                        self.status_message = format!("Moved {piece:?} from {from:?} to {to:?}");
                    }
                }
                (SurfaceTarget::Board(from), SurfaceTarget::Outside) => {
                    if let Some(piece) = self.take_piece(from) {
                        self.selected_square = None;
                        self.status_message = format!("Removed {piece:?} from board.");
                    }
                }
                (SurfaceTarget::Palette(_), _) => {
                    self.status_message = "Cancelled piece placement.".to_string();
                }
                _ => {}
            }
            return;
        }

        match destination {
            SurfaceTarget::Palette(piece) => {
                self.selected_palette_piece = Some(piece);
                self.status_message = format!(
                    "Selected {:?} {:?} from palette.",
                    piece.color, piece.role
                );
            }
            SurfaceTarget::Board(square) if self.selected_palette_piece.is_some() => {
                if let Some(piece) = self.selected_palette_piece.take() {
                    self.place_from_palette(square, piece);
                }
            }
            SurfaceTarget::Board(square) => self.handle_board_click(square),
            SurfaceTarget::Outside => {}
        }
    }

    fn handle_board_click(&mut self, square: Square) {
        if let Some(from) = self.selected_square {
            if from == square {
                self.selected_square = None;
            } else {
                let legal = self.current_chess_position()
                    .map(|position| position.legal_moves())
                    .unwrap_or_default();
                if let Some(mv) = Self::find_legal_move(&legal, from, square) {
                    self.apply_move(mv);
                } else if let Some(piece) = self.take_piece(from) {
                    self.place_piece(square, piece);
                    self.selected_square = None;
                    self.status_message = format!("Free move from {from:?} to {square:?}");
                } else {
                    self.selected_square = None;
                }
            }
        } else if self.board.piece_at(square).is_some() {
            self.selected_square = Some(square);
        }
    }

    pub(crate) fn calculate_next_move(&mut self) {
        if self.is_calculating {
            return;
        }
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
        let (tt, stop, tx) = (
            Arc::clone(&self.tt),
            Arc::clone(&self.stop_flag),
            self.tx.clone(),
        );
        let (kind, candidates, slot) = (
            self.engine_kind,
            self.reckless_candidates.clone(),
            Arc::clone(&self.uci_slot),
        );

        match std::thread::Builder::new()
            .name("engine-search".into())
            .spawn(move || {
                let mut result =
                    run_search(kind, &candidates, &slot, tt, &chess_pos, think_time, &stop);
                result.search_id = search_id;
                let _ = tx.send(result);
            }) {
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

    pub(crate) fn stop_search(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
    }

    pub(crate) fn reckless_available(&self) -> bool {
        !self.reckless_candidates.is_empty()
    }

    pub(crate) fn process_engine_messages(&mut self) {
        while let Ok(result) = self.rx.try_recv() {
            self.handle_engine_result(result);
        }
        self.release_idle_engine();
    }

    fn apply_move(&mut self, mv: Move) {
        if let Ok(position) = self.current_chess_position()
            && let Ok(next) = position.play(mv)
        {
            let squares = match mv {
                Move::Castle { king, rook } => [king, rook],
                _ => [mv.from().unwrap_or(Square::A1), mv.to()],
            };
            for square in squares {
                self.note_square_vacated(square);
            }
            self.board_changed();
            (self.board, self.turn) = self.swap_if_mirrored(next.board().clone(), next.turn());
            self.ep_square = next.legal_ep_square();
            self.selected_square = None;
            self.status_message = format!("Move executed: {mv}");
        }
    }

    fn find_legal_move(legal_moves: &MoveList, from: Square, to: Square) -> Option<Move> {
        legal_moves
            .iter()
            .filter(|mv| mv.from() == Some(from) && mv.to() == to)
            .max_by_key(|mv| mv.promotion().map_or(0, |role| role as u8))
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

    fn format_pv(position: &Chess, pv: &[Move]) -> String {
        let mut position = position.clone();
        pv.iter()
            .take(6)
            .map(|&mv| SanPlus::from_move_and_play_unchecked(&mut position, mv).to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn handle_engine_result(&mut self, result: EngineResult) {
        if result.search_id != self.search_id {
            return;
        }
        self.is_calculating = false;
        let Some(mv) = result.result.best_move else {
            self.status_message = "Engine: No legal moves available or game ended!".to_string();
            return;
        };

        let san = SanPlus::from_move(result.position.clone(), mv);
        let stats = format!("{}, {}", result.engine_name, Self::describe_result(&result.result));
        let line = Self::format_pv(&result.position, &result.result.pv);
        let note = result.note.as_deref().map(|note| format!("\n{note}")).unwrap_or_default();
        if self.auto_move {
            self.apply_move(mv);
        }
        self.last_move = Some((mv.from().unwrap_or(Square::A1), mv.to()));
        self.status_message = if self.auto_move {
            format!("Engine calculated & played: {san} ({stats})\nLine: {line}{note}")
        } else {
            format!(
                "Engine calculated move: {san} ({stats}) (Highlighted on board)\nLine: {line}{note}"
            )
        };
    }

    fn release_idle_engine(&mut self) {
        if self.is_calculating {
            return;
        }
        let Ok(mut slot) = self.uci_slot.try_lock() else { return };
        if slot.as_ref().is_some_and(|engine| engine.idle_for() >= ENGINE_IDLE_RELEASE) {
            *slot = None;
        }
    }

    pub(crate) fn board_scale(&self) -> f32 {
        self.board_scale_pct.clamp(MIN_BOARD_SCALE_PCT, MAX_BOARD_SCALE_PCT) as f32 / 100.0
    }

    pub(crate) fn reset_board(&mut self) {
        if self.is_calculating {
            self.cancel_search();
        }
        self.state = GameState::default();
        self.status_message = "Board reset to initial position.".to_string();
    }
}

impl Drop for RustChessMoveApp {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        *self.uci_slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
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
            app.calculate_next_move();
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
        app.calculate_next_move();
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
        app.calculate_next_move();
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

        // Two searches in a row reuse the same engine process.
        for _ in 0..2 {
            app.calculate_next_move();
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
        app.calculate_next_move();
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
        app.engine_color = Color::White;
        app.calculate_next_move();
        assert!(app.is_calculating);
        let res = app.rx.recv_timeout(Duration::from_secs(10)).expect("engine result");
        app.handle_engine_result(res);
        assert!(!app.is_calculating);
        assert!(app.last_move.is_some());
    }
}
