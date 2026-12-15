//! The native engine: shakmaty keeps the rules and the user interface, while the search runs on
//! the engine's own copy-make board with an NNUE evaluation (see the `native` module).
//!
//! It answers the same questions as `ChessEngine` (same options, same result and progress types),
//! so the rest of the program does not know which of them did the work.

use crate::engine::{
    Line, Progress, ProgressCallback, Score, SearchResult, SearchStats, lower_thread_priority,
};
use crate::native::backend::SearchBoard;
use crate::native::board::Position as NativePosition;
use crate::native::giga::GigaPosition;
use crate::native::search::{
    Heuristics, MATE, MATE_IN_MAX, MAX_PLY, Params, ProgressInfo, SearchLimits, SharedState, think,
};
use crate::native::tt::TranspositionTable;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move, Position};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Transposition table of the native engine.
pub type NativeTt = TranspositionTable;

/// Stack size of the thread that runs the search (the recursion is up to `MAX_PLY` plies deep
/// and every ply keeps a few hundred bytes of board and move lists).
const SEARCH_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Hard limit on the threads of one search (the same guard as the other engine).
const MAX_SEARCH_THREADS: usize = 256;

/// The board the search runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum BoardKind {
    /// The engine's own copy-make board.
    #[default]
    Own,
    /// The gigachess board and move generator.
    Gigachess,
}

pub struct NativeEngine {
    board: BoardKind,
    max_think_time: Duration,
    tt: Arc<NativeTt>,
    threads: usize,
    max_depth: i32,
    max_nodes: u64,
    multi_pv: usize,
}

/// A score of the native search as the program's own `Score`.
const fn convert_score(score: i32) -> Score {
    if score >= MATE_IN_MAX {
        Score::Mate((MATE - score + 1) / 2)
    } else if score <= -MATE_IN_MAX {
        Score::Mate(-((MATE + score + 1) / 2))
    } else {
        Score::Cp(score)
    }
}

/// Follows `line` (moves of the native board, as text) on `pos` and returns the same moves as
/// shakmaty moves. It stops at the first move it cannot find, which would be a bug in one of
/// the two move generators and costs nothing worse than a shorter line.
fn to_shakmaty_line(pos: &Chess, line: &[crate::native::types::Move]) -> Vec<Move> {
    let mut current = pos.clone();
    let mut out = Vec::with_capacity(line.len());
    for native in line {
        let text = native.to_string();
        let found = current
            .legal_moves()
            .into_iter()
            .find(|m| UciMove::from_move(*m, CastlingMode::Standard).to_string() == text);
        let Some(mv) = found else { break };
        current.play_unchecked(mv);
        out.push(mv);
    }
    out
}

impl NativeEngine {
    pub fn with_options(max_think_time: Duration, tt: Arc<NativeTt>, threads: usize) -> Self {
        Self {
            board: BoardKind::Own,
            max_think_time,
            tt,
            threads: threads.clamp(1, MAX_SEARCH_THREADS),
            max_depth: i32::try_from(MAX_PLY - 1).unwrap_or(127),
            max_nodes: 0,
            multi_pv: 1,
        }
    }

    /// Limits the iterative deepening to `depth` plies (at least 1).
    #[cfg(test)]
    #[must_use]
    pub fn with_max_depth(mut self, depth: i32) -> Self {
        self.max_depth = depth.clamp(1, i32::try_from(MAX_PLY - 1).unwrap_or(127));
        self
    }

    /// Runs the search on another board (same search, same network).
    #[must_use]
    pub const fn with_board(mut self, board: BoardKind) -> Self {
        self.board = board;
        self
    }

    /// Stops the search after `nodes` nodes (all threads together).
    #[must_use]
    pub const fn with_max_nodes(mut self, nodes: u64) -> Self {
        self.max_nodes = nodes;
        self
    }

    /// Looks for the `lines` best moves instead of only the best one (at least 1).
    #[must_use]
    pub const fn with_multi_pv(mut self, lines: usize) -> Self {
        self.multi_pv = if lines < 1 { 1 } else { lines };
        self
    }

    /// Full search; `progress` hears about every completed depth.
    pub fn search_with_progress(
        &self,
        pos: &Chess,
        stop: &AtomicBool,
        progress: Option<ProgressCallback<'_>>,
    ) -> SearchResult {
        if let Some(result) = SearchResult::no_moves(pos) {
            return result;
        }
        let start = Instant::now();
        self.tt.new_search();

        let fen = Fen::from_position(pos, EnPassantMode::Legal).to_string();
        match self.board {
            BoardKind::Own => NativePosition::from_fen(&fen)
                .ok()
                .map(|root| self.run(pos, &root, start, stop, progress)),
            BoardKind::Gigachess => GigaPosition::from_fen(&fen)
                .ok()
                .map(|root| self.run(pos, &root, start, stop, progress)),
        }
        .unwrap_or_else(|| fallback_result(pos, start))
    }

    /// The search itself, on whichever board `root` is.
    fn run<P: SearchBoard>(
        &self,
        pos: &Chess,
        root: &P,
        start: Instant,
        stop: &AtomicBool,
        progress: Option<ProgressCallback<'_>>,
    ) -> SearchResult {
        let report = |info: &ProgressInfo| {
            if let Some(callback) = progress {
                // Like the first built-in engine, no extra statistics are reported.
                callback(&Progress {
                    depth: u32::try_from(info.depth.max(0)).unwrap_or(0),
                    score: convert_score(info.score),
                    pv: to_shakmaty_line(pos, &info.pv),
                    stats: SearchStats::default(),
                });
            }
        };

        let mut shared = SharedState::new();
        shared.external_stop = Some(stop);
        shared.progress = Some(&report);
        let mut limits = SearchLimits::depth_only(self.max_depth);
        limits.nodes = self.max_nodes;
        limits.soft = Some(self.max_think_time);
        limits.hard = Some(self.max_think_time);
        limits.multi_pv = self.multi_pv;
        limits.start = start;

        let mut heuristics: Vec<_> = (0..self.threads).map(|_| Heuristics::new()).collect();
        let tt = &*self.tt;
        let native = std::thread::scope(|scope| {
            let run = || {
                lower_thread_priority();
                think(
                    root,
                    &[root.hash()],
                    &limits,
                    tt,
                    &shared,
                    Params::default(),
                    &mut heuristics,
                    true,
                )
            };
            std::thread::Builder::new()
                .name("engine-native".to_owned())
                .stack_size(SEARCH_STACK_BYTES)
                .spawn_scoped(scope, run)
                .ok()
                .and_then(|handle| handle.join().ok())
        });

        let Some(native) = native else {
            return fallback_result(pos, start);
        };
        let line_of = |l: &crate::native::search::RootLine| Line {
            score: convert_score(l.score),
            pv: to_shakmaty_line(pos, &l.pv),
        };
        let mut lines = native.lines.iter().map(line_of);
        let best = lines.next();
        let alternatives: Vec<Line> = lines.collect();
        let best_move = best
            .as_ref()
            .and_then(|line| line.pv.first().copied())
            .or_else(|| pos.legal_moves().first().copied());
        SearchResult {
            best_move,
            score: best.as_ref().map_or(Score::Cp(0), |line| line.score),
            depth: u32::try_from(native.depth.max(0)).unwrap_or(0),
            nodes: native.nodes,
            elapsed: start.elapsed(),
            pv: best.map_or_default(|line| line.pv),
            alternatives,
            stats: SearchStats::default(),
        }
    }

    #[cfg(test)]
    pub fn search(&self, pos: &Chess, stop: &AtomicBool) -> SearchResult {
        self.search_with_progress(pos, stop, None)
    }
}

/// An answer for the rare case that the search could not run at all: any legal move.
fn fallback_result(pos: &Chess, start: Instant) -> SearchResult {
    SearchResult {
        best_move: pos.legal_moves().first().copied(),
        score: Score::Cp(0),
        depth: 0,
        nodes: 0,
        elapsed: start.elapsed(),
        pv: Vec::new(),
        alternatives: Vec::new(),
        stats: SearchStats::default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{TEST_FENS, position};
    use crate::native::movegen::legal_moves;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    fn engine(millis: u64) -> NativeEngine {
        NativeEngine::with_options(Duration::from_millis(millis), Arc::new(NativeTt::new(8)), 1)
    }

    fn native_perft(pos: &NativePosition, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let moves = legal_moves(pos);
        if depth == 1 {
            return moves.len() as u64;
        }
        moves.iter().map(|&m| native_perft(&pos.make_move(m), depth - 1)).sum()
    }

    fn shakmaty_perft(pos: &Chess, depth: u32) -> u64 {
        shakmaty::perft(pos, depth)
    }

    #[test]
    fn test_the_own_move_generator_agrees_with_shakmaty() {
        for fen in TEST_FENS {
            let pos = position(fen);
            let native = NativePosition::from_fen(
                &Fen::from_position(&pos, EnPassantMode::Legal).to_string(),
            )
            .expect("the native board reads the FEN");
            assert_eq!(native_perft(&native, 3), shakmaty_perft(&pos, 3), "perft 3 of {fen}");
        }
    }

    /// Plays random games and compares, at every position, the legal moves and the hash that
    /// the board keeps up to date move by move against a board read again from the FEN.
    #[test]
    fn test_random_games_keep_both_boards_and_the_hash_in_step() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..40 {
            let mut pos = Chess::default();
            let mut native = NativePosition::startpos();
            for _ in 0..120 {
                let moves = pos.legal_moves();
                if moves.is_empty() {
                    break;
                }
                let theirs = legal_moves(&native);
                assert_eq!(theirs.len(), moves.len(), "{}", native.to_fen());
                let pick = usize::try_from(next() % moves.len() as u64).unwrap_or(0);
                let Some(&mv) = moves.get(pick) else { break };
                let text = UciMove::from_move(mv, CastlingMode::Standard).to_string();
                let Some(&mine) = theirs.iter().find(|m| m.to_string() == text) else {
                    panic!("{text} is not legal on the native board: {}", native.to_fen());
                };
                pos.play_unchecked(mv);
                native = native.make_move(mine);
                let reread = NativePosition::from_fen(&native.to_fen()).expect("valid FEN");
                assert_eq!(native.hash(), reread.hash(), "hash after {text}");
            }
        }
    }

    /// `gives_check` (worked out without playing the move) must agree with playing it, for
    /// every legal move met in pseudo-random games from the test positions.
    #[test]
    fn test_gives_check_agrees_with_playing_the_move() {
        let mut seed = 0x51_7CC1_B727_220A_u64;
        let mut checked = 0u32;
        for fen in TEST_FENS {
            let start = NativePosition::from_fen(fen).expect("valid FEN");
            for _ in 0..30 {
                let mut pos = start;
                for _ in 0..80 {
                    let moves = legal_moves(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    for &mv in moves.iter() {
                        let played = pos.make_move(mv).in_check();
                        assert_eq!(pos.gives_check(mv), played, "{mv} in {}", pos.to_fen());
                        checked += u32::from(played);
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    pos = pos
                        .make_move(moves[usize::try_from(seed % moves.len() as u64).unwrap_or(0)]);
                }
            }
        }
        assert!(checked > 1000, "only {checked} checking moves were met");
    }

    #[test]
    fn test_the_gigachess_board_finds_mates_and_plays_legal_moves() {
        let mate = position("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
        let result =
            engine(500).with_board(BoardKind::Gigachess).search(&mate, &AtomicBool::new(false));
        let best = result.best_move.expect("a move");
        assert_eq!(UciMove::from_move(best, CastlingMode::Standard).to_string(), "a1a8");
        assert_eq!(result.score, Score::Mate(1));

        for fen in TEST_FENS {
            let pos = position(fen);
            let result =
                engine(60).with_board(BoardKind::Gigachess).search(&pos, &AtomicBool::new(false));
            let best = result.best_move.expect("a move");
            assert!(pos.legal_moves().contains(&best), "{fen}");
        }
    }

    #[test]
    fn test_both_boards_search_the_same_tree() {
        // Same moves, same hash-independent search: the node counts of a fixed-depth search
        // may differ only through hash collisions and move ordering ties, never by much.
        let pos = position(TEST_FENS[5]);
        let own = engine(5_000).with_max_depth(8).search(&pos, &AtomicBool::new(false));
        let giga = engine(5_000)
            .with_board(BoardKind::Gigachess)
            .with_max_depth(8)
            .search(&pos, &AtomicBool::new(false));
        assert_eq!(own.depth, giga.depth);
        assert!(own.nodes.abs_diff(giga.nodes) * 5 < own.nodes, "{} vs {}", own.nodes, giga.nodes);
    }

    #[test]
    fn test_the_native_engine_finds_a_mate_in_one() {
        let pos = position("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
        let result = engine(500).search(&pos, &AtomicBool::new(false));
        let best = result.best_move.expect("a move");
        assert_eq!(UciMove::from_move(best, CastlingMode::Standard).to_string(), "a1a8");
        assert_eq!(result.score, Score::Mate(1));
    }

    #[test]
    fn test_the_native_engine_answers_with_a_legal_move_everywhere() {
        for fen in TEST_FENS {
            let pos = position(fen);
            let result = engine(60).search(&pos, &AtomicBool::new(false));
            let best = result.best_move.expect("a move");
            assert!(pos.legal_moves().contains(&best), "{fen}");
            assert!(result.depth >= 1, "{fen}");
        }
    }

    #[test]
    fn test_the_native_engine_returns_the_requested_lines() {
        let pos = position(TEST_FENS[1]);
        let result = engine(300).with_multi_pv(3).search(&pos, &AtomicBool::new(false));
        assert_eq!(result.alternatives.len(), 2);
        let mut firsts = vec![result.best_move];
        firsts.extend(result.alternatives.iter().map(|l| l.pv.first().copied()));
        firsts.sort_by_key(|m| m.map(|m| m.to_string()));
        firsts.dedup();
        assert_eq!(firsts.len(), 3, "the lines start with different moves");
        for line in &result.alternatives {
            assert!(line.pv.first().is_some_and(|m| pos.legal_moves().contains(m)));
        }
    }

    #[test]
    fn test_the_native_engine_stops_on_request_and_on_a_node_limit() {
        let pos = position(TEST_FENS[1]);
        let stopped = AtomicBool::new(true);
        let started = Instant::now();
        let result = engine(5_000).search(&pos, &stopped);
        assert!(started.elapsed() < Duration::from_secs(2));
        assert!(result.best_move.is_some());

        let limited = engine(5_000).with_max_nodes(50_000).search(&pos, &AtomicBool::new(false));
        assert!(limited.nodes < 200_000, "{} nodes", limited.nodes);
    }

    #[test]
    fn test_the_native_engine_reports_every_completed_depth() {
        let pos = position(TEST_FENS[5]);
        let depths = Mutex::new(Vec::new());
        let callback = |p: &Progress| depths.lock().expect("lock").push(p.depth);
        engine(200).search_with_progress(&pos, &AtomicBool::new(false), Some(&callback));
        let depths = depths.into_inner().expect("lock");
        assert!(depths.len() >= 3, "{depths:?}");
        assert!(depths.windows(2).all(|w| w[0] < w[1]), "{depths:?}");
    }

    #[test]
    fn test_the_depth_limit_ends_the_search() {
        let pos = position(TEST_FENS[1]);
        let result = engine(5_000).with_max_depth(4).search(&pos, &AtomicBool::new(false));
        assert_eq!(result.depth, 4);
    }

    #[test]
    fn test_a_position_without_moves_gets_no_move() {
        let mated = position("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
        let result = engine(50).search(&mated, &AtomicBool::new(false));
        assert!(result.best_move.is_none());
    }

    // ---------------------------------------------------------------------------------------
    // Self-play match between two settings of the native engine, to measure whether a change
    // really plays better. Run it with `cargo match-native` (see `.cargo/config.toml`):
    //   MATCH_GAMES  games to play (default 200, played in pairs: each opening with both colours)
    //   MATCH_MS     thinking time per move in milliseconds (default 40)
    //   MATCH_A / MATCH_B  changes to the default `Params`, e.g. "corrhist=0,partialdepth=0"
    // ---------------------------------------------------------------------------------------

    struct Player {
        params: Params,
        tt: NativeTt,
    }

    impl Player {
        fn new(spec: &str) -> Self {
            let mut params = Params::default();
            for item in spec.split(',').filter(|i| !i.trim().is_empty()) {
                let (name, value) = item.split_once('=').expect("name=value");
                let value: i32 = value.trim().parse().expect("a number");
                assert!(params.set(name.trim(), value), "unknown parameter {name}");
            }
            Self { params, tt: NativeTt::new(16) }
        }

        fn play(
            &self,
            pos: &NativePosition,
            hist: &[u64],
            millis: u64,
        ) -> (crate::native::types::Move, i32) {
            self.tt.new_search();
            let mut limits = SearchLimits::depth_only(i32::try_from(MAX_PLY - 1).unwrap_or(127));
            limits.soft = Some(Duration::from_millis(millis));
            limits.hard = Some(Duration::from_millis(millis));
            limits.start = Instant::now();
            let shared = SharedState::new();
            let mut heur = vec![Heuristics::new()];
            let r = think(pos, hist, &limits, &self.tt, &shared, self.params, &mut heur, false);
            (r.best_move, r.score)
        }
    }

    /// Opening `n`: eight pseudo-random plies from the start, kept only if roughly balanced.
    fn opening(n: u64) -> NativePosition {
        let mut seed = 0x2545_F491_4F6C_DD1D_u64 ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        loop {
            let mut pos = NativePosition::startpos();
            let mut ok = true;
            for _ in 0..8 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let moves = legal_moves(&pos);
                if moves.is_empty() {
                    ok = false;
                    break;
                }
                let pick = usize::try_from(seed % moves.len() as u64).unwrap_or(0);
                pos = pos.make_move(moves[pick]);
            }
            if ok && crate::native::search::search_depth(&pos, 7, 4).score.abs() < 120 {
                return pos;
            }
        }
    }

    /// Plays one game; returns 1.0 / 0.5 / 0.0 for White.
    fn game(white: &Player, black: &Player, start: NativePosition, millis: u64) -> f64 {
        let mut pos = start;
        let mut hist = vec![pos.hash()];
        let mut white_scores: Vec<i32> = Vec::new();
        white.tt.clear();
        black.tt.clear();
        for ply in 0..300 {
            if legal_moves(&pos).is_empty() {
                return if pos.in_check() {
                    if pos.side_to_move() == crate::native::types::Color::White { 0.0 } else { 1.0 }
                } else {
                    0.5
                };
            }
            if pos.halfmove_clock() >= 100 || pos.insufficient_material() {
                return 0.5;
            }
            let key = pos.hash();
            if hist.iter().filter(|&&h| h == key).count() >= 3 {
                return 0.5;
            }
            let white_to_move = pos.side_to_move() == crate::native::types::Color::White;
            let mover = if white_to_move { white } else { black };
            let (mv, score) = mover.play(&pos, &hist, millis);
            white_scores.push(if white_to_move { score } else { -score });
            let last = &white_scores[white_scores.len().saturating_sub(6)..];
            // Adjudication: a clear advantage for six plies wins, a dead-level position after
            // move 30 is drawn.
            if last.len() == 6 && last.iter().all(|&s| s >= 700) {
                return 1.0;
            }
            if last.len() == 6 && last.iter().all(|&s| s <= -700) {
                return 0.0;
            }
            if ply >= 60 && last.len() == 6 && last.iter().all(|&s| s.abs() <= 15) {
                return 0.5;
            }
            pos = pos.make_move(mv);
            hist.push(pos.hash());
        }
        0.5
    }

    #[test]
    #[ignore = "self-play match: run with `cargo match-native`"]
    #[allow(clippy::cast_precision_loss, clippy::suboptimal_flops, reason = "statistics only")]
    fn match_native() {
        use std::sync::atomic::AtomicU64;
        let env = |name: &str| std::env::var(name).unwrap_or_default();
        let games: u64 = env("MATCH_GAMES").parse().unwrap_or(200);
        let millis: u64 = env("MATCH_MS").parse().unwrap_or(40);
        let (spec_a, spec_b) = (env("MATCH_A"), env("MATCH_B"));
        let next = AtomicU64::new(0);
        let results = Mutex::new((0u32, 0u32, 0u32)); // A wins, draws, A losses
        let workers = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    let (a, b) = (Player::new(&spec_a), Player::new(&spec_b));
                    loop {
                        let pair = next.fetch_add(1, Ordering::Relaxed);
                        if pair * 2 >= games {
                            break;
                        }
                        let start = opening(pair);
                        let first = game(&a, &b, start, millis);
                        let second = 1.0 - game(&b, &a, start, millis);
                        let (wins, draws, losses) = {
                            let mut r = results.lock().expect("lock");
                            for s in [first, second] {
                                if s > 0.75 {
                                    r.0 += 1;
                                } else if s < 0.25 {
                                    r.2 += 1;
                                } else {
                                    r.1 += 1;
                                }
                            }
                            *r
                        };
                        let score = (f64::from(wins) + 0.5 * f64::from(draws))
                            / f64::from(wins + draws + losses);
                        println!("A +{wins} ={draws} -{losses}  score {score:.3}");
                    }
                });
            }
        });
        let (w, d, l) = results.into_inner().expect("lock");
        let n = f64::from(w + d + l);
        let score = (f64::from(w) + 0.5 * f64::from(d)) / n;
        let var = (f64::from(w) * (1.0 - score).powi(2)
            + f64::from(d) * (0.5 - score).powi(2)
            + f64::from(l) * score.powi(2))
            / n;
        let elo = |p: f64| -400.0 * (1.0 / p.clamp(0.001, 0.999) - 1.0).log10();
        let margin = 1.96 * (var / n).sqrt();
        println!(
            "MATCH A[{spec_a}] vs B[{spec_b}] {millis} ms: +{w} ={d} -{l}  Elo {:+.0} (95%: {:+.0} .. {:+.0})",
            elo(score),
            elo(score - margin),
            elo(score + margin)
        );
    }
}
