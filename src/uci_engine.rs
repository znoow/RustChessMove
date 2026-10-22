//! Minimal UCI client used to drive an external chess engine (Reckless).
//!
//! The engine runs as a child process that talks over stdin/stdout. On Windows the
//! process is created without a console window, so nothing flashes on screen.

use crate::engine::{MATE, SearchResult};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{Chess, EnPassantMode, Position};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

/// Name of the environment variable that can point to any UCI engine executable.
pub const ENGINE_PATH_ENV: &str = "RUSTCHESSMOVE_RECKLESS";

/// Transposition table size given to the external engine, in MiB.
pub const HASH_MB: usize = 128;

const STARTUP_TIMEOUT: Duration = Duration::from_secs(20);
/// Extra time the engine gets after its `movetime` before it is considered stuck.
const ANSWER_GRACE: Duration = Duration::from_secs(5);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Number of search threads for the external engine (leaves one core to the UI).
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .saturating_sub(1)
        .max(1)
}

/// True when the CPU can run the x86-64-v3 (AVX2) builds of Reckless.
fn cpu_has_avx2_build_support() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("bmi1")
            && std::arch::is_x86_feature_detected!("bmi2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("lzcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Executables that may contain Reckless, best candidate first. Only files that exist
/// are returned. The search order is: the path in `RUSTCHESSMOVE_RECKLESS`, then the
/// folder of this program and its `engines` sub-folder.
pub fn find_reckless_candidates() -> Vec<PathBuf> {
    let mut found = Vec::new();

    if let Some(path) = std::env::var_os(ENGINE_PATH_ENV).map(PathBuf::from)
        && path.is_file()
    {
        found.push(path);
    }

    let (platform, ext) = if cfg!(windows) { ("windows", ".exe") } else { ("linux", "") };
    let mut names = Vec::new();
    if cpu_has_avx2_build_support() {
        names.push(format!("reckless-{platform}-avx2{ext}"));
    }
    names.push(format!("reckless-{platform}-generic{ext}"));
    names.push(format!("reckless{ext}"));

    if let Some(dir) = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
    {
        for folder in [dir.clone(), dir.join("engines")] {
            for name in &names {
                let candidate = folder.join(name);
                if candidate.is_file() && !found.contains(&candidate) {
                    found.push(candidate);
                }
            }
        }
    }

    found
}

pub struct UciEngine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
    name: String,
}

impl UciEngine {
    /// Starts the engine and performs the UCI handshake.
    pub fn start(path: &Path, threads: usize, hash_mb: usize) -> Result<Self, String> {
        let mut command = Command::new(path);
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            command.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = command
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", path.display()))?;
        let stdin = child.stdin.take().ok_or("engine has no stdin")?;
        let stdout = child.stdout.take().ok_or("engine has no stdout")?;

        // A reader thread turns the blocking pipe into a channel we can poll with timeouts.
        let (tx, rx) = channel();
        std::thread::Builder::new()
            .name("uci-reader".into())
            .spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    if tx.send(line).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("cannot start reader thread: {e}"))?;

        // If the handshake fails, dropping `engine` kills the child process.
        let mut engine = Self { child, stdin, lines: rx, name: String::new() };
        engine.handshake(threads, hash_mb)?;
        Ok(engine)
    }

    fn handshake(&mut self, threads: usize, hash_mb: usize) -> Result<(), String> {
        self.send("uci")?;
        let mut name = String::new();
        self.wait_until(STARTUP_TIMEOUT, |line| {
            if let Some(n) = line.strip_prefix("id name ") {
                name = n.trim().to_string();
            }
            line.trim() == "uciok"
        })?;
        self.name = if name.is_empty() { "UCI engine".to_string() } else { name };

        self.send(&format!("setoption name Threads value {}", threads.max(1)))?;
        self.send(&format!("setoption name Hash value {}", hash_mb.max(1)))?;
        self.send("setoption name MoveOverhead value 10")?;
        self.send("isready")?;
        self.wait_until(STARTUP_TIMEOUT, |line| line.trim() == "readyok")
    }

    /// Engine name reported in `id name`, for example "Reckless 0.9.0".
    pub fn name(&self) -> &str {
        &self.name
    }

    fn send(&mut self, command: &str) -> Result<(), String> {
        writeln!(self.stdin, "{command}")
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("cannot talk to the engine: {e}"))
    }

    /// Reads lines until `done` returns true.
    fn wait_until(
        &mut self,
        timeout: Duration,
        mut done: impl FnMut(&str) -> bool,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Err("the engine did not answer in time".to_string());
            }
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    if done(&line) {
                        return Ok(());
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Err("the engine did not answer in time".to_string());
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("the engine closed the connection".to_string());
                }
            }
        }
    }

    /// Searches `pos` for `think` (or until `stop` becomes true) and returns the result.
    /// On error the engine is in an unknown state and must be dropped.
    pub fn search(
        &mut self,
        pos: &Chess,
        think: Duration,
        stop: &AtomicBool,
    ) -> Result<SearchResult, String> {
        let start = Instant::now();

        // Reckless aborts on positions without legal moves, so never send those. A forced
        // move needs no thinking either.
        let legal = pos.legal_moves();
        if legal.len() <= 1 {
            let best_move = legal.first().copied();
            return Ok(SearchResult {
                best_move,
                score: 0,
                depth: 0,
                nodes: 0,
                elapsed: start.elapsed(),
                pv: best_move.into_iter().collect(),
            });
        }

        while self.lines.try_recv().is_ok() {} // forget anything left over

        let fen = Fen::from_position(pos, EnPassantMode::Legal);
        self.send(&format!("position fen {fen}"))?;
        self.send(&format!("go movetime {}", think.as_millis().max(1)))?;

        let mut deadline = start + think + ANSWER_GRACE;
        let mut stop_sent = false;
        let mut depth = 0;
        let mut score = 0;
        let mut nodes = 0;
        let mut pv_text: Vec<String> = Vec::new();

        let best = loop {
            if !stop_sent && stop.load(Ordering::Relaxed) {
                self.send("stop")?;
                stop_sent = true;
                deadline = Instant::now() + ANSWER_GRACE;
            }
            if Instant::now() > deadline {
                return Err("the engine did not answer in time".to_string());
            }

            match self.lines.recv_timeout(Duration::from_millis(10)) {
                Ok(line) => {
                    let mut tokens = line.split_whitespace();
                    match tokens.next() {
                        Some("bestmove") => break tokens.next().unwrap_or("0000").to_string(),
                        Some("info") => {
                            if let Some(info) = parse_info(&line) {
                                depth = info.depth.unwrap_or(depth);
                                nodes = info.nodes.unwrap_or(nodes);
                                if let Some(s) = info.score {
                                    score = s;
                                }
                                if !info.pv.is_empty() {
                                    pv_text = info.pv;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("the engine closed the connection".to_string());
                }
            }
        };

        let best_move = if best == "0000" || best == "(none)" {
            None
        } else {
            let uci: UciMove = best
                .parse()
                .map_err(|e| format!("unreadable move {best:?} from the engine: {e}"))?;
            Some(
                uci.to_move(pos)
                    .map_err(|e| format!("illegal move {best} from the engine: {e}"))?,
            )
        };

        // Follow the principal variation as far as it stays legal.
        let mut pv = Vec::new();
        let mut line_pos = pos.clone();
        for text in &pv_text {
            let Ok(uci) = text.parse::<UciMove>() else { break };
            let Ok(m) = uci.to_move(&line_pos) else { break };
            line_pos.play_unchecked(m);
            pv.push(m);
        }
        if pv.is_empty() {
            pv.extend(best_move);
        }

        Ok(SearchResult {
            best_move,
            score,
            depth,
            nodes,
            elapsed: start.elapsed(),
            pv,
        })
    }
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct InfoLine {
    depth: Option<u32>,
    /// Centipawns, or a mate score in the same encoding the built-in engine uses.
    score: Option<i32>,
    nodes: Option<u64>,
    pv: Vec<String>,
}

/// Parses an `info ...` line. Returns `None` for free-text `info string` lines and
/// for lines about secondary variations.
fn parse_info(line: &str) -> Option<InfoLine> {
    let mut tokens = line.split_whitespace().peekable();
    if tokens.next() != Some("info") || tokens.peek() == Some(&"string") {
        return None;
    }

    let mut info = InfoLine::default();
    let mut is_bound = false;
    while let Some(token) = tokens.next() {
        match token {
            "depth" => info.depth = tokens.next().and_then(|v| v.parse().ok()),
            "nodes" => info.nodes = tokens.next().and_then(|v| v.parse().ok()),
            "multipv" => {
                if tokens.next().and_then(|v| v.parse::<u32>().ok()).unwrap_or(1) > 1 {
                    return None;
                }
            }
            "score" => match tokens.next() {
                Some("cp") => info.score = tokens.next().and_then(|v| v.parse().ok()),
                Some("mate") => {
                    info.score = tokens
                        .next()
                        .and_then(|v| v.parse::<i32>().ok())
                        .map(mate_to_score);
                }
                _ => {}
            },
            "lowerbound" | "upperbound" => is_bound = true,
            "pv" => {
                info.pv = tokens.by_ref().map(str::to_string).collect();
            }
            _ => {}
        }
    }
    if is_bound {
        // A bound is not a real score; keep depth, nodes and the line only.
        info.score = None;
    }
    Some(info)
}

/// UCI `score mate N` (moves) to the score encoding of the built-in engine
/// (`MATE - plies`).
fn mate_to_score(moves: i32) -> i32 {
    let plies = 2 * moves.abs() - i32::from(moves > 0);
    if moves > 0 { MATE - plies } else { -(MATE - plies) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::CastlingMode;
    use std::sync::Arc;

    fn position(fen: &str) -> Chess {
        fen.parse::<Fen>()
            .unwrap()
            .into_position(CastlingMode::Standard)
            .unwrap()
    }

    /// Path of a real UCI engine for the integration tests (`RUSTCHESSMOVE_RECKLESS`).
    /// The tests are skipped when it is not set.
    fn engine_path() -> Option<PathBuf> {
        std::env::var_os(ENGINE_PATH_ENV)
            .map(PathBuf::from)
            .filter(|p| p.is_file())
    }

    #[test]
    fn test_parse_info_line() {
        let info = parse_info(
            "info depth 20 seldepth 31 multipv 1 score cp 37 nodes 649215 time 986 nps 657923 \
             hashfull 150 tbhits 0 pv e2e4 c7c5 g1f3",
        )
        .unwrap();
        assert_eq!(info.depth, Some(20));
        assert_eq!(info.score, Some(37));
        assert_eq!(info.nodes, Some(649_215));
        assert_eq!(info.pv, ["e2e4", "c7c5", "g1f3"]);
    }

    #[test]
    fn test_parse_info_ignores_strings_and_secondary_lines() {
        assert!(parse_info("info string set Threads to 1").is_none());
        assert!(parse_info("info depth 5 multipv 2 score cp 10 pv d2d4").is_none());
        assert!(parse_info("bestmove e2e4").is_none());
    }

    #[test]
    fn test_parse_info_bounds_do_not_change_the_score() {
        let info = parse_info("info depth 9 score cp 80 lowerbound nodes 10 pv e2e4").unwrap();
        assert_eq!(info.score, None);
        assert_eq!(info.depth, Some(9));
    }

    #[test]
    fn test_mate_scores_match_the_built_in_encoding() {
        let result = |score| SearchResult {
            best_move: None,
            score,
            depth: 1,
            nodes: 1,
            elapsed: Duration::ZERO,
            pv: Vec::new(),
        };
        for n in 1..=6 {
            assert_eq!(result(mate_to_score(n)).mate_in(), Some(n));
            assert_eq!(result(mate_to_score(-n)).mate_in(), Some(-n));
        }
        let info = parse_info("info depth 4 score mate 2 pv a1a8").unwrap();
        assert_eq!(result(info.score.unwrap()).mate_in(), Some(2));
    }

    #[test]
    fn test_missing_engine_fails_cleanly() {
        let err = UciEngine::start(Path::new("/definitely/not/here/engine"), 1, 16).err();
        assert!(err.is_some());
    }

    #[test]
    fn test_real_engine_plays_and_finds_mate() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1, 16).expect("engine starts");
        assert!(engine.name().contains("Reckless"), "name: {}", engine.name());

        let stop = AtomicBool::new(false);
        let start = Chess::default();
        let result = engine
            .search(&start, Duration::from_millis(400), &stop)
            .expect("search works");
        let m = result.best_move.expect("a move");
        assert!(start.legal_moves().contains(&m));
        assert!(result.depth >= 5, "depth {}", result.depth);
        assert!(result.nodes > 0);
        assert!(!result.pv.is_empty());

        // Same engine process, second position: mate in one.
        let mate = position("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
        let result = engine
            .search(&mate, Duration::from_millis(400), &stop)
            .expect("second search works");
        assert_eq!(UciMove::from_standard(result.best_move.unwrap()).to_string(), "a1a8");
        assert_eq!(result.mate_in(), Some(1));
    }

    #[test]
    fn test_real_engine_handles_castling_and_en_passant_positions() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1, 16).expect("engine starts");
        let stop = AtomicBool::new(false);
        for fen in [
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        ] {
            let pos = position(fen);
            let result = engine
                .search(&pos, Duration::from_millis(300), &stop)
                .expect("search works");
            assert!(pos.legal_moves().contains(&result.best_move.unwrap()), "{fen}");
        }
    }

    #[test]
    fn test_real_engine_stop_flag_ends_the_search_early_and_engine_stays_usable() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1, 16).expect("engine starts");
        let stop = Arc::new(AtomicBool::new(false));
        let setter = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                stop.store(true, Ordering::Relaxed);
            })
        };
        let start = Instant::now();
        let result = engine
            .search(&Chess::default(), Duration::from_secs(30), &stop)
            .expect("search works");
        setter.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(5), "took {:?}", start.elapsed());
        assert!(result.best_move.is_some());

        let fresh = AtomicBool::new(false);
        let again = engine
            .search(&Chess::default(), Duration::from_millis(200), &fresh)
            .expect("engine still works after a stop");
        assert!(again.best_move.is_some());
    }

    #[test]
    fn test_no_move_for_a_finished_game() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1, 16).expect("engine starts");
        let stop = AtomicBool::new(false);
        let mated = position("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1");
        let result = engine
            .search(&mated, Duration::from_millis(200), &stop)
            .expect("search works");
        assert!(result.best_move.is_none());

        // A forced move is returned at once, and the engine keeps working afterwards.
        let forced = position("8/4k3/8/8/8/3q4/K7/2r5 w - - 0 1");
        let started = Instant::now();
        let result = engine
            .search(&forced, Duration::from_secs(10), &stop)
            .expect("forced move");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(result.best_move.is_some());
        let normal = engine
            .search(&Chess::default(), Duration::from_millis(200), &stop)
            .expect("engine is still alive");
        assert!(normal.best_move.is_some());
    }
}
