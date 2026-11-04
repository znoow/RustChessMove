//! Minimal UCI client used to drive an external chess engine (Reckless).
//!
//! The engine runs as a child process that talks over stdin/stdout. On Windows the
//! process is created without a console window and with a lowered priority, so nothing
//! flashes on screen and the UI stays smooth even while every core is searching.

use crate::engine::{MATE, SearchResult};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{Chess, EnPassantMode, Position};
use std::fmt::Arguments;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, channel};
use std::time::{Duration, Instant};

/// Name of the environment variable that can point to any UCI engine executable.
pub const ENGINE_PATH_ENV: &str = "RUSTCHESSMOVE_RECKLESS";

/// Bounds of the transposition table given to the engine, in MiB. Reckless touches the
/// whole table as soon as it is allocated, so the size directly becomes RAM usage.
const MIN_HASH_MB: usize = 16;
const MAX_HASH_MB: usize = 512;
/// A search fills roughly this much table per thread and second of thinking.
const HASH_MB_PER_THREAD_SECOND: usize = 4;

/// How long the engine may stay silent before it is considered stuck.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(20);
/// Extra time the engine gets after its `movetime` before it is considered stuck.
const ANSWER_GRACE: Duration = Duration::from_secs(5);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;

/// Search threads for the external engine: every logical core. The UI is idle while the
/// engine thinks, and the engine process runs at a lower priority than the UI anyway.
pub fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// Transposition table size (MiB, a power of two) that suits `threads` threads thinking
/// for `think`: big enough not to lose information, small enough not to waste RAM.
pub fn hash_for(think: Duration, threads: usize) -> usize {
    let seconds = usize::try_from(think.as_secs().max(1)).unwrap_or(usize::MAX);
    let wanted = seconds.saturating_mul(threads.max(1)).saturating_mul(HASH_MB_PER_THREAD_SECOND);
    wanted.next_power_of_two().clamp(MIN_HASH_MB, MAX_HASH_MB)
}

/// Executable filenames that this CPU can run, fastest build first (`generic` always works).
#[cfg_attr(
    not(target_arch = "x86_64"),
    allow(clippy::missing_const_for_fn, reason = "uses runtime CPU feature detection on x86_64")
)]
fn candidate_names() -> &'static [&'static str] {
    #[cfg(windows)]
    const NAMES: [&str; 4] = [
        "reckless-windows-avx512.exe",
        "reckless-windows-avx2.exe",
        "reckless-windows-generic.exe",
        "reckless.exe",
    ];
    #[cfg(not(windows))]
    const NAMES: [&str; 4] = [
        "reckless-linux-avx512",
        "reckless-linux-avx2",
        "reckless-linux-generic",
        "reckless",
    ];

    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! has {
            ($($feature:tt),+) => {
                true $(&& std::arch::is_x86_feature_detected!($feature))+
            };
        }
        // x86-64-v3 (`-avx2` builds), then Ice Lake / Zen 4 or newer (`-avx512` builds).
        let avx2 = has!("avx2", "bmi1", "bmi2", "fma", "lzcnt");
        if avx2
            && has!(
                "avx512f",
                "avx512cd",
                "avx512bw",
                "avx512dq",
                "avx512vl",
                "avx512vnni",
                "avx512vbmi",
                "avx512vbmi2",
                "avx512bitalg",
                "gfni"
            )
        {
            return &NAMES;
        }
        if avx2 {
            return &NAMES[1..];
        }
    }
    &NAMES[2..]
}

/// Folder of the program (`None` if unknown).
fn program_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

/// Executables that may contain Reckless, best candidate first. Only files that exist
/// are returned. The search order is: the path in `RUSTCHESSMOVE_RECKLESS`, then the
/// folder of this program and its `engines` sub-folder, fastest CPU build first.
pub fn find_reckless_candidates() -> Vec<PathBuf> {
    let mut found = Vec::new();
    if let Some(path) = std::env::var_os(ENGINE_PATH_ENV).map(PathBuf::from)
        && path.is_file()
    {
        found.push(path);
    }

    let names = candidate_names();
    if let Some(dir) = program_dir() {
        let engines_dir = dir.join("engines");
        for folder in [&dir, &engines_dir] {
            for &name in names {
                let candidate = folder.join(name);
                if candidate.is_file() && !found.contains(&candidate) {
                    found.push(candidate);
                }
            }
        }
    }
    found
}

/// A `syzygy` folder next to the program enables endgame tablebases (perfect play with
/// few pieces left). Without the folder nothing changes.
fn syzygy_dir() -> Option<PathBuf> {
    Some(program_dir()?.join("syzygy")).filter(|dir| dir.is_dir())
}

pub struct UciEngine {
    child: Child,
    /// Buffered, so that every command (a `write_fmt` is many small writes) reaches the
    /// pipe as one single write when `send_fmt` flushes it.
    stdin: BufWriter<ChildStdin>,
    lines: Receiver<String>,
    name: String,
    threads: usize,
    hash_mb: usize,
    last_used: Instant,
}

impl UciEngine {
    /// Starts the engine, performs the UCI handshake and checks that it really searches.
    /// A build that cannot run on this CPU fails here, so the caller can try the next one.
    pub fn start(path: &Path, threads: usize) -> Result<Self, String> {
        let mut command = Command::new(path);
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            command.current_dir(dir);
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS);
        }

        let mut child =
            command.spawn().map_err(|e| format!("cannot start {}: {e}", path.display()))?;
        let stdin = child.stdin.take().ok_or("engine has no stdin")?;
        let stdout = child.stdout.take().ok_or("engine has no stdout")?;

        // A reader thread turns the blocking pipe into a channel we can poll with timeouts.
        let (tx, rx) = channel();
        std::thread::Builder::new()
            .name("uci-reader".into())
            .spawn(move || {
                for line in BufReader::new(stdout).lines() {
                    let Ok(line) = line else { break };
                    if !line.is_empty() && tx.send(line).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| format!("cannot start reader thread: {e}"))?;

        let threads = threads.max(1);
        // Size the initial hash table for the default 1s search so the first real search
        // does not have to reallocate the table and wait for another `readyok`.
        let hash_mb = hash_for(Duration::from_secs(1), threads);

        // If the handshake fails, dropping `engine` kills the child process.
        let mut engine = Self {
            child,
            stdin: BufWriter::new(stdin),
            lines: rx,
            name: String::new(),
            threads,
            hash_mb,
            last_used: Instant::now(),
        };
        engine.handshake()?;
        Ok(engine)
    }

    fn handshake(&mut self) -> Result<(), String> {
        self.send("uci")?;
        let mut name = String::new();
        self.wait_until(STARTUP_TIMEOUT, |line| {
            if let Some(n) = line.strip_prefix("id name ") {
                n.trim().clone_into(&mut name);
            }
            line.trim() == "uciok"
        })?;
        self.name = if name.is_empty() { "UCI engine".to_owned() } else { name };

        let threads = self.threads;
        let hash_mb = self.hash_mb;
        self.send_fmt(format_args!("setoption name Threads value {threads}"))?;
        self.send_fmt(format_args!("setoption name Hash value {hash_mb}"))?;
        self.send("setoption name MoveOverhead value 10")?;
        if let Some(dir) = syzygy_dir() {
            self.send_fmt(format_args!("setoption name SyzygyPath value {}", dir.display()))?;
        }
        self.ready()?;

        // A short real search proves that the build runs on this CPU (an unsupported
        // instruction would kill the process) and warms the search threads up.
        self.send("position startpos")?;
        self.send("go depth 6")?;
        self.wait_until(STARTUP_TIMEOUT, |line| line.starts_with("bestmove"))
    }

    /// Engine name reported in `id name`, for example "Reckless 0.9.0".
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Time since the engine last did something.
    pub fn idle_for(&self) -> Duration {
        self.last_used.elapsed()
    }

    fn send(&mut self, command: &str) -> Result<(), String> {
        self.send_fmt(format_args!("{command}"))
    }

    /// Writes one command line to the engine without heap-allocating a `String`.
    fn send_fmt(&mut self, args: Arguments<'_>) -> Result<(), String> {
        self.stdin
            .write_fmt(args)
            .and_then(|()| self.stdin.write_all(b"\n"))
            .and_then(|()| self.stdin.flush())
            .map_err(|e| format!("cannot talk to the engine: {e}"))
    }

    /// Waits until the engine has processed everything sent so far.
    fn ready(&mut self) -> Result<(), String> {
        self.send("isready")?;
        self.wait_until(STARTUP_TIMEOUT, |line| line.trim() == "readyok")
    }

    /// Resizes the transposition table (which also clears it) when the size changes.
    fn set_hash(&mut self, mb: usize) -> Result<(), String> {
        if mb != self.hash_mb {
            self.send_fmt(format_args!("setoption name Hash value {mb}"))?;
            self.ready()?;
            self.hash_mb = mb;
        }
        Ok(())
    }

    /// Reads lines until `done` returns true.
    fn wait_until(
        &self,
        timeout: Duration,
        mut done: impl FnMut(&str) -> bool,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) if done(&line) => return Ok(()),
                Ok(_) => {}
                Err(RecvTimeoutError::Timeout) => {
                    return Err("the engine did not answer in time".to_owned());
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("the engine closed the connection".to_owned());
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
        // Reckless aborts on positions without legal moves, so never send those. A forced
        // move needs no thinking either.
        if let Some(result) = SearchResult::trivial(pos) {
            return Ok(result);
        }

        self.set_hash(hash_for(think, self.threads))?;

        let start = Instant::now();
        while self.lines.try_recv().is_ok() {} // forget anything left over

        let fen = Fen::from_position(pos, EnPassantMode::Legal);
        self.send_fmt(format_args!("position fen {fen}"))?;
        self.send_fmt(format_args!("go movetime {}", think.as_millis().max(1)))?;

        let mut deadline = start + think + ANSWER_GRACE;
        let mut stop_sent = false;
        let mut depth = 0;
        let mut score = 0;
        let mut nodes = 0;
        // Keep the last `info` line that contained a PV and the byte offset of its PV slice
        // rather than allocating a new Vec on every intermediate depth.
        let mut last_pv_line = String::new();
        let mut last_pv_offset = 0;

        let best_line = loop {
            if !stop_sent && stop.load(Ordering::Relaxed) {
                self.send("stop")?;
                stop_sent = true;
                deadline = Instant::now() + ANSWER_GRACE;
            }
            let now = Instant::now();
            if now >= deadline {
                return Err("the engine did not answer in time".to_owned());
            }

            let wait = (deadline - now).min(Duration::from_millis(10));
            match self.lines.recv_timeout(wait) {
                Ok(line) => {
                    if line.starts_with("bestmove") {
                        break line;
                    }
                    if let Some(info) = parse_info(&line) {
                        depth = info.depth.unwrap_or(depth);
                        nodes = info.nodes.unwrap_or(nodes);
                        score = info.score.unwrap_or(score);
                        if !info.pv.is_empty() {
                            last_pv_offset = info.pv.as_ptr().addr() - line.as_ptr().addr();
                            last_pv_line = line;
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("the engine closed the connection".to_owned());
                }
            }
        };
        self.last_used = Instant::now();

        let best = best_line
            .strip_prefix("bestmove")
            .and_then(|rest| rest.split_whitespace().next())
            .unwrap_or("0000");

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

        // Follow the principal variation from the final PV line as far as it stays legal.
        let mut pv = Vec::new();
        if !last_pv_line.is_empty() {
            let mut line_pos = pos.clone();
            for text in last_pv_line[last_pv_offset..].split_whitespace() {
                let Ok(uci) = text.parse::<UciMove>() else { break };
                let Ok(m) = uci.to_move(&line_pos) else { break };
                line_pos.play_unchecked(m);
                pv.push(m);
            }
        }
        if pv.is_empty() {
            pv.extend(best_move);
        }

        Ok(SearchResult { best_move, score, depth, nodes, elapsed: start.elapsed(), pv })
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
struct InfoLine<'a> {
    depth: Option<u32>,
    /// Centipawns, or a mate score in the same encoding the built-in engine uses.
    score: Option<i32>,
    nodes: Option<u64>,
    /// Unallocated slice of the input line containing the space-separated PV moves.
    pv: &'a str,
}

/// Parses an `info ...` line. Returns `None` for free-text `info string` lines and
/// for lines about secondary variations.
fn parse_info(line: &str) -> Option<InfoLine<'_>> {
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
                    info.score = tokens.next().and_then(|v| v.parse().ok()).map(mate_to_score);
                }
                _ => {}
            },
            "lowerbound" | "upperbound" => is_bound = true,
            "pv" => {
                if let Some(first) = tokens.next() {
                    let start = first.as_ptr().addr() - line.as_ptr().addr();
                    info.pv = line[start..].trim_end();
                }
                break;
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
    use crate::engine::position;
    use std::sync::Arc;

    /// Path of a real UCI engine for the integration tests (`RUSTCHESSMOVE_RECKLESS`).
    /// The tests are skipped when it is not set.
    fn engine_path() -> Option<PathBuf> {
        std::env::var_os(ENGINE_PATH_ENV).map(PathBuf::from).filter(|p| p.is_file())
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
        assert_eq!(info.pv.split_whitespace().collect::<Vec<_>>(), ["e2e4", "c7c5", "g1f3"]);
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
    fn test_hash_size_follows_threads_and_thinking_time() {
        let secs = Duration::from_secs;
        assert_eq!(hash_for(secs(1), 1), MIN_HASH_MB);
        assert_eq!(hash_for(secs(1), 8), 32);
        assert_eq!(hash_for(secs(5), 8), 256);
        assert_eq!(hash_for(secs(10), 8), MAX_HASH_MB);
        assert_eq!(hash_for(secs(30), 64), MAX_HASH_MB);
        assert!(hash_for(Duration::ZERO, 0) >= MIN_HASH_MB);
    }

    #[test]
    fn test_missing_engine_fails_cleanly() {
        let err = UciEngine::start(Path::new("/definitely/not/here/engine"), 1).err();
        assert!(err.is_some());
    }

    #[test]
    fn test_real_engine_plays_and_finds_mate() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");
        assert!(engine.name().contains("Reckless"), "name: {}", engine.name());

        let stop = AtomicBool::new(false);
        let start = Chess::default();
        let result =
            engine.search(&start, Duration::from_millis(400), &stop).expect("search works");
        let m = result.best_move.expect("a move");
        assert!(start.legal_moves().contains(&m));
        assert!(result.depth >= 5, "depth {}", result.depth);
        assert!(result.nodes > 0);
        assert!(!result.pv.is_empty(), "the engine reported no principal variation");

        // Same engine process, second position: mate in one.
        let mate = position("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
        let result =
            engine.search(&mate, Duration::from_millis(400), &stop).expect("second search works");
        assert_eq!(UciMove::from_standard(result.best_move.unwrap()).to_string(), "a1a8");
        assert_eq!(result.mate_in(), Some(1));
    }

    #[test]
    fn test_real_engine_handles_castling_and_en_passant_positions() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");
        let stop = AtomicBool::new(false);

        for fen in [
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3",
        ] {
            let pos = position(fen);
            let result =
                engine.search(&pos, Duration::from_millis(300), &stop).expect("search works");
            assert!(pos.legal_moves().contains(&result.best_move.unwrap()), "{fen}");
        }
    }

    #[test]
    fn test_real_engine_stop_flag_ends_the_search_early_and_engine_stays_usable() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");

        let stop = Arc::new(AtomicBool::new(false));
        let setter = {
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_millis(300));
                stop.store(true, Ordering::Relaxed);
            })
        };

        let start = Instant::now();
        let result =
            engine.search(&Chess::default(), Duration::from_secs(30), &stop).expect("search works");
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
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");
        let stop = AtomicBool::new(false);

        let mated = position("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1");
        let result =
            engine.search(&mated, Duration::from_millis(200), &stop).expect("search works");
        assert!(result.best_move.is_none());

        // A forced move is returned at once, and the engine keeps working afterwards.
        let forced = position("8/4k3/8/8/8/3q4/K7/2r5 w - - 0 1");
        let started = Instant::now();
        let result = engine.search(&forced, Duration::from_secs(10), &stop).expect("forced move");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(result.best_move.is_some());

        let normal = engine
            .search(&Chess::default(), Duration::from_millis(200), &stop)
            .expect("engine is still alive");
        assert!(normal.best_move.is_some());
    }
}