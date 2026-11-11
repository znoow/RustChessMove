//! Minimal UCI client used to drive an external chess engine (Reckless).
//!
//! The engine runs as a child process that talks over stdin/stdout. On Windows the
//! process is created without a console window and with a lowered priority, so nothing
//! flashes on screen and the UI stays smooth even while every core is searching.

use crate::engine::{Line, Progress, ProgressCallback, Score, SearchOptions, SearchResult};
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{Chess, EnPassantMode, Move, Position};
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
const HASH_MB_PER_THREAD_SECOND: usize = 2;

/// How long the engine may stay silent before it is considered stuck.
const STARTUP_TIMEOUT: Duration = Duration::from_secs(20);

/// Extra time the engine gets after its `movetime` before it is considered stuck.
const ANSWER_GRACE: Duration = Duration::from_secs(5);

/// A position with a single legal move does not need the full thinking time, only enough to
/// get a real evaluation of it.
const FORCED_MOVE_THINK: Duration = Duration::from_millis(150);

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(windows)]
const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;

/// Transposition table size (MiB, a power of two) that suits `threads` threads thinking
/// for `think`: big enough not to lose information, small enough not to waste RAM.
///
/// Measured with Reckless on one thread for 16 s (11 million nodes), which is what 16 threads
/// do in a second: with 16 MiB the table ended 85% full, with 64 MiB 57% and with 256 MiB 19%,
/// and the depth reached was the same (28 to 29 plies) every time. So two MiB per thread-second
/// leaves a comfortable margin; four were more than the search could use.
pub fn hash_for(think: Duration, threads: usize) -> usize {
    let seconds = usize::try_from(think.as_secs().max(1)).unwrap_or(usize::MAX);
    let wanted = seconds.saturating_mul(threads.max(1)).saturating_mul(HASH_MB_PER_THREAD_SECOND);
    wanted.next_power_of_two().clamp(MIN_HASH_MB, MAX_HASH_MB)
}

/// Build flavours of Reckless that this CPU can run, fastest first (`generic` always works).
fn cpu_tiers() -> Vec<&'static str> {
    let mut tiers = Vec::with_capacity(3);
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
            tiers.push("avx512");
        }
        if avx2 {
            tiers.push("avx2");
        }
    }
    tiers.push("generic");
    tiers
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

    let (platform, ext) = if cfg!(windows) { ("windows", ".exe") } else { ("linux", "") };

    let tiers = cpu_tiers();
    let mut names = Vec::with_capacity(tiers.len() + 1);
    for tier in tiers {
        names.push(format!("reckless-{platform}-{tier}{ext}"));
    }
    names.push(format!("reckless{ext}"));

    if let Some(dir) = program_dir() {
        let engines_dir = dir.join("engines");
        for folder in [&dir, &engines_dir] {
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

/// A `syzygy` folder next to the program enables endgame tablebases (perfect play with
/// few pieces left). Without the folder nothing changes.
fn syzygy_dir() -> Option<PathBuf> {
    Some(program_dir()?.join("syzygy")).filter(|dir| dir.is_dir())
}

/// Most lines (best moves) that are kept from one search.
pub const MAX_LINES: usize = 64;

struct RawSearchOutput {
    best: String,
    depth: u32,
    score: Option<Score>,
    nodes: u64,
    /// The last `info` line with a PV for each line of the search (index 0: the best line).
    pv_lines: Vec<String>,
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
    /// Whether the engine offers the `MultiPV` option, and the value it is set to now.
    multi_pv_supported: bool,
    multi_pv: usize,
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
            multi_pv_supported: false,
            multi_pv: 1,
            last_used: Instant::now(),
        };
        engine.handshake()?;
        Ok(engine)
    }

    fn handshake(&mut self) -> Result<(), String> {
        self.send("uci")?;
        let mut name = String::new();
        let mut multi_pv_supported = false;
        self.wait_until(STARTUP_TIMEOUT, |line| {
            if let Some(n) = line.strip_prefix("id name ") {
                n.trim().clone_into(&mut name);
            }
            multi_pv_supported |= line.starts_with("option name MultiPV ");
            line.trim() == "uciok"
        })?;
        self.name = if name.is_empty() { "UCI engine".to_owned() } else { name };
        self.multi_pv_supported = multi_pv_supported;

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

    /// Tells the engine that a new game starts, so it forgets what it learned in the old one.
    pub fn new_game(&mut self) -> Result<(), String> {
        self.send("ucinewgame")?;
        self.ready()?;
        self.last_used = Instant::now();
        Ok(())
    }

    /// Changes the number of search threads when it differs from the current one.
    fn set_threads(&mut self, threads: usize) -> Result<(), String> {
        let threads = threads.max(1);
        if threads != self.threads {
            self.send_fmt(format_args!("setoption name Threads value {threads}"))?;
            self.ready()?;
            self.threads = threads;
        }
        Ok(())
    }

    /// Asks for `lines` lines per search when the engine can do it. Returns the number of
    /// lines the engine will really give.
    fn set_lines(&mut self, lines: usize) -> Result<usize, String> {
        if !self.multi_pv_supported {
            return Ok(1);
        }
        if lines != self.multi_pv {
            self.send_fmt(format_args!("setoption name MultiPV value {lines}"))?;
            self.ready()?;
            self.multi_pv = lines;
        }
        Ok(lines)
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

    fn collect_search_output(
        &mut self,
        pos: &Chess,
        mut deadline: Instant,
        stop: &AtomicBool,
        progress: Option<ProgressCallback<'_>>,
    ) -> Result<RawSearchOutput, String> {
        let mut stop_sent = false;
        let mut depth = 0;
        let mut score = None;
        let mut nodes = 0;
        // The last `info` line with a PV of every line of the search. The owned `String` is
        // moved in, so no new allocation is made for every intermediate depth.
        let mut pv_lines: Vec<String> = Vec::new();

        let best = loop {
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
                    if let Some(rest) = line.strip_prefix("bestmove") {
                        break rest.split_whitespace().next().unwrap_or("0000").to_owned();
                    }
                    let Some(info) = parse_info(&line) else { continue };
                    let slot = info.multipv.saturating_sub(1);
                    if slot == 0 {
                        depth = info.depth.unwrap_or(depth);
                        nodes = info.nodes.unwrap_or(nodes);
                        score = info.score.or(score);
                    }
                    if info.pv.is_empty() || info.is_bound || slot >= MAX_LINES {
                        continue;
                    }
                    if slot == 0
                        && let (Some(report), Some(line_score)) = (progress, info.score)
                    {
                        report(&Progress {
                            depth: info.depth.unwrap_or(depth),
                            score: line_score,
                            pv: moves_from(pos, &info.pv),
                        });
                    }
                    if pv_lines.len() <= slot {
                        pv_lines.resize(slot + 1, String::new());
                    }
                    if let Some(kept) = pv_lines.get_mut(slot) {
                        drop(info);
                        *kept = line;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => {
                    return Err("the engine closed the connection".to_owned());
                }
            }
        };

        Ok(RawSearchOutput { best, depth, score, nodes, pv_lines })
    }

    /// Searches `pos` as `options` say (or until `stop` becomes true) and returns the result with
    /// up to `options.lines` lines, telling `progress` about every new depth. On error the engine is in
    /// an unknown state and must be dropped.
    pub fn search(
        &mut self,
        pos: &Chess,
        options: SearchOptions,
        stop: &AtomicBool,
        progress: Option<ProgressCallback<'_>>,
    ) -> Result<SearchResult, String> {
        // Reckless aborts on positions without legal moves, so never send those.
        if let Some(result) = SearchResult::no_moves(pos) {
            return Ok(result);
        }
        let legal = pos.legal_moves();

        // The table is sized for the thinking time the user chose, even when a forced move is
        // searched for less: resizing the table would clear it.
        let SearchOptions { think, lines, threads } = options;
        self.set_threads(threads)?;
        self.set_hash(hash_for(think, self.threads))?;
        let lines = self.set_lines(lines.clamp(1, legal.len().min(MAX_LINES)))?;
        let think = if legal.len() == 1 { think.min(FORCED_MOVE_THINK) } else { think };

        let start = Instant::now();
        while self.lines.try_recv().is_ok() {} // forget anything left over

        let fen = Fen::from_position(pos, EnPassantMode::Legal);
        self.send_fmt(format_args!("position fen {fen}"))?;
        self.send_fmt(format_args!("go movetime {}", think.as_millis().max(1)))?;

        let raw = self.collect_search_output(pos, start + think + ANSWER_GRACE, stop, progress)?;
        self.last_used = Instant::now();

        let best = raw.best;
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

        // Every line follows its principal variation as far as it stays legal.
        let mut all_lines = raw.pv_lines.iter().filter_map(|text| {
            let info = parse_info(text)?;
            let pv = moves_from(pos, &info.pv);
            (!pv.is_empty()).then(|| Line { score: info.score.unwrap_or(Score::Cp(0)), pv })
        });
        let (mut pv, mut line_score) = (Vec::new(), raw.score);
        let mut alternatives = Vec::new();
        for line in all_lines.by_ref() {
            if best_move.is_some_and(|m| line.pv.first() == Some(&m)) {
                pv = line.pv;
                line_score = Some(line.score).or(line_score);
            } else {
                alternatives.push(line);
            }
        }
        if pv.is_empty() {
            pv.extend(best_move);
        }
        alternatives.truncate(lines.saturating_sub(1));

        Ok(SearchResult {
            best_move,
            score: raw.score.or(line_score).unwrap_or(Score::Cp(0)),
            depth: raw.depth,
            nodes: raw.nodes,
            elapsed: start.elapsed(),
            pv,
            alternatives,
        })
    }
}

/// The moves of a principal variation, as far as they stay legal from `pos`.
fn moves_from(pos: &Chess, texts: &[&str]) -> Vec<Move> {
    let mut line_pos = pos.clone();
    let mut moves = Vec::with_capacity(texts.len());
    for text in texts {
        let Ok(uci) = text.parse::<UciMove>() else { break };
        let Ok(m) = uci.to_move(&line_pos) else { break };
        line_pos.play_unchecked(m);
        moves.push(m);
    }
    moves
}

impl Drop for UciEngine {
    fn drop(&mut self) {
        let _ = self.send("quit");
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[derive(Debug, PartialEq, Eq)]
struct InfoLine<'a> {
    depth: Option<u32>,
    /// `None` when the line gives a bound instead of a real score.
    score: Option<Score>,
    nodes: Option<u64>,
    /// Which line of the search this is (1: the best one).
    multipv: usize,
    is_bound: bool,
    pv: Vec<&'a str>,
}

/// Parses an `info ...` line. Returns `None` for free-text `info string` lines.
fn parse_info(line: &str) -> Option<InfoLine<'_>> {
    let mut tokens = line.split_whitespace().peekable();
    if tokens.next() != Some("info") || tokens.peek() == Some(&"string") {
        return None;
    }

    let mut info = InfoLine {
        depth: None,
        score: None,
        nodes: None,
        multipv: 1,
        is_bound: false,
        pv: Vec::new(),
    };

    while let Some(token) = tokens.next() {
        match token {
            "depth" => info.depth = tokens.next().and_then(|v| v.parse().ok()),
            "nodes" => info.nodes = tokens.next().and_then(|v| v.parse().ok()),
            "multipv" => info.multipv = tokens.next().and_then(|v| v.parse().ok()).unwrap_or(1),
            "score" => match tokens.next() {
                Some("cp") => {
                    info.score = tokens.next().and_then(|v| v.parse().ok()).map(Score::Cp);
                }
                Some("mate") => {
                    info.score = tokens.next().and_then(|v| v.parse().ok()).map(Score::Mate);
                }
                _ => {}
            },
            "lowerbound" | "upperbound" => info.is_bound = true,
            "pv" => info.pv = tokens.by_ref().collect(),
            _ => {}
        }
    }

    if info.is_bound {
        // A bound is not a real score; keep depth, nodes and the line only.
        info.score = None;
    }
    Some(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::position;
    use std::fmt::Write as _;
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
        assert_eq!(info.score, Some(Score::Cp(37)));
        assert_eq!(info.multipv, 1);
        assert_eq!(info.nodes, Some(649_215));
        assert_eq!(info.pv, ["e2e4", "c7c5", "g1f3"]);
    }

    #[test]
    fn test_parse_info_ignores_free_text_and_other_commands() {
        assert!(parse_info("info string set Threads to 1").is_none());
        assert!(parse_info("bestmove e2e4").is_none());
    }

    #[test]
    fn test_parse_info_tells_the_lines_of_a_multi_line_search_apart() {
        let info = parse_info("info depth 5 multipv 2 score cp -10 pv d2d4 d7d5").unwrap();
        assert_eq!(info.multipv, 2);
        assert_eq!(info.score, Some(Score::Cp(-10)));
        assert_eq!(info.pv, ["d2d4", "d7d5"]);
    }

    #[test]
    fn test_parse_info_bounds_do_not_change_the_score() {
        let info = parse_info("info depth 9 score cp 80 lowerbound nodes 10 pv e2e4").unwrap();
        assert_eq!(info.score, None);
        assert_eq!(info.depth, Some(9));
    }

    #[test]
    fn test_parse_info_reads_mate_scores_in_moves() {
        let info = parse_info("info depth 4 score mate 2 pv a1a8").unwrap();
        assert_eq!(info.score, Some(Score::Mate(2)));
        let info = parse_info("info depth 4 score mate -3 pv a1a8").unwrap();
        assert_eq!(info.score.and_then(Score::mate_in), Some(-3));
    }

    #[test]
    fn test_hash_size_follows_threads_and_thinking_time() {
        let secs = Duration::from_secs;
        assert_eq!(hash_for(secs(1), 1), MIN_HASH_MB);
        assert_eq!(hash_for(secs(1), 8), MIN_HASH_MB);
        assert_eq!(hash_for(secs(1), 16), 32);
        assert_eq!(hash_for(secs(5), 8), 128);
        assert_eq!(hash_for(secs(10), 8), 256);
        assert_eq!(hash_for(secs(30), 16), MAX_HASH_MB);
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
        let result = engine
            .search(&start, SearchOptions::new(Duration::from_millis(400)), &stop, None)
            .expect("search works");
        let m = result.best_move.expect("a move");
        assert!(start.legal_moves().contains(&m));
        assert!(result.depth >= 5, "depth {}", result.depth);
        assert!(result.nodes > 0);
        assert!(!result.pv.is_empty(), "the engine reported no principal variation");

        // Same engine process, second position: mate in one.
        let mate = position("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
        let result = engine
            .search(&mate, SearchOptions::new(Duration::from_millis(400)), &stop, None)
            .expect("second search works");
        assert_eq!(UciMove::from_standard(result.best_move.unwrap()).to_string(), "a1a8");
        assert_eq!(result.score.mate_in(), Some(1));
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
            let result = engine
                .search(&pos, SearchOptions::new(Duration::from_millis(300)), &stop, None)
                .expect("search works");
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
        let result = engine
            .search(&Chess::default(), SearchOptions::new(Duration::from_secs(30)), &stop, None)
            .expect("search works");
        setter.join().unwrap();
        assert!(start.elapsed() < Duration::from_secs(5), "took {:?}", start.elapsed());
        assert!(result.best_move.is_some());

        let fresh = AtomicBool::new(false);
        let again = engine
            .search(&Chess::default(), SearchOptions::new(Duration::from_millis(200)), &fresh, None)
            .expect("engine still works after a stop");
        assert!(again.best_move.is_some());
    }

    #[test]
    fn test_no_move_for_a_finished_game() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");
        let stop = AtomicBool::new(false);

        let mated = position("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1");
        let result = engine
            .search(&mated, SearchOptions::new(Duration::from_millis(200)), &stop, None)
            .expect("search works");
        assert!(result.best_move.is_none());

        // A forced move is returned at once, and the engine keeps working afterwards.
        let forced = position("8/4k3/8/8/8/3q4/K7/2r5 w - - 0 1");
        let started = Instant::now();
        let result = engine
            .search(&forced, SearchOptions::new(Duration::from_secs(10)), &stop, None)
            .expect("forced move");
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(result.best_move.is_some());
        // The forced move still comes with a real evaluation, not a placeholder.
        assert!(result.depth > 0, "depth {}", result.depth);

        let normal = engine
            .search(&Chess::default(), SearchOptions::new(Duration::from_millis(200)), &stop, None)
            .expect("engine is still alive");
        assert!(normal.best_move.is_some());
    }

    #[test]
    fn test_real_engine_gives_several_lines_and_reports_progress() {
        use std::sync::Mutex;

        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");
        let stop = AtomicBool::new(false);
        let pos = Chess::default();

        let depths = Mutex::new(Vec::new());
        let on_progress = |progress: &Progress| {
            if let Ok(mut depths) = depths.lock() {
                depths.push(progress.depth);
            }
        };
        let result = engine
            .search(
                &pos,
                SearchOptions::new(Duration::from_millis(500)).with_lines(3),
                &stop,
                Some(&on_progress),
            )
            .expect("search works");

        assert_eq!(result.alternatives.len(), 2, "{result:?}");
        let mut firsts = vec![result.best_move.unwrap()];
        for line in &result.alternatives {
            assert!(matches!(line.pv.as_slice(), [_, ..]));
            firsts.push(line.pv[0]);
        }
        firsts.sort_by_key(|m| UciMove::from_standard(*m).to_string());
        firsts.dedup();
        assert_eq!(firsts.len(), 3, "the lines must start with different moves");
        assert!(result.alternatives.iter().all(|l| l.score.rank() <= result.score.rank() + 60));

        let depths = depths.into_inner().unwrap();
        assert!(depths.len() >= 3, "progress was reported {} times", depths.len());
        assert!(depths.windows(2).all(|w| w[0] <= w[1]), "depths went backwards: {depths:?}");

        // Back to a single line, and `new_game` leaves the engine usable.
        engine.new_game().expect("ucinewgame works");
        let single = engine
            .search(&pos, SearchOptions::new(Duration::from_millis(200)), &stop, None)
            .expect("search works");
        assert!(single.alternatives.is_empty());
    }

    // -- Strength of the built-in engine measured against Reckless ---------------------------

    /// Parses `fen|move:score;move:score;...` (the labels of one position).
    fn parse_label(line: &str) -> Option<(Chess, Vec<(Move, i32)>)> {
        let (fen, moves) = line.split_once('|')?;
        let pos = position(fen);
        let labels = moves
            .split(';')
            .filter_map(|item| {
                let (m, score) = item.split_once(':')?;
                let m = m.parse::<UciMove>().ok()?.to_move(&pos).ok()?;
                Some((m, score.parse().ok()?))
            })
            .collect();
        Some((pos, labels))
    }

    /// Labels `pos` with what Reckless thinks of every legal move.
    fn label_position(engine: &mut UciEngine, pos: &Chess) -> Vec<(Move, i32)> {
        let stop = AtomicBool::new(false);
        let lines = pos.legal_moves().len().min(MAX_LINES);
        let result = engine
            .search(
                pos,
                SearchOptions::new(Duration::from_millis(250)).with_lines(lines),
                &stop,
                None,
            )
            .expect("labelling search works");
        let mut labels: Vec<(Move, i32)> =
            result.best_move.into_iter().map(|m| (m, result.score.rank())).collect();
        labels.extend(result.alternatives.iter().map(|line| (line.pv[0], line.score.rank())));
        labels
    }

    /// Positions of games that Reckless plays against itself with some variety.
    fn oracle_labelled_positions(path: &Path) -> Vec<(Chess, Vec<(Move, i32)>)> {
        let cache = std::env::temp_dir().join("rustchessmove-oracle-labels.txt");
        if let Ok(text) = std::fs::read_to_string(&cache) {
            let labelled: Vec<_> = text.lines().filter_map(parse_label).collect();
            if labelled.len() > 100 {
                return labelled;
            }
        }

        let mut engine = UciEngine::start(path, 1).expect("engine starts");
        let stop = AtomicBool::new(false);
        let mut out = String::new();
        let mut labelled = Vec::new();
        for (n, fen) in crate::engine::TEST_FENS.iter().enumerate() {
            let mut pos = position(fen);
            let mut seed = 0xD1B5_4A32_D192_ED03_u64 ^ (n as u64);
            for ply in 0..34 {
                if pos.legal_moves().len() < 2 {
                    break;
                }
                let result = engine
                    .search(
                        &pos,
                        SearchOptions::new(Duration::from_millis(80)).with_lines(4),
                        &stop,
                        None,
                    )
                    .expect("search works");
                if ply >= 6 {
                    let labels = label_position(&mut engine, &pos);
                    let fen = Fen::from_position(&pos, EnPassantMode::Legal);
                    let items: Vec<String> = labels
                        .iter()
                        .map(|(m, score)| format!("{}:{score}", UciMove::from_standard(*m)))
                        .collect();
                    let _ = writeln!(out, "{fen}|{}", items.join(";"));
                    labelled.push((pos.clone(), labels));
                }
                // Play one of the moves that are within a quarter of a pawn of the best.
                let best_rank = result.score.rank();
                let mut candidates: Vec<Move> = result.best_move.into_iter().collect();
                candidates.extend(
                    result
                        .alternatives
                        .iter()
                        .filter(|line| line.score.rank() >= best_rank - 25)
                        .map(|line| line.pv[0]),
                );
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let pick = usize::try_from(seed >> 40).unwrap_or(0) % candidates.len().max(1);
                let Some(&m) = candidates.get(pick) else { break };
                pos.play_unchecked(m);
            }
        }
        let _ = std::fs::write(&cache, out);
        labelled
    }

    /// Average loss, in centipawns, of the moves the built-in engine picks, measured with the
    /// scores Reckless gives to every move. Run with `cargo test-oracle`; `ORACLE_NODES` sets
    /// the nodes the built-in engine may use for each position.
    #[test]
    #[ignore = "strength measurement: run with `cargo test-oracle`"]
    #[allow(clippy::cast_precision_loss, reason = "the numbers are only printed")]
    fn oracle_strength() {
        use crate::engine::{ChessEngine, Tt};

        let path = engine_path().expect("set RUSTCHESSMOVE_RECKLESS to a Reckless executable");
        let nodes: u64 =
            std::env::var("ORACLE_NODES").ok().and_then(|v| v.parse().ok()).unwrap_or(200_000);
        let labelled = oracle_labelled_positions(&path);

        let (mut loss, mut agree, mut total_nodes, mut started) = (0i64, 0usize, 0u64, 0f64);
        let mut per_position = String::new();
        for (pos, labels) in &labelled {
            let engine =
                ChessEngine::with_options(Duration::from_secs(120), Arc::new(Tt::new(16)), 1)
                    .with_max_nodes(nodes);
            let begin = Instant::now();
            let result = engine.search(pos, &AtomicBool::new(false));
            started += begin.elapsed().as_secs_f64();
            total_nodes += result.nodes;
            let best_rank = labels.iter().map(|&(_, r)| r).max().unwrap_or(0);
            let chosen = labels.iter().find(|(m, _)| Some(*m) == result.best_move).map(|&(_, r)| r);
            let position_loss = chosen.map_or(500, |r| (best_rank - r).clamp(0, 500));
            let _ = writeln!(per_position, "{position_loss}");
            loss += i64::from(position_loss);
            agree += usize::from(chosen == Some(best_rank));
        }
        // `ORACLE_OUT=file` keeps the loss of every position, to compare two versions position
        // by position.
        if let Ok(out) = std::env::var("ORACLE_OUT") {
            let _ = std::fs::write(out, per_position);
        }
        let count = labelled.len();
        println!(
            "ORACLE nodes_limit={nodes} positions={count} avg_loss={:.2}cp agree={:.1}% nodes/pos={} secs/pos={:.3}",
            loss as f64 / count as f64,
            100.0 * agree as f64 / count as f64,
            total_nodes / count as u64,
            started / count as f64,
        );
    }

    #[test]
    fn test_real_engine_follows_the_thread_count_of_each_search() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");
        let stop = AtomicBool::new(false);
        let options = SearchOptions::new(Duration::from_millis(300));

        for threads in [3, 1, 2] {
            let result = engine
                .search(&Chess::default(), options.with_threads(threads), &stop, None)
                .expect("search works");
            assert!(result.best_move.is_some() && result.depth > 0, "{threads}: {result:?}");
            assert_eq!(engine.threads, threads);
        }
    }
}
