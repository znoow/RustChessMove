//! Minimal UCI client used to drive an external chess engine (Reckless).
//!
//! The engine runs as a child process that talks over stdin/stdout. On Windows the
//! process is created without a console window and with a lowered priority, so nothing
//! flashes on screen and the UI stays smooth even while every core is searching.

use crate::engine::{
    Line, Progress, ProgressCallback, Score, SearchOptions, SearchResult, SearchStats,
};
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

/// Safety margin (ms) the engine keeps on top of its `movetime` for the pipe and the GUI.
const MOVE_OVERHEAD_MS: usize = 10;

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

/// The kind of an option an engine declares with `option name ... type ...`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OptionKind {
    Check,
    Spin,
    Combo,
    Button,
    Text,
}

/// One option as the engine declared it during the handshake.
#[derive(Debug, Clone, PartialEq, Eq)]
struct OptionDecl {
    /// The name exactly as the engine wrote it (it may contain spaces, like `Move Overhead`).
    name: String,
    kind: OptionKind,
    /// Bounds of a `spin` option (either can be missing).
    min: Option<i64>,
    max: Option<i64>,
}

fn option_kind(word: &str) -> Option<OptionKind> {
    match word {
        "check" => Some(OptionKind::Check),
        "spin" => Some(OptionKind::Spin),
        "combo" => Some(OptionKind::Combo),
        "button" => Some(OptionKind::Button),
        "string" => Some(OptionKind::Text),
        _ => None,
    }
}

/// Parses an `option name <name> type <type> [default <x>] [min <n>] [max <n>] [var <x>]...`
/// line. The name may hold several words, and even the word `type`: it ends at the first
/// `type` that is followed by a real option type. Returns `None` for any other line.
fn parse_option(line: &str) -> Option<OptionDecl> {
    let mut tokens = line.split_whitespace();
    if tokens.next()? != "option" || tokens.next()? != "name" {
        return None;
    }
    let words: Vec<&str> = tokens.collect();
    let type_at = words
        .windows(2)
        .position(|pair| matches!(pair, ["type", kind] if option_kind(kind).is_some()))?;
    let name = words.get(..type_at)?.join(" ");
    if name.is_empty() {
        return None;
    }
    let kind = option_kind(words.get(type_at + 1)?)?;

    // `min` and `max` only mean something for a spin option, whose default is a number; in a
    // string or combo option they could be part of the text.
    let (mut min, mut max) = (None, None);
    if kind == OptionKind::Spin {
        for pair in words.get(type_at + 2..)?.windows(2) {
            match pair {
                ["min", value] => min = value.parse().ok(),
                ["max", value] => max = value.parse().ok(),
                _ => {}
            }
        }
    }
    Some(OptionDecl { name, kind, min, max })
}

/// The characters of an option name that count when two names are compared: `MoveOverhead`,
/// `Move Overhead` and `move overhead` are the same option.
fn option_key(name: &str) -> impl Iterator<Item = char> + '_ {
    name.chars().filter(|c| !c.is_whitespace()).map(|c| c.to_ascii_lowercase())
}

fn same_option(a: &str, b: &str) -> bool {
    option_key(a).eq(option_key(b))
}

/// `value` brought inside the range that `decl` declares for a spin option. Anything else
/// (no such option, another type, a missing bound) leaves it unchanged.
fn clamp_to_range(decl: Option<&OptionDecl>, value: usize) -> usize {
    let Some(decl) = decl.filter(|d| d.kind == OptionKind::Spin) else {
        return value;
    };
    let min = decl.min.and_then(|m| usize::try_from(m).ok()).unwrap_or(0);
    let max = decl.max.and_then(|m| usize::try_from(m).ok()).unwrap_or(usize::MAX);
    value.clamp(min, max.max(min))
}

struct RawSearchOutput {
    best: String,
    depth: u32,
    score: Option<Score>,
    nodes: u64,
    stats: SearchStats,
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
    /// The options the engine declared in its handshake.
    options: Vec<OptionDecl>,
    /// The value `MultiPV` is set to now.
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
            options: Vec::new(),
            multi_pv: 1,
            last_used: Instant::now(),
        };
        engine.handshake()?;
        Ok(engine)
    }

    fn handshake(&mut self) -> Result<(), String> {
        self.send("uci")?;
        let mut name = String::new();
        let mut options = Vec::new();
        self.wait_until(STARTUP_TIMEOUT, |line| {
            if let Some(n) = line.strip_prefix("id name ") {
                n.trim().clone_into(&mut name);
            }
            options.extend(parse_option(line));
            line.trim() == "uciok"
        })?;
        self.name = if name.is_empty() { "UCI engine".to_owned() } else { name };
        self.options = options;

        // Only options the engine declared are set, and with values inside the ranges it
        // declared: an unknown option would be ignored (or reported) and a value out of range
        // clamped by the engine without telling us.
        self.threads = self.clamp_spin("Threads", self.threads);
        self.hash_mb = self.clamp_spin("Hash", self.hash_mb);
        let (threads, hash_mb) = (self.threads, self.hash_mb);
        self.set_option("Threads", threads)?;
        self.set_option("Hash", hash_mb)?;
        let overhead = self.clamp_spin("MoveOverhead", MOVE_OVERHEAD_MS);
        self.set_option("MoveOverhead", overhead)?;
        if let Some(dir) = syzygy_dir() {
            self.set_option("SyzygyPath", dir.display())?;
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

    /// The option the engine declared under this name (case and spaces do not matter).
    fn option(&self, wanted: &str) -> Option<&OptionDecl> {
        self.options.iter().find(|decl| same_option(&decl.name, wanted))
    }

    /// `value` limited to the range the engine declares for the spin option `wanted`.
    fn clamp_spin(&self, wanted: &str, value: usize) -> usize {
        clamp_to_range(self.option(wanted), value)
    }

    /// Sets the option `wanted`, under the name the engine declared it with. Sends nothing and
    /// returns `false` when the engine has no such option.
    fn set_option(&mut self, wanted: &str, value: impl std::fmt::Display) -> Result<bool, String> {
        let Some(name) = self.option(wanted).map(|decl| decl.name.clone()) else {
            return Ok(false);
        };
        self.send_fmt(format_args!("setoption name {name} value {value}"))?;
        Ok(true)
    }

    /// Changes the number of search threads when it differs from the current one.
    fn set_threads(&mut self, threads: usize) -> Result<(), String> {
        let threads = self.clamp_spin("Threads", threads.max(1));
        if threads != self.threads {
            if self.set_option("Threads", threads)? {
                self.ready()?;
            }
            self.threads = threads;
        }
        Ok(())
    }

    /// Asks for `lines` lines per search when the engine can do it. Returns the number of
    /// lines the engine will really give.
    fn set_lines(&mut self, lines: usize) -> Result<usize, String> {
        if self.option("MultiPV").is_none_or(|decl| decl.kind != OptionKind::Spin) {
            return Ok(1);
        }
        let lines = self.clamp_spin("MultiPV", lines);
        if lines != self.multi_pv {
            self.set_option("MultiPV", lines)?;
            self.ready()?;
            self.multi_pv = lines;
        }
        Ok(lines)
    }

    /// Resizes the transposition table (which also clears it) when the size changes.
    fn set_hash(&mut self, mb: usize) -> Result<(), String> {
        let mb = self.clamp_spin("Hash", mb);
        if mb != self.hash_mb {
            if self.set_option("Hash", mb)? {
                self.ready()?;
            }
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
        let mut stats = SearchStats::default();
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
                    if let Some(best) = parse_bestmove(&line) {
                        break best.to_owned();
                    }
                    let Some(info) = parse_info(&line) else { continue };
                    let slot = info.multipv.saturating_sub(1);
                    if slot == 0 {
                        depth = info.depth.unwrap_or(depth);
                        nodes = info.nodes.unwrap_or(nodes);
                        score = info.score.or(score);
                        stats = stats.updated_by(info.stats());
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
                            stats,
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

        Ok(RawSearchOutput { best, depth, score, nodes, stats, pv_lines })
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
        let SearchOptions { think, lines, threads, nodes } = options;
        self.set_threads(threads)?;
        self.set_hash(hash_for(think, self.threads))?;
        let lines = self.set_lines(lines.clamp(1, legal.len().min(MAX_LINES)))?;
        let think = if legal.len() == 1 { think.min(FORCED_MOVE_THINK) } else { think };

        let start = Instant::now();
        while self.lines.try_recv().is_ok() {} // forget anything left over

        let fen = Fen::from_position(pos, EnPassantMode::Legal);
        self.send_fmt(format_args!("position fen {fen}"))?;
        // A node limit is added on top of the time, which stays the upper bound. `nodes` has to
        // come first: Reckless ignores it when it follows `movetime`.
        let millis = think.as_millis().max(1);
        match nodes {
            Some(nodes) => self.send_fmt(format_args!("go nodes {nodes} movetime {millis}"))?,
            None => self.send_fmt(format_args!("go movetime {millis}"))?,
        }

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
            stats: raw.stats,
        })
    }
}

/// The move of a `bestmove <move> [ponder <move>]` line (`(none)` or `0000` when the engine
/// has no move). `None` for any other line.
fn parse_bestmove(line: &str) -> Option<&str> {
    let mut tokens = line.split_whitespace();
    (tokens.next()? == "bestmove").then(|| tokens.next().unwrap_or("0000"))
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
    seldepth: Option<u32>,
    /// `None` when the line gives a bound instead of a real score.
    score: Option<Score>,
    nodes: Option<u64>,
    nps: Option<u64>,
    hashfull: Option<u16>,
    tbhits: Option<u64>,
    /// Which line of the search this is (1: the best one).
    multipv: usize,
    is_bound: bool,
    pv: Vec<&'a str>,
}

impl InfoLine<'_> {
    /// The extra numbers of the line (what is not about the score or the line itself).
    const fn stats(&self) -> SearchStats {
        SearchStats {
            seldepth: self.seldepth,
            nps: self.nps,
            hashfull: self.hashfull,
            tbhits: self.tbhits,
        }
    }
}

/// Parses an `info ...` line. Returns `None` for free-text `info string` lines.
fn parse_info(line: &str) -> Option<InfoLine<'_>> {
    let mut tokens = line.split_whitespace().peekable();
    if tokens.next() != Some("info") || tokens.peek() == Some(&"string") {
        return None;
    }

    let mut info = InfoLine {
        depth: None,
        seldepth: None,
        score: None,
        nodes: None,
        nps: None,
        hashfull: None,
        tbhits: None,
        multipv: 1,
        is_bound: false,
        pv: Vec::new(),
    };

    while let Some(token) = tokens.next() {
        match token {
            "depth" => info.depth = tokens.next().and_then(|v| v.parse().ok()),
            "seldepth" => info.seldepth = tokens.next().and_then(|v| v.parse().ok()),
            "nodes" => info.nodes = tokens.next().and_then(|v| v.parse().ok()),
            "nps" => info.nps = tokens.next().and_then(|v| v.parse().ok()),
            "hashfull" => info.hashfull = tokens.next().and_then(|v| v.parse().ok()),
            "tbhits" => info.tbhits = tokens.next().and_then(|v| v.parse().ok()),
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
    fn test_parse_info_reads_the_numbers_besides_the_score() {
        let info = parse_info(
            "info depth 13 seldepth 17 multipv 1 score cp 62 nodes 56500 time 149 nps 379135 \
             hashfull 11 tbhits 3 pv e2e4 e7e5",
        )
        .unwrap();
        let stats = SearchStats {
            seldepth: Some(17),
            nps: Some(379_135),
            hashfull: Some(11),
            tbhits: Some(3),
        };
        assert_eq!(info.stats(), stats);

        // A line without them reports none, and a newer number replaces an older one.
        let bare = parse_info("info depth 3 score cp 1 pv e2e4").unwrap().stats();
        assert_eq!(bare, SearchStats::default());
        assert_eq!(stats.updated_by(bare), stats);
        let newer = SearchStats { nps: Some(1), ..SearchStats::default() };
        assert_eq!(stats.updated_by(newer), SearchStats { nps: Some(1), ..stats });
    }

    #[test]
    fn test_parse_info_edge_cases() {
        // Lines about the move being searched have no line to show.
        let info = parse_info("info depth 7 currmove e2e4 currmovenumber 1").unwrap();
        assert_eq!(info.pv, Vec::<&str>::new());
        assert_eq!(info.depth, Some(7));

        // The words of a free-text line are not numbers.
        assert!(parse_info("info string depth 99 nodes 1 pv e2e4").is_none());
        assert!(parse_info("").is_none());

        // An upper bound is not a score, but the rest of the line is kept.
        let info = parse_info("info depth 9 score cp -5 upperbound nodes 10 pv e2e4").unwrap();
        assert_eq!((info.score, info.nodes, info.is_bound), (None, Some(10), true));

        // `multipv 0` must not break the slot arithmetic of the search.
        let info = parse_info("info depth 2 multipv 0 score cp 1 pv e2e4").unwrap();
        assert_eq!(info.multipv.saturating_sub(1), 0);

        // Tabs, repeated spaces, a trailing CR (Windows engines) and a missing value.
        let info = parse_info("info\tdepth  6 \t score  cp 12   pv  e2e4   e7e5 \r").unwrap();
        assert_eq!((info.depth, info.score), (Some(6), Some(Score::Cp(12))));
        assert_eq!(info.pv, ["e2e4", "e7e5"]);
        assert_eq!(parse_info("info depth").unwrap().depth, None);
        assert_eq!(parse_info("info depth x score cp y").unwrap().score, None);
    }

    #[test]
    fn test_parse_bestmove() {
        assert_eq!(parse_bestmove("bestmove e2e4"), Some("e2e4"));
        assert_eq!(parse_bestmove("bestmove e2e4 ponder e7e5"), Some("e2e4"));
        assert_eq!(parse_bestmove("bestmove e7e8q"), Some("e7e8q"));
        assert_eq!(parse_bestmove("bestmove (none)"), Some("(none)"));
        assert_eq!(parse_bestmove("bestmove 0000"), Some("0000"));
        assert_eq!(parse_bestmove("bestmove"), Some("0000"));
        assert_eq!(parse_bestmove("  bestmove\te2e4\r"), Some("e2e4"));
        assert_eq!(parse_bestmove("bestmovee2e4"), None);
        assert_eq!(parse_bestmove("info depth 1 pv e2e4"), None);
        assert_eq!(parse_bestmove(""), None);
    }

    #[test]
    fn test_parse_option_reads_every_kind() {
        let hash = parse_option("option name Hash type spin default 16 min 1 max 262144").unwrap();
        let expected = OptionDecl {
            name: "Hash".to_owned(),
            kind: OptionKind::Spin,
            min: Some(1),
            max: Some(262_144),
        };
        assert_eq!(hash, expected);

        // Names with spaces, negative bounds, missing bounds.
        let overhead =
            parse_option("option name Move Overhead type spin default 10 min 0 max 5000").unwrap();
        assert_eq!(overhead.name, "Move Overhead");
        let negative =
            parse_option("option name Contempt type spin default -20 min -100 max 100").unwrap();
        assert_eq!((negative.min, negative.max), (Some(-100), Some(100)));
        let open = parse_option("option name Nodestime type spin default 0").unwrap();
        assert_eq!((open.kind, open.min, open.max), (OptionKind::Spin, None, None));

        // The other kinds, including a string without a default (as Reckless declares it).
        let syzygy = parse_option("option name SyzygyPath type string default").unwrap();
        assert_eq!((syzygy.name.as_str(), syzygy.kind), ("SyzygyPath", OptionKind::Text));
        let combo =
            parse_option("option name Style type combo default Normal var Solid var Normal")
                .unwrap();
        assert_eq!(combo.kind, OptionKind::Combo);
        let button = parse_option("option name Clear Hash type button").unwrap();
        assert_eq!((button.name.as_str(), button.kind), ("Clear Hash", OptionKind::Button));
        let check = parse_option("option name UCI_Chess960 type check default false").unwrap();
        assert_eq!(check.kind, OptionKind::Check);

        // The word `type` inside a name, and `min`/`max` inside a text, are not mistaken.
        let odd = parse_option("option name Search type Hint type check default true").unwrap();
        assert_eq!((odd.name.as_str(), odd.kind), ("Search type Hint", OptionKind::Check));
        let text = parse_option("option name Book type string default min 5 max 7").unwrap();
        assert_eq!((text.min, text.max), (None, None));

        // Lines that are not option declarations.
        for line in [
            "",
            "id name Reckless",
            "option",
            "option name Hash",
            "option name Hash type wobble",
            "option name type spin",
            "uciok",
        ] {
            assert!(parse_option(line).is_none(), "{line:?}");
        }
    }

    #[test]
    fn test_values_are_limited_to_the_declared_range() {
        let hash = parse_option("option name Hash type spin default 16 min 1 max 1024").unwrap();
        assert_eq!(clamp_to_range(Some(&hash), 0), 1);
        assert_eq!(clamp_to_range(Some(&hash), 256), 256);
        assert_eq!(clamp_to_range(Some(&hash), 4096), 1024);

        // No bounds, no such option, or not a spin option: the value stays as it is.
        let open = parse_option("option name Hash type spin default 16").unwrap();
        assert_eq!(clamp_to_range(Some(&open), 7), 7);
        assert_eq!(clamp_to_range(None, 7), 7);
        let check = parse_option("option name Ponder type check default false").unwrap();
        assert_eq!(clamp_to_range(Some(&check), 7), 7);

        // Contradicting bounds must not panic.
        let odd = OptionDecl {
            name: "Odd".to_owned(),
            kind: OptionKind::Spin,
            min: Some(10),
            max: Some(5),
        };
        assert_eq!(clamp_to_range(Some(&odd), 7), 10);
    }

    #[test]
    fn test_option_names_match_without_case_or_spaces() {
        assert!(same_option("Move Overhead", "MoveOverhead"));
        assert!(same_option("SyzygyPath", "syzygypath"));
        assert!(same_option("MultiPV", "MultiPV"));
        assert!(!same_option("Hash", "Hashes"));
        assert!(!same_option("Threads", "Thread"));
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
                // A node limit, not a time limit: on a busy machine a time limit can end the
                // search in the middle of an iteration, with the lines at different depths.
                SearchOptions::new(Duration::from_secs(30)).with_lines(3).with_nodes(300_000),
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

    #[test]
    fn test_real_engine_options_are_read_and_matched_loosely() {
        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");

        for name in ["Hash", "Threads", "MultiPV"] {
            let declared = engine.option(name).map(|decl| decl.kind);
            assert_eq!(declared, Some(OptionKind::Spin), "{name}");
        }
        assert!(engine.option("move overhead").is_some(), "{:?}", engine.options);

        // Values are limited to what the engine accepts; an option it does not have is never sent.
        assert!(engine.clamp_spin("Threads", usize::MAX) < usize::MAX);
        assert!(engine.clamp_spin("Hash", 0) >= 1);
        assert_eq!(engine.set_option("NoSuchOption", 1), Ok(false));
        assert_eq!(engine.set_option("Move Overhead", 10), Ok(true));

        let stop = AtomicBool::new(false);
        let result = engine
            .search(&Chess::default(), SearchOptions::new(Duration::from_millis(200)), &stop, None)
            .expect("the engine still works");
        assert!(result.best_move.is_some());
    }

    #[test]
    fn test_real_engine_reports_speed_and_table_use() {
        use std::sync::Mutex;

        let Some(path) = engine_path() else { return };
        let mut engine = UciEngine::start(&path, 1).expect("engine starts");
        let stop = AtomicBool::new(false);

        let seen = Mutex::new(Vec::new());
        let on_progress = |progress: &Progress| {
            if let Ok(mut seen) = seen.lock() {
                seen.push(progress.stats);
            }
        };
        let result = engine
            .search(
                &Chess::default(),
                SearchOptions::new(Duration::from_millis(400)),
                &stop,
                Some(&on_progress),
            )
            .expect("search works");

        let stats = result.stats;
        assert!(stats.nps.is_some_and(|nps| nps > 0), "{stats:?}");
        assert!(stats.seldepth.is_some_and(|seldepth| seldepth >= result.depth), "{stats:?}");
        assert!(stats.hashfull.is_some_and(|permille| permille <= 1000), "{stats:?}");
        assert!(stats.tbhits.is_some(), "{stats:?}");

        let seen = seen.into_inner().unwrap();
        assert!(seen.iter().any(|stats| stats.nps.is_some()), "progress carries no speed");
    }

    #[test]
    fn test_real_engine_node_limit_ends_the_search_and_makes_it_reproducible() {
        let Some(path) = engine_path() else { return };
        let stop = AtomicBool::new(false);
        let options = SearchOptions::new(Duration::from_secs(30)).with_nodes(40_000);

        let run = || {
            let mut engine = UciEngine::start(&path, 1).expect("engine starts");
            let began = Instant::now();
            let result =
                engine.search(&Chess::default(), options, &stop, None).expect("search works");
            assert!(began.elapsed() < Duration::from_secs(10), "took {:?}", began.elapsed());
            assert!((40_000..80_000).contains(&result.nodes), "nodes {}", result.nodes);
            (result.best_move, result.depth, result.nodes, result.score)
        };
        assert_eq!(run(), run(), "the same node limit must give the same search");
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

    /// Longest a labelling search may take; its node limit normally ends it long before.
    const ORACLE_TIME_CAP: Duration = Duration::from_secs(10);

    /// A number of nodes from the environment. A node limit (unlike a time limit) gives the same
    /// labels on every run and every machine, so two versions of the built-in engine are
    /// always measured against the same oracle.
    fn oracle_nodes(variable: &str, default: u64) -> u64 {
        std::env::var(variable).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    }

    /// Labels `pos` with what Reckless thinks of every legal move, after `nodes` nodes.
    fn label_position(engine: &mut UciEngine, pos: &Chess, nodes: u64) -> Vec<(Move, i32)> {
        let stop = AtomicBool::new(false);
        let lines = pos.legal_moves().len().min(MAX_LINES);
        let result = engine
            .search(
                pos,
                SearchOptions::new(ORACLE_TIME_CAP).with_lines(lines).with_nodes(nodes),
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
        // `ORACLE_LABEL_NODES` labels every move of a position; `ORACLE_PLAY_NODES` picks the moves
        // of the games Reckless plays against itself to reach the positions.
        let label_nodes = oracle_nodes("ORACLE_LABEL_NODES", 100_000);
        let play_nodes = oracle_nodes("ORACLE_PLAY_NODES", 30_000);
        let cache = std::env::temp_dir()
            .join(format!("rustchessmove-oracle-labels-{label_nodes}-{play_nodes}.txt"));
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
                        SearchOptions::new(ORACLE_TIME_CAP).with_lines(4).with_nodes(play_nodes),
                        &stop,
                        None,
                    )
                    .expect("search works");
                if ply >= 6 {
                    let labels = label_position(&mut engine, &pos, label_nodes);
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
