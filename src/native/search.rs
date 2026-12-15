use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::native::backend::SearchBoard;
use crate::native::movegen::{GEN_ALL, GEN_TACTICAL, MAX_MOVES, MoveList};
use crate::native::nnue::{self, Accumulator, Network};
use crate::native::see::SEE_VALUE;
use crate::native::tt::{Bound, TranspositionTable};
use crate::native::types::{Color, Move, PieceType};

pub const MAX_PLY: usize = 128;
pub const INFINITY: i32 = 32_000;
pub const MATE: i32 = 31_000;
pub const MATE_IN_MAX: i32 = MATE - MAX_PLY as i32;

const NO_EVAL: i32 = 32_001;
const HIST_CAP: usize = 512;
const HISTORY_MAX: i32 = 16_384;
const THREAD_STACK_BYTES: usize = 64 * 1024 * 1024;

const TT_MOVE_SCORE: i32 = 1 << 30;
const GOOD_CAPTURE: i32 = 1 << 28;
const KILLER_SCORE: i32 = 1 << 26;
const COUNTER_SCORE: i32 = 1 << 25;
const BAD_CAPTURE: i32 = -(1 << 24);

const SKIP_SIZE: [i32; 20] = [1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4];
const SKIP_PHASE: [i32; 20] = [0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 6, 7];

const fn ln(x: f64) -> f64 {
    let mut m = x;
    let mut k = 0i32;
    while m >= 2.0 {
        m /= 2.0;
        k += 1;
    }
    while m < 1.0 {
        m *= 2.0;
        k -= 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let mut term = y;
    let mut sum = 0.0;
    let mut n = 1;
    while n < 40 {
        sum += term / n as f64;
        term *= y2;
        n += 2;
    }
    k as f64 * core::f64::consts::LN_2 + 2.0 * sum
}

const fn build_lmr() -> [[u8; 64]; 64] {
    let mut table = [[0u8; 64]; 64];
    let mut depth = 1;
    while depth < 64 {
        let mut count = 1;
        while count < 64 {
            let value = 0.75 + ln(depth as f64) * ln(count as f64) / 2.25;
            table[depth][count] = value as u8;
            count += 1;
        }
        depth += 1;
    }
    table
}

static LMR_TABLE: [[u8; 64]; 64] = build_lmr();

#[derive(Clone, Copy, Debug)]
pub struct Params {
    pub aspiration: bool,
    pub lmr: bool,
    pub nmp: bool,
    pub rfp: bool,
    pub razoring: bool,
    pub futility: bool,
    pub lmp: bool,
    pub see_pruning: bool,
    pub iir: bool,
    pub capture_history: bool,
    pub cont_history: bool,
    pub singular: bool,
    pub probcut: bool,
    pub tt_eval: bool,
    pub hist_lmr: bool,
    pub nnue: bool,
    pub hist_pruning: bool,
    /// Pawn-structure correction history on top of the static evaluation.
    pub corr_hist: bool,
    /// When the time runs out in the middle of a depth, keep the best move that depth has
    /// already proven instead of throwing the whole depth away.
    pub partial_depth: bool,
    pub hist_prune_margin: i32,
    pub rfp_margin: i32,
    pub razor_margin: i32,
    pub futility_base: i32,
    pub futility_slope: i32,
    pub nmp_base: i32,
    pub nmp_verify_depth: i32,
    pub see_capture_margin: i32,
    pub see_quiet_margin: i32,
    pub aspiration_delta: i32,
    pub probcut_margin: i32,
    pub singular_depth: i32,
}

impl Params {
    pub const fn baseline() -> Params {
        Params {
            aspiration: false,
            lmr: false,
            nmp: false,
            rfp: false,
            razoring: false,
            futility: false,
            lmp: false,
            see_pruning: false,
            iir: false,
            capture_history: false,
            cont_history: false,
            singular: false,
            probcut: false,
            tt_eval: false,
            hist_lmr: false,
            nnue: true,
            hist_pruning: false,
            corr_hist: false,
            partial_depth: false,
            hist_prune_margin: 3000,
            rfp_margin: 80,
            razor_margin: 250,
            futility_base: 100,
            futility_slope: 120,
            nmp_base: 3,
            nmp_verify_depth: 12,
            see_capture_margin: 100,
            see_quiet_margin: 60,
            aspiration_delta: 20,
            probcut_margin: 200,
            singular_depth: 8,
        }
    }

    pub fn set(&mut self, name: &str, value: i32) -> bool {
        let flag = value != 0;
        match name.to_ascii_lowercase().as_str() {
            "aspiration" => self.aspiration = flag,
            "lmr" => self.lmr = flag,
            "nmp" => self.nmp = flag,
            "rfp" => self.rfp = flag,
            "razoring" => self.razoring = flag,
            "futility" => self.futility = flag,
            "lmp" => self.lmp = flag,
            "seepruning" => self.see_pruning = flag,
            "iir" => self.iir = flag,
            "capturehistory" => self.capture_history = flag,
            "conthistory" => self.cont_history = flag,
            "singular" => self.singular = flag,
            "probcut" => self.probcut = flag,
            "tteval" => self.tt_eval = flag,
            "histlmr" => self.hist_lmr = flag,
            "usennue" => self.nnue = flag,
            "histpruning" => self.hist_pruning = flag,
            "corrhist" => self.corr_hist = flag,
            "partialdepth" => self.partial_depth = flag,
            "rfpmargin" => self.rfp_margin = value,
            "razormargin" => self.razor_margin = value,
            "futilitybase" => self.futility_base = value,
            "futilityslope" => self.futility_slope = value,
            "nmpbase" => self.nmp_base = value,
            "nmpverifydepth" => self.nmp_verify_depth = value,
            "seecapturemargin" => self.see_capture_margin = value,
            "seequietmargin" => self.see_quiet_margin = value,
            "aspirationdelta" => self.aspiration_delta = value,
            "probcutmargin" => self.probcut_margin = value,
            "singulardepth" => self.singular_depth = value,
            "histprunemargin" => self.hist_prune_margin = value,
            _ => return false,
        }
        true
    }
}

impl Default for Params {
    fn default() -> Params {
        Params {
            aspiration: true,
            lmr: true,
            nmp: true,
            rfp: true,
            futility: true,
            lmp: true,
            see_pruning: true,
            tt_eval: true,
            cont_history: true,
            singular: true,
            iir: true,
            corr_hist: true,
            partial_depth: true,
            ..Params::baseline()
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SearchLimits {
    pub depth: i32,
    pub nodes: u64,
    pub soft: Option<Duration>,
    pub hard: Option<Duration>,
    pub infinite: bool,
    pub start: Instant,
    /// How many root lines (best moves) to look for.
    pub multi_pv: usize,
}

impl SearchLimits {
    pub fn depth_only(depth: i32) -> SearchLimits {
        SearchLimits {
            depth,
            nodes: 0,
            soft: None,
            hard: None,
            infinite: false,
            start: Instant::now(),
            multi_pv: 1,
        }
    }
}

/// What a finished iteration of the main thread reports.
#[derive(Clone, Debug)]
pub struct ProgressInfo {
    pub depth: i32,
    pub score: i32,
    pub pv: Vec<Move>,
    pub seldepth: usize,
    pub nodes: u64,
    pub hashfull: usize,
}

pub type ProgressFn<'s> = &'s (dyn Fn(&ProgressInfo) + Sync);

pub struct SharedState<'s> {
    pub stop: AtomicBool,
    pub nodes: AtomicU64,
    pub pondering: AtomicBool,
    pub ponder_offset_ms: AtomicU64,
    /// A stop flag owned by the caller (the window), polled next to `stop`.
    pub external_stop: Option<&'s AtomicBool>,
    /// Called by the main thread after every completed depth.
    pub progress: Option<ProgressFn<'s>>,
}

impl SharedState<'_> {
    pub fn new() -> SharedState<'static> {
        SharedState {
            stop: AtomicBool::new(false),
            nodes: AtomicU64::new(0),
            pondering: AtomicBool::new(false),
            ponder_offset_ms: AtomicU64::new(0),
            external_stop: None,
            progress: None,
        }
    }
}

impl Default for SharedState<'static> {
    fn default() -> SharedState<'static> {
        SharedState::new()
    }
}

const CONT_SIZE: usize = 12 * 64 * 12 * 64;
/// Entries per side in the pawn correction history, its fixed-point scale and its limit.
const CORR_SIZE: usize = 1 << 14;
const CORR_GRAIN: i32 = 256;
const CORR_LIMIT: i32 = 64 * CORR_GRAIN;

pub struct Heuristics {
    butterfly: [[[i16; 64]; 64]; 2],
    counter: [[Move; 64]; 12],
    capture: [[[i16; 6]; 64]; 12],
    cont: Box<[i16]>,
    corr: Box<[[i16; CORR_SIZE]; 2]>,
}

impl Heuristics {
    pub fn new() -> Box<Heuristics> {
        Box::new(Heuristics {
            butterfly: [[[0; 64]; 64]; 2],
            counter: [[Move::NONE; 64]; 12],
            capture: [[[0; 6]; 64]; 12],
            cont: vec![0i16; CONT_SIZE].into_boxed_slice(),
            corr: Box::new([[0; CORR_SIZE]; 2]),
        })
    }

    pub fn clear(&mut self) {
        self.butterfly = [[[0; 64]; 64]; 2];
        self.counter = [[Move::NONE; 64]; 12];
        self.capture = [[[0; 6]; 64]; 12];
        self.cont.fill(0);
        *self.corr = [[0; CORR_SIZE]; 2];
    }
}

#[inline(always)]
fn cont_index(prev_piece: usize, prev_to: usize, piece: usize, to: usize) -> usize {
    ((prev_piece * 64 + prev_to) * 12 + piece) * 64 + to
}

#[inline(always)]
fn gravity(entry: &mut i16, bonus: i32) {
    let current = *entry as i32;
    *entry = (current + bonus - current * bonus.abs() / HISTORY_MAX) as i16;
}

fn capture_slot<P: SearchBoard>(pos: &P, mv: Move) -> Option<(usize, usize, usize)> {
    if !mv.is_capture() {
        return None;
    }
    let victim = if mv.is_en_passant() {
        PieceType::Pawn.idx()
    } else {
        pos.piece_on(mv.to_sq())?.piece_type().idx()
    };
    let piece = pos.piece_on(mv.from_sq())?.idx();
    Some((piece, mv.to_sq().idx(), victim))
}

#[derive(Clone, Debug, Default)]
pub struct RootLine {
    pub mv: Move,
    pub score: i32,
    pub pv: Vec<Move>,
}

#[derive(Clone, Debug, Default)]
pub struct SearchResult {
    /// The lines of the last completed depth, best first (one with a single line).
    pub lines: Vec<RootLine>,
    pub best_move: Move,
    pub ponder_move: Move,
    pub score: i32,
    pub depth: i32,
    pub nodes: u64,
    pub pv: Vec<Move>,
}

#[derive(Clone, Copy)]
struct StackEntry {
    static_eval: i32,
    killers: [Move; 2],
    mv: Move,
    piece: usize,
    excluded: Move,
}

const EMPTY_ENTRY: StackEntry = StackEntry {
    static_eval: NO_EVAL,
    killers: [Move::NONE; 2],
    mv: Move::NONE,
    piece: 0,
    excluded: Move::NONE,
};

#[inline(always)]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_IN_MAX {
        score + ply as i32
    } else if score <= -MATE_IN_MAX {
        score - ply as i32
    } else {
        score
    }
}

#[inline(always)]
fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_IN_MAX {
        score - ply as i32
    } else if score <= -MATE_IN_MAX {
        score + ply as i32
    } else {
        score
    }
}

#[inline(always)]
fn bound_allows(bound: Bound, score: i32, alpha: i32, beta: i32) -> bool {
    match bound {
        Bound::Exact => true,
        Bound::Lower => score >= beta,
        Bound::Upper => score <= alpha,
        Bound::None => false,
    }
}

pub fn format_score(score: i32) -> String {
    if score >= MATE_IN_MAX {
        format!("mate {}", (MATE - score + 1) / 2)
    } else if score <= -MATE_IN_MAX {
        format!("mate -{}", (MATE + score) / 2)
    } else {
        format!("cp {score}")
    }
}

fn tactical_score<P: SearchBoard>(pos: &P, mv: Move, history: i32) -> i32 {
    let victim = if mv.is_en_passant() {
        SEE_VALUE[PieceType::Pawn.idx()]
    } else {
        pos.piece_on(mv.to_sq()).map_or(0, |p| SEE_VALUE[p.piece_type().idx()])
    };
    let attacker = pos.piece_on(mv.from_sq()).map_or(0, |p| p.piece_type().idx() as i32);
    let mvv_lva = victim * 16 - attacker + history / 8;
    match mv.promotion_piece() {
        Some(PieceType::Queen) => GOOD_CAPTURE + 20_000 + mvv_lva,
        Some(_) => BAD_CAPTURE + mvv_lva,
        None => {
            if pos.see_ge(mv, 0) {
                GOOD_CAPTURE + mvv_lva
            } else {
                BAD_CAPTURE + mvv_lva
            }
        }
    }
}

struct Searcher<'a, P: SearchBoard> {
    board: std::marker::PhantomData<fn() -> P>,
    id: usize,
    tt: &'a TranspositionTable,
    shared: &'a SharedState<'a>,
    limits: &'a SearchLimits,
    params: Params,
    heur: &'a mut Heuristics,
    nodes: u64,
    flushed: u64,
    seldepth: usize,
    stopped: bool,
    root_depth: i32,
    nmp_min_ply: usize,
    root_excluded: Vec<Move>,
    /// Best root move of the depth being searched, once one has been fully searched.
    root_partial: Option<(Move, i32)>,
    stack: [StackEntry; MAX_PLY + 4],
    pv: [[Move; MAX_PLY + 1]; MAX_PLY + 1],
    pv_len: [usize; MAX_PLY + 1],
    hist: [u64; HIST_CAP],
    hist_len: usize,
    net: Option<Arc<Network>>,
    acc: Vec<Accumulator>,
}

impl<'a, P: SearchBoard> Searcher<'a, P> {
    #[allow(clippy::too_many_arguments, reason = "the search state is passed in explicitly")]
    fn new(
        id: usize,
        tt: &'a TranspositionTable,
        shared: &'a SharedState<'a>,
        limits: &'a SearchLimits,
        params: Params,
        heur: &'a mut Heuristics,
        root: &P,
        game_hist: &[u64],
    ) -> Searcher<'a, P> {
        let keep = game_hist.len().min(HIST_CAP - MAX_PLY - 8);
        let mut hist = [0u64; HIST_CAP];
        hist[..keep].copy_from_slice(&game_hist[game_hist.len() - keep..]);
        let mut hist_len = keep;
        if hist_len == 0 || hist[hist_len - 1] != root.hash() {
            hist[hist_len] = root.hash();
            hist_len += 1;
        }
        let net = if params.nnue { nnue::current() } else { None };
        let mut acc = Vec::new();
        if let Some(network) = &net {
            acc = vec![Accumulator::default(); MAX_PLY + 4];
            nnue::refresh(network, &mut acc[0], root);
        }
        Searcher {
            board: std::marker::PhantomData,
            id,
            tt,
            shared,
            limits,
            params,
            heur,
            nodes: 0,
            flushed: 0,
            seldepth: 0,
            stopped: false,
            root_depth: 0,
            nmp_min_ply: 0,
            root_excluded: Vec::new(),
            root_partial: None,
            stack: [EMPTY_ENTRY; MAX_PLY + 4],
            pv: [[Move::NONE; MAX_PLY + 1]; MAX_PLY + 1],
            pv_len: [0; MAX_PLY + 1],
            hist,
            hist_len,
            net,
            acc,
        }
    }

    #[inline(always)]
    fn evaluate(&self, pos: &P, ply: usize) -> i32 {
        if let Some(score) = pos.bare_king_eval() {
            return score;
        }
        match &self.net {
            Some(net) => {
                #[cfg(debug_assertions)]
                {
                    let mut fresh = Accumulator::default();
                    nnue::scalar_refresh(net, &mut fresh, pos);
                    assert!(
                        fresh.v == self.acc[ply].v,
                        "accumulator out of sync at ply {ply}: {}",
                        pos.fen()
                    );
                }
                nnue::evaluate(net, &self.acc[ply], pos.side_to_move())
                    .clamp(-MATE_IN_MAX + 1, MATE_IN_MAX - 1)
            }
            None => pos.classical_eval(),
        }
    }

    #[inline(always)]
    fn corr_slot(pos: &P) -> (usize, usize) {
        let key = pos.pawns(Color::White).wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ pos.pawns(Color::Black).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        (pos.side_to_move().idx(), (key >> 50) as usize & (CORR_SIZE - 1))
    }

    /// The static evaluation corrected by what earlier searches of the same pawn structure
    /// found (`raw` is the network's evaluation, as stored in the table).
    #[inline(always)]
    fn corrected(&self, pos: &P, raw: i32) -> i32 {
        if !self.params.corr_hist {
            return raw;
        }
        let (side, index) = Self::corr_slot(pos);
        let correction = i32::from(self.heur.corr[side][index]) / CORR_GRAIN;
        (raw + correction).clamp(-MATE_IN_MAX + 1, MATE_IN_MAX - 1)
    }

    fn update_correction(&mut self, pos: &P, depth: i32, diff: i32) {
        let (side, index) = Self::corr_slot(pos);
        let weight = (depth + 1).min(16);
        let entry = &mut self.heur.corr[side][index];
        let value = (i32::from(*entry) * (256 - weight) + diff * CORR_GRAIN * weight) / 256;
        *entry = value.clamp(-CORR_LIMIT, CORR_LIMIT) as i16;
    }

    #[inline(always)]
    fn update_accumulator(&mut self, pos: &P, mv: Move, ply: usize) {
        if let Some(net) = &self.net {
            let (head, tail) = self.acc.split_at_mut(ply + 1);
            nnue::update(net, &head[ply], &mut tail[0], pos, mv);
        }
    }

    #[inline(always)]
    fn make_move(&mut self, pos: &P, mv: Move, ply: usize) -> P {
        self.update_accumulator(pos, mv, ply);
        pos.make_move(mv)
    }

    #[inline(always)]
    fn make_null_move(&mut self, pos: &P, ply: usize) -> P {
        if self.net.is_some() {
            self.acc[ply + 1] = self.acc[ply];
        }
        pos.make_null_move()
    }

    fn flush_nodes(&mut self) {
        let delta = self.nodes - self.flushed;
        self.flushed = self.nodes;
        self.shared.nodes.fetch_add(delta, Ordering::Relaxed);
    }

    fn trigger_stop(&mut self) {
        self.stopped = true;
        self.shared.stop.store(true, Ordering::Relaxed);
    }

    fn poll(&mut self) {
        let delta = self.nodes - self.flushed;
        self.flushed = self.nodes;
        let total = self.shared.nodes.fetch_add(delta, Ordering::Relaxed) + delta;
        if self.root_depth <= 1 {
            return;
        }
        if self.shared.stop.load(Ordering::Relaxed)
            || self.shared.external_stop.is_some_and(|f| f.load(Ordering::Relaxed))
        {
            self.stopped = true;
            return;
        }
        if self.id == 0 {
            if self.limits.nodes > 0 && total >= self.limits.nodes {
                self.trigger_stop();
                return;
            }
            if let Some(hard) = self.limits.hard
                && self.limit_clock() >= hard
            {
                self.trigger_stop();
            }
        }
    }

    fn is_draw(&self, pos: &P, ply: usize) -> bool {
        if pos.insufficient_material() {
            return true;
        }
        let halfmove = pos.halfmove_clock() as usize;
        if halfmove >= 100 {
            return !pos.in_check() || !pos.legal_moves().is_empty();
        }
        let end = halfmove.min(self.hist_len - 1);
        let key = pos.hash();
        let mut seen = 0;
        let mut back = 4;
        while back <= end {
            if self.hist[self.hist_len - 1 - back] == key {
                if back <= ply {
                    return true;
                }
                seen += 1;
                if seen >= 2 {
                    return true;
                }
            }
            back += 2;
        }
        false
    }

    #[inline(always)]
    fn push_hash(&mut self, key: u64) {
        self.hist[self.hist_len] = key;
        self.hist_len += 1;
    }

    #[inline(always)]
    fn pop_hash(&mut self) {
        self.hist_len -= 1;
    }

    fn update_pv(&mut self, ply: usize, mv: Move) {
        self.pv[ply][0] = mv;
        let child_len = self.pv_len[ply + 1];
        for i in 0..child_len {
            self.pv[ply][i + 1] = self.pv[ply + 1][i];
        }
        self.pv_len[ply] = child_len + 1;
    }

    fn update_history(&mut self, color: Color, mv: Move, bonus: i32) {
        let entry = &mut self.heur.butterfly[color.idx()][mv.from_sq().idx()][mv.to_sq().idx()];
        gravity(entry, bonus);
    }

    fn update_cont(&mut self, ply: usize, piece: usize, mv: Move, bonus: i32) {
        let to = mv.to_sq().idx();
        for back in [1usize, 2] {
            if ply >= back {
                let prev = self.stack[ply - back];
                if !prev.mv.is_none() {
                    let index = cont_index(prev.piece, prev.mv.to_sq().idx(), piece, to);
                    gravity(&mut self.heur.cont[index], bonus);
                }
            }
        }
    }

    fn quiet_history(&self, us: Color, piece: usize, mv: Move, ply: usize) -> i32 {
        let to = mv.to_sq().idx();
        let mut score = self.heur.butterfly[us.idx()][mv.from_sq().idx()][to] as i32;
        if self.params.cont_history {
            for back in [1usize, 2] {
                if ply >= back {
                    let prev = &self.stack[ply - back];
                    if !prev.mv.is_none() {
                        let index = cont_index(prev.piece, prev.mv.to_sq().idx(), piece, to);
                        score += self.heur.cont[index] as i32;
                    }
                }
            }
        }
        score
    }

    fn capture_history(&self, pos: &P, mv: Move) -> i32 {
        if !self.params.capture_history {
            return 0;
        }
        match capture_slot(pos, mv) {
            Some((piece, to, victim)) => self.heur.capture[piece][to][victim] as i32,
            None => 0,
        }
    }

    fn reward_capture(&mut self, pos: &P, mv: Move, bonus: i32) {
        if let Some((piece, to, victim)) = capture_slot(pos, mv) {
            gravity(&mut self.heur.capture[piece][to][victim], bonus);
        }
    }

    fn score_moves(
        &self,
        pos: &P,
        list: &MoveList,
        tt_move: Move,
        ply: usize,
        scores: &mut [i32; MAX_MOVES],
    ) {
        let us = pos.side_to_move();
        let killers = self.stack[ply].killers;
        let counter = if ply > 0 && !self.stack[ply - 1].mv.is_none() {
            let prev = &self.stack[ply - 1];
            self.heur.counter[prev.piece][prev.mv.to_sq().idx()]
        } else {
            Move::NONE
        };
        for (i, &mv) in list.iter().enumerate() {
            scores[i] = if mv == tt_move {
                TT_MOVE_SCORE
            } else if mv.is_capture() || mv.is_promotion() {
                tactical_score(pos, mv, self.capture_history(pos, mv))
            } else if mv == killers[0] {
                KILLER_SCORE + 1
            } else if mv == killers[1] {
                KILLER_SCORE
            } else if mv == counter {
                COUNTER_SCORE
            } else {
                let piece = pos.piece_on(mv.from_sq()).map_or(0, |p| p.idx());
                self.quiet_history(us, piece, mv, ply)
            };
        }
    }

    fn search<const PV: bool>(
        &mut self,
        pos: &P,
        mut alpha: i32,
        mut beta: i32,
        mut depth: i32,
        ply: usize,
    ) -> i32 {
        let in_check = pos.in_check();
        if in_check {
            depth += 1;
        }
        if depth <= 0 {
            return self.qsearch::<PV>(pos, alpha, beta, ply);
        }

        if PV {
            self.pv_len[ply] = 0;
        }
        self.nodes += 1;
        if self.nodes & 1023 == 0 {
            self.poll();
        }
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }

        let is_root = ply == 0;
        if !is_root {
            if self.is_draw(pos, ply) {
                return 0;
            }
            if ply >= MAX_PLY - 1 {
                return if in_check { 0 } else { self.evaluate(pos, ply) };
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        let p = self.params;
        let us = pos.side_to_move();
        let key = pos.hash();
        let excluded = self.stack[ply].excluded;
        let mut tt_move = Move::NONE;
        let mut tt_eval = NO_EVAL;
        let mut tt_score = 0;
        let mut tt_depth = -1;
        let mut tt_bound = Bound::None;
        if let Some(entry) = self.tt.probe(key) {
            tt_move = entry.mv;
            tt_eval = entry.eval;
            tt_score = score_from_tt(entry.score, ply);
            tt_depth = entry.depth;
            tt_bound = entry.bound;
            if !PV
                && excluded.is_none()
                && entry.depth >= depth
                && bound_allows(entry.bound, tt_score, alpha, beta)
                && pos.halfmove_clock() < 90
            {
                return tt_score;
            }
        }

        // `raw_eval` goes into the table, the corrected one steers the search.
        let raw_eval = if in_check {
            NO_EVAL
        } else if tt_eval != NO_EVAL {
            tt_eval
        } else {
            self.evaluate(pos, ply)
        };
        let static_eval = if in_check { NO_EVAL } else { self.corrected(pos, raw_eval) };
        self.stack[ply].static_eval = static_eval;
        self.stack[ply + 1].killers = [Move::NONE; 2];
        let improving = !in_check
            && ply >= 2
            && self.stack[ply - 2].static_eval != NO_EVAL
            && static_eval > self.stack[ply - 2].static_eval;

        let mut eval = static_eval;
        if p.tt_eval && !in_check && tt_score.abs() < MATE_IN_MAX {
            let usable = match tt_bound {
                Bound::Exact => true,
                Bound::Lower => tt_score > static_eval,
                Bound::Upper => tt_score < static_eval,
                Bound::None => false,
            };
            if usable {
                eval = tt_score;
            }
        }

        if p.iir && depth >= 4 && tt_move.is_none() {
            depth -= 1;
        }

        if !PV && !in_check {
            if p.razoring
                && excluded.is_none()
                && depth <= 3
                && alpha.abs() < MATE_IN_MAX
                && eval + p.razor_margin * depth <= alpha
            {
                let value = self.qsearch::<false>(pos, alpha, alpha + 1, ply);
                if self.stopped {
                    return 0;
                }
                if value <= alpha {
                    return value;
                }
            }

            if p.rfp
                && depth <= 8
                && eval - p.rfp_margin * (depth - improving as i32) >= beta
                && beta > -MATE_IN_MAX
                && eval < MATE_IN_MAX
            {
                return eval;
            }

            if p.nmp
                && excluded.is_none()
                && depth >= 3
                && eval >= beta
                && beta > -MATE_IN_MAX
                && ply >= self.nmp_min_ply
                && !self.stack[ply - 1].mv.is_none()
                && pos.has_non_pawn_material(us)
            {
                let reduction = p.nmp_base + depth / 4 + ((eval - beta) / 200).min(3);
                let child = self.make_null_move(pos, ply);
                self.stack[ply].mv = Move::NONE;
                self.stack[ply].piece = 0;
                self.push_hash(child.hash());
                let score =
                    -self.search::<false>(&child, -beta, -beta + 1, depth - 1 - reduction, ply + 1);
                self.pop_hash();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    let score = if score >= MATE_IN_MAX { beta } else { score };
                    if depth < p.nmp_verify_depth {
                        return score;
                    }
                    let saved = self.nmp_min_ply;
                    self.nmp_min_ply = ply + 3 * (depth - reduction) as usize / 4;
                    let verify = self.search::<false>(pos, beta - 1, beta, depth - reduction, ply);
                    self.nmp_min_ply = saved;
                    if self.stopped {
                        return 0;
                    }
                    if verify >= beta {
                        return score;
                    }
                }
            }

            if p.probcut
                && excluded.is_none()
                && depth >= 5
                && beta.abs() < MATE_IN_MAX
                && !(tt_depth >= depth - 3
                    && matches!(tt_bound, Bound::Exact | Bound::Upper)
                    && tt_score < beta + p.probcut_margin)
            {
                let pc_beta = beta + p.probcut_margin;
                let mut caps = MoveList::new();
                pos.generate::<GEN_TACTICAL>(&mut caps);
                let mut cap_scores = [0i32; MAX_MOVES];
                self.score_moves(pos, &caps, tt_move, ply, &mut cap_scores);
                let cap_len = caps.len();
                for i in 0..cap_len {
                    let mut pick = i;
                    for j in i + 1..cap_len {
                        if cap_scores[j] > cap_scores[pick] {
                            pick = j;
                        }
                    }
                    caps.swap(i, pick);
                    cap_scores.swap(i, pick);
                    let mv = caps[i];
                    if !pos.see_ge(mv, pc_beta - eval) {
                        continue;
                    }
                    let child = self.make_move(pos, mv, ply);
                    self.tt.prefetch(child.hash());
                    let moved = pos.piece_on(mv.from_sq()).map_or(0, |piece| piece.idx());
                    self.stack[ply].mv = mv;
                    self.stack[ply].piece = moved;
                    self.push_hash(child.hash());
                    let mut value = -self.qsearch::<false>(&child, -pc_beta, -pc_beta + 1, ply + 1);
                    if value >= pc_beta {
                        value = -self.search::<false>(
                            &child,
                            -pc_beta,
                            -pc_beta + 1,
                            depth - 4,
                            ply + 1,
                        );
                    }
                    self.pop_hash();
                    if self.stopped {
                        return 0;
                    }
                    if value >= pc_beta {
                        let result = value - (pc_beta - beta);
                        self.tt.store(
                            key,
                            mv,
                            score_to_tt(result, ply),
                            raw_eval,
                            depth - 3,
                            Bound::Lower,
                        );
                        return result;
                    }
                }
            }
        }

        let mut list = MoveList::new();
        pos.generate::<GEN_ALL>(&mut list);
        if list.is_empty() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let mut scores = [0i32; MAX_MOVES];
        self.score_moves(pos, &list, tt_move, ply, &mut scores);

        let original_alpha = alpha;
        let mut best = -INFINITY;
        let mut best_move = Move::NONE;
        let mut move_count = 0i32;
        let mut quiets = [Move::NONE; 64];
        let mut quiet_count = 0usize;
        let mut captures = [Move::NONE; 32];
        let mut capture_count = 0usize;
        let mut skip_quiets = false;
        let len = list.len();

        for i in 0..len {
            let mut pick = i;
            for j in i + 1..len {
                if scores[j] > scores[pick] {
                    pick = j;
                }
            }
            list.swap(i, pick);
            scores.swap(i, pick);
            let mv = list[i];
            let is_capture = mv.is_capture();
            let is_quiet = !is_capture && !mv.is_promotion();
            if mv == excluded || (is_root && self.root_excluded.contains(&mv)) {
                continue;
            }
            move_count += 1;

            let mate_window = alpha >= MATE_IN_MAX || beta <= -MATE_IN_MAX;
            let can_prune = !is_root && best > -MATE_IN_MAX && !mate_window;
            // Captures and promotions: SEE pruning first, it saves the move. Quiet moves are
            // tested after the cheaper move-count and futility pruning below (same tree).
            if can_prune && p.see_pruning && depth <= 8 && !is_quiet {
                let margin = if is_capture {
                    -p.see_capture_margin * depth
                } else {
                    -p.see_quiet_margin * depth
                };
                if !pos.see_ge(mv, margin) {
                    continue;
                }
            }

            // Only quiet moves need to know about check before they are played (move-count,
            // futility and SEE pruning, reductions), and they find out without playing.
            let gives_check = is_quiet && pos.gives_check(mv);

            if can_prune && is_quiet && !in_check && !gives_check {
                if skip_quiets {
                    continue;
                }
                if p.lmp && depth <= 6 {
                    let base = 3 + depth * depth;
                    let limit = if improving { base } else { base / 2 };
                    if move_count > limit {
                        skip_quiets = true;
                        continue;
                    }
                }
                if p.futility
                    && depth <= 6
                    && alpha.abs() < MATE_IN_MAX
                    && eval + p.futility_base + p.futility_slope * depth <= alpha
                {
                    skip_quiets = true;
                    continue;
                }
                if p.see_pruning && depth <= 8 && !pos.see_ge(mv, -p.see_quiet_margin * depth) {
                    continue;
                }
                if p.hist_pruning && depth <= 4 {
                    let piece = pos.piece_on(mv.from_sq()).map_or(0, |piece| piece.idx());
                    if self.quiet_history(us, piece, mv, ply) < -p.hist_prune_margin * depth {
                        continue;
                    }
                }
            }

            if can_prune
                && is_quiet
                && (in_check || gives_check)
                && p.see_pruning
                && depth <= 8
                && !pos.see_ge(mv, -p.see_quiet_margin * depth)
            {
                continue;
            }

            let mut extension = 0i32;
            if p.singular
                && !is_root
                && mv == tt_move
                && excluded.is_none()
                && depth >= p.singular_depth
                && tt_depth >= depth - 3
                && matches!(tt_bound, Bound::Lower | Bound::Exact)
                && tt_score.abs() < MATE_IN_MAX
                && ply < 2 * self.root_depth.max(1) as usize
            {
                let singular_beta = tt_score - depth * 2;
                self.stack[ply].excluded = mv;
                let value = self.search::<false>(
                    pos,
                    singular_beta - 1,
                    singular_beta,
                    (depth - 1) / 2,
                    ply,
                );
                self.stack[ply].excluded = Move::NONE;
                if self.stopped {
                    return 0;
                }
                if value < singular_beta {
                    extension = 1;
                    if !PV && value < singular_beta - 25 {
                        extension = 2;
                    }
                } else if singular_beta >= beta {
                    return singular_beta;
                } else if tt_score >= beta {
                    extension = -1;
                }
            }

            let child = pos.make_move(mv);
            self.tt.prefetch(child.hash());
            self.update_accumulator(pos, mv, ply);
            let moved = pos.piece_on(mv.from_sq()).map_or(0, |piece| piece.idx());
            self.stack[ply].mv = mv;
            self.stack[ply].piece = moved;
            self.push_hash(child.hash());

            let new_depth = depth - 1 + extension;
            let mut score;
            if move_count == 1 {
                score = -self.search::<PV>(&child, -beta, -alpha, new_depth, ply + 1);
            } else {
                let mut reduction = 0i32;
                if p.lmr && depth >= 3 && move_count > 2 && is_quiet && !mate_window {
                    reduction =
                        LMR_TABLE[depth.min(63) as usize][move_count.min(63) as usize] as i32;
                    if PV {
                        reduction -= 1;
                    }
                    if !improving {
                        reduction += 1;
                    }
                    if gives_check {
                        reduction -= 1;
                    }
                    if p.hist_lmr {
                        reduction -= self.quiet_history(us, moved, mv, ply) / 6144;
                    }
                }
                let reduced = if reduction > 0 {
                    (new_depth - reduction).clamp(1, new_depth.max(1))
                } else {
                    new_depth
                };
                score = -self.search::<false>(&child, -alpha - 1, -alpha, reduced, ply + 1);
                if score > alpha && reduced < new_depth {
                    score = -self.search::<false>(&child, -alpha - 1, -alpha, new_depth, ply + 1);
                }
                if PV && score > alpha && score < beta {
                    score = -self.search::<true>(&child, -beta, -alpha, new_depth, ply + 1);
                }
            }
            self.pop_hash();
            if self.stopped {
                return 0;
            }

            if score > best {
                best = score;
                if score > alpha {
                    best_move = mv;
                    alpha = score;
                    if PV {
                        self.update_pv(ply, mv);
                    }
                    if is_root {
                        self.root_partial = Some((mv, score));
                    }
                    if alpha >= beta {
                        if is_quiet {
                            self.reward_quiet(pos, ply, mv, depth, &quiets[..quiet_count]);
                        }
                        if p.capture_history {
                            let winner = if is_capture { mv } else { Move::NONE };
                            self.reward_captures(pos, depth, winner, &captures[..capture_count]);
                        }
                        break;
                    }
                }
            }
            if is_quiet && quiet_count < quiets.len() {
                quiets[quiet_count] = mv;
                quiet_count += 1;
            } else if is_capture && capture_count < captures.len() {
                captures[capture_count] = mv;
                capture_count += 1;
            }
        }

        let bound = if best >= beta {
            Bound::Lower
        } else if best > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        if excluded.is_none() {
            self.tt.store(key, best_move, score_to_tt(best, ply), raw_eval, depth, bound);
            // Teach the correction history how far the evaluation was from the search result,
            // when the result says something exact enough about it.
            if p.corr_hist
                && !in_check
                && (best_move.is_none() || !(best_move.is_capture() || best_move.is_promotion()))
                && best.abs() < MATE_IN_MAX
                && !(bound == Bound::Lower && best <= static_eval)
                && !(bound == Bound::Upper && best >= static_eval)
            {
                self.update_correction(pos, depth, best - static_eval);
            }
        }
        best
    }

    fn reward_captures(&mut self, pos: &P, depth: i32, winner: Move, tried: &[Move]) {
        let bonus = (155 * depth - 80).clamp(0, 2_000);
        if !winner.is_none() {
            self.reward_capture(pos, winner, bonus);
        }
        for &capture in tried {
            if capture != winner {
                self.reward_capture(pos, capture, -bonus);
            }
        }
    }

    fn reward_quiet(&mut self, pos: &P, ply: usize, mv: Move, depth: i32, tried: &[Move]) {
        let us = pos.side_to_move();
        if self.stack[ply].killers[0] != mv {
            self.stack[ply].killers[1] = self.stack[ply].killers[0];
            self.stack[ply].killers[0] = mv;
        }
        let bonus = (155 * depth - 80).clamp(0, 2_000);
        self.update_history(us, mv, bonus);
        for &quiet in tried {
            self.update_history(us, quiet, -bonus);
        }
        if self.params.cont_history {
            let piece = pos.piece_on(mv.from_sq()).map_or(0, |p| p.idx());
            self.update_cont(ply, piece, mv, bonus);
            for &quiet in tried {
                let piece = pos.piece_on(quiet.from_sq()).map_or(0, |p| p.idx());
                self.update_cont(ply, piece, quiet, -bonus);
            }
        }
        if ply > 0 && !self.stack[ply - 1].mv.is_none() {
            let prev = self.stack[ply - 1];
            self.heur.counter[prev.piece][prev.mv.to_sq().idx()] = mv;
        }
    }

    fn qsearch<const PV: bool>(&mut self, pos: &P, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if PV {
            self.pv_len[ply] = 0;
        }
        self.nodes += 1;
        if self.nodes & 1023 == 0 {
            self.poll();
        }
        if self.stopped {
            return 0;
        }
        if ply > self.seldepth {
            self.seldepth = ply;
        }
        if self.is_draw(pos, ply) {
            return 0;
        }
        let in_check = pos.in_check();
        if ply >= MAX_PLY - 1 {
            return if in_check { 0 } else { self.evaluate(pos, ply) };
        }

        let key = pos.hash();
        let mut tt_move = Move::NONE;
        let mut tt_eval = NO_EVAL;
        if let Some(entry) = self.tt.probe(key) {
            tt_move = entry.mv;
            tt_eval = entry.eval;
            let tt_score = score_from_tt(entry.score, ply);
            if !PV && bound_allows(entry.bound, tt_score, alpha, beta) {
                return tt_score;
            }
        }

        let raw_eval;
        let mut best;
        if in_check {
            raw_eval = NO_EVAL;
            best = -INFINITY;
        } else {
            raw_eval = if tt_eval != NO_EVAL { tt_eval } else { self.evaluate(pos, ply) };
            best = self.corrected(pos, raw_eval);
            if best >= beta {
                return best;
            }
            if best > alpha {
                alpha = best;
            }
        }

        let mut list = MoveList::new();
        if in_check {
            pos.generate::<GEN_ALL>(&mut list);
            if list.is_empty() {
                return -MATE + ply as i32;
            }
        } else {
            pos.generate::<GEN_TACTICAL>(&mut list);
        }
        let mut scores = [0i32; MAX_MOVES];
        self.score_moves(pos, &list, tt_move, ply, &mut scores);

        let original_alpha = alpha;
        let mut best_move = Move::NONE;
        let len = list.len();
        for i in 0..len {
            let mut pick = i;
            for j in i + 1..len {
                if scores[j] > scores[pick] {
                    pick = j;
                }
            }
            list.swap(i, pick);
            scores.swap(i, pick);
            let mv = list[i];

            if !in_check && mv != tt_move && scores[i] < 0 {
                continue;
            }

            let child = self.make_move(pos, mv, ply);
            self.tt.prefetch(child.hash());
            self.push_hash(child.hash());
            let score = -self.qsearch::<PV>(&child, -beta, -alpha, ply + 1);
            self.pop_hash();
            if self.stopped {
                return 0;
            }

            if score > best {
                best = score;
                if score > alpha {
                    best_move = mv;
                    alpha = score;
                    if PV {
                        self.update_pv(ply, mv);
                    }
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        let bound = if best >= beta {
            Bound::Lower
        } else if best > original_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        self.tt.store(key, best_move, score_to_tt(best, ply), raw_eval, 0, bound);
        best
    }

    fn skips_depth(&self, depth: i32) -> bool {
        if self.id == 0 {
            return false;
        }
        let i = (self.id - 1) % SKIP_SIZE.len();
        ((depth + SKIP_PHASE[i]) / SKIP_SIZE[i]) % 2 != 0
    }

    fn limit_clock(&self) -> Duration {
        if self.shared.pondering.load(Ordering::Relaxed) {
            return Duration::ZERO;
        }
        let offset = Duration::from_millis(self.shared.ponder_offset_ms.load(Ordering::Relaxed));
        self.limits.start.elapsed().saturating_sub(offset)
    }

    fn report(&self, depth: i32, score: i32, pv: &[Move]) {
        if let Some(progress) = self.shared.progress {
            progress(&ProgressInfo {
                depth,
                score,
                pv: pv.to_vec(),
                seldepth: self.seldepth,
                nodes: self.shared.nodes.load(Ordering::Relaxed) + (self.nodes - self.flushed),
                hashfull: self.tt.hashfull(),
            });
        }
    }

    fn iterate(&mut self, root: &P, report: bool) -> SearchResult {
        let mut result = SearchResult::default();
        let root_moves = root.legal_moves();
        if root_moves.is_empty() {
            return result;
        }
        result.best_move = root_moves[0];

        let max_depth = self.limits.depth.clamp(1, MAX_PLY as i32 - 1);
        let wanted_lines = self.limits.multi_pv.clamp(1, root_moves.len());
        let mut previous = vec![0i32; wanted_lines];

        'depths: for depth in 1..=max_depth {
            if self.skips_depth(depth) {
                continue;
            }
            self.root_depth = depth;
            self.root_excluded.clear();
            self.root_partial = None;
            let mut lines: Vec<RootLine> = Vec::with_capacity(wanted_lines);

            for line_index in 0..wanted_lines {
                let mut delta = self.params.aspiration_delta;
                let (mut alpha, mut beta) = if self.params.aspiration && depth >= 5 {
                    (previous[line_index] - delta, previous[line_index] + delta)
                } else {
                    (-INFINITY, INFINITY)
                };

                let score = loop {
                    let score = self.search::<true>(root, alpha, beta, depth, 0);
                    if self.stopped {
                        break score;
                    }
                    if score <= alpha {
                        beta = (alpha + beta) / 2;
                        alpha = (score - delta).max(-INFINITY);
                    } else if score >= beta {
                        beta = (score + delta).min(INFINITY);
                    } else {
                        break score;
                    }
                    delta += delta / 2;
                    if delta > 500 {
                        alpha = -INFINITY;
                        beta = INFINITY;
                    }
                };
                if self.stopped || self.pv_len[0] == 0 {
                    // An unfinished depth is dropped, the last completed one stands. With one
                    // line, a root move that this depth has already searched to the end and
                    // found best is kept: it saw deeper than the last completed depth.
                    if self.params.partial_depth
                        && self.stopped
                        && wanted_lines == 1
                        && self.pv_len[0] > 0
                        && let Some((mv, score)) = self.root_partial
                        && self.pv[0][0] == mv
                    {
                        let pv = self.pv[0][..self.pv_len[0]].to_vec();
                        result.score = score;
                        result.best_move = mv;
                        result.ponder_move = pv.get(1).copied().unwrap_or(Move::NONE);
                        result.lines = vec![RootLine { mv, score, pv: pv.clone() }];
                        result.pv = pv;
                    }
                    self.root_excluded.clear();
                    break 'depths;
                }
                previous[line_index] = score;
                let pv = self.pv[0][..self.pv_len[0]].to_vec();
                self.root_excluded.push(pv[0]);
                lines.push(RootLine { mv: pv[0], score, pv });
            }
            self.root_excluded.clear();

            let top = &lines[0];
            result.score = top.score;
            result.depth = depth;
            result.best_move = top.mv;
            result.ponder_move = top.pv.get(1).copied().unwrap_or(Move::NONE);
            result.pv = top.pv.clone();
            result.lines = lines;
            if report && self.id == 0 {
                self.report(depth, result.score, &result.pv);
            }

            if self.id == 0 && !self.limits.infinite {
                if let Some(soft) = self.limits.soft
                    && self.limit_clock() >= soft
                {
                    break;
                }
                // A forced mate that is already on the board cannot get better.
                if self.limits.soft.is_some()
                    && wanted_lines == 1
                    && result.score.abs() >= MATE_IN_MAX
                    && MATE - result.score.abs() <= depth
                {
                    break;
                }
            }
        }

        self.root_excluded.clear();
        self.flush_nodes();
        result.nodes = self.nodes;
        result
    }
}

#[allow(clippy::too_many_arguments, reason = "the search state is passed in explicitly")]
pub fn think<P: SearchBoard>(
    root: &P,
    game_hist: &[u64],
    limits: &SearchLimits,
    tt: &TranspositionTable,
    shared: &SharedState<'_>,
    params: Params,
    heuristics: &mut [Box<Heuristics>],
    report: bool,
) -> SearchResult {
    let Some((main_heur, helpers)) = heuristics.split_first_mut() else {
        return SearchResult::default();
    };

    let mut result = std::thread::scope(|scope| {
        for (i, heur) in helpers.iter_mut().enumerate() {
            let id = i + 1;
            let builder = std::thread::Builder::new().stack_size(THREAD_STACK_BYTES);
            let _ = builder.spawn_scoped(scope, move || {
                crate::engine::lower_thread_priority();
                let mut searcher =
                    Searcher::new(id, tt, shared, limits, params, heur, root, game_hist);
                searcher.iterate(root, false);
            });
        }

        let mut main = Searcher::new(0, tt, shared, limits, params, main_heur, root, game_hist);
        let result = main.iterate(root, report);

        while !shared.stop.load(Ordering::Relaxed)
            && (limits.infinite || shared.pondering.load(Ordering::Relaxed))
        {
            std::thread::sleep(Duration::from_millis(1));
        }
        shared.stop.store(true, Ordering::Relaxed);
        result
    });

    result.nodes = shared.nodes.load(Ordering::Relaxed);
    result
}

pub fn search_depth<P: SearchBoard>(pos: &P, depth: i32, hash_mb: usize) -> SearchResult {
    let tt = TranspositionTable::new(hash_mb);
    let shared = SharedState::new();
    let limits = SearchLimits::depth_only(depth);
    let mut heuristics = vec![Heuristics::new()];
    think(pos, &[pos.hash()], &limits, &tt, &shared, Params::default(), &mut heuristics, false)
}
