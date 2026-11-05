//! Chess engine used by `RustChessMove`.
//!
//! Features:
//! * negamax alpha-beta with principal variation search (PVS) and aspiration windows
//! * iterative deepening with a hard time limit and an external stop flag
//! * shared lock-free transposition table (Zobrist hashing, incremental)
//! * Lazy SMP: several threads search the same tree and share the table
//! * quiescence search, check extensions
//! * move ordering: TT move, MVV-LVA, killer moves, history heuristic
//! * pruning: null move, reverse futility, futility, late move pruning,
//!   late move reductions, internal iterative reduction
//! * tapered evaluation (middlegame/endgame) with packed piece-square tables,
//!   bishop pair, pawn structure, passed pawns and rook files
//! * draw detection: repetition inside the search path, 50-move rule and
//!   insufficient material

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "search values are small by construction (ply < MAX_PLY, depth <= MAX_DEPTH, \
              move and node counts and scores fit their targets) and the hot paths need plain `as` casts"
)]
#![allow(
    clippy::indexing_slicing,
    reason = "the hot paths index fixed-size tables and buffers with values that are in range by \
              construction: squares (< 64), roles (< 6), colors (< 2), ranks (< 8), ply (< MAX_PLY, \
              checked before every descent), `hash & mask` for the power-of-two transposition table, \
              and move-list indices produced by iterating the list itself; bounds-checked \
              `get()` calls would only add branches to the innermost loops"
)]

use shakmaty::zobrist::{Zobrist64, ZobristValue};
use shakmaty::attacks::{bishop_attacks, knight_attacks, rook_attacks};
use shakmaty::{Bitboard, Board, Chess, Color, EnPassantMode, Move, Position, Role};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const MAX_PLY: usize = 128;
const MAX_DEPTH: i32 = 64;
const INF: i32 = 32_000;
/// Score of a checkmate at ply 0. A mate at ply `p` scores `MATE - p`.
pub const MATE: i32 = 30_000;
const MATE_BOUND: i32 = MATE - MAX_PLY as i32;
const EP_MODE: EnPassantMode = EnPassantMode::Legal;

// ---------------------------------------------------------------------------
// Score packing and evaluation tables
// ---------------------------------------------------------------------------

/// Packs middlegame and endgame centipawn scores into a single `i32`.
#[inline]
const fn pack_score(mg: i32, eg: i32) -> i32 {
    (eg << 16) + mg
}

/// Extracts the signed middlegame score from a packed `i32`.
#[inline]
const fn mg_value(packed: i32) -> i32 {
    (packed << 16) >> 16
}

/// Extracts the signed endgame score from a packed `i32`.
#[inline]
const fn eg_value(packed: i32) -> i32 {
    (packed + 0x8000) >> 16
}

/// Piece-Square Tables written from White's point of view with rank 8 in the
/// first row (the way chess diagrams are drawn).
#[rustfmt::skip]
const PAWN_PST: [i32; 64] = [
     0,  0,  0,  0,  0,  0,  0,  0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
     5,  5, 10, 25, 25, 10,  5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5, -5,-10,  0,  0,-10, -5,  5,
     5, 10, 10,-20,-20, 10, 10,  5,
     0,  0,  0,  0,  0,  0,  0,  0,
];

#[rustfmt::skip]
const KNIGHT_PST: [i32; 64] = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
];

#[rustfmt::skip]
const BISHOP_PST: [i32; 64] = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
];

#[rustfmt::skip]
const ROOK_PST: [i32; 64] = [
      0,  0,  0,  0,  0,  0,  0,  0,
      5, 10, 10, 10, 10, 10, 10,  5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      0,  0,  0,  5,  5,  0,  0,  0,
];

#[rustfmt::skip]
const QUEEN_PST: [i32; 64] = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
     -5,  0,  5,  5,  5,  5,  0, -5,
      0,  0,  5,  5,  5,  5,  0, -5,
    -10,  5,  5,  5,  5,  5,  0,-10,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
];

#[rustfmt::skip]
const KING_MG_PST: [i32; 64] = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
];

#[rustfmt::skip]
const KING_EG_PST: [i32; 64] = [
    -50,-40,-30,-20,-20,-30,-40,-50,
    -30,-20,-10,  0,  0,-10,-20,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 30, 40, 40, 30,-10,-30,
    -30,-10, 20, 30, 30, 20,-10,-30,
    -30,-30,  0,  0,  0,  0,-30,-30,
    -50,-30,-30,-30,-30,-30,-30,-50,
];

/// Indexed by `role_index` (Pawn, Knight, Bishop, Rook, Queen, King). The king uses
/// `KING_MG_PST` here and `KING_EG_PST` in the endgame; every other piece has one table.
const PST: [&[i32; 64]; 6] =
    [&PAWN_PST, &KNIGHT_PST, &BISHOP_PST, &ROOK_PST, &QUEEN_PST, &KING_MG_PST];

/// Material values in centipawns (middlegame / endgame).
/// Mobility weights per role: (middlegame, endgame centipawns per square, neutral square count).
const MOBILITY: [(i32, i32, i32); 6] = [(0, 0, 0), (4, 4, 4), (5, 5, 5), (2, 4, 6), (1, 2, 9), (0, 0, 0)];
const MG_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 0];
const EG_VALUE: [i32; 6] = [115, 310, 325, 520, 940, 0];

/// Combined packed `(mg, eg)` material + piece-square tables (`[color_idx][role_idx][square]`),
/// precomputed at compile time to eliminate per-square branches and halve table lookups.
const PIECE_SQ: [[[i32; 64]; 6]; 2] = {
    let mut table = [[[0i32; 64]; 6]; 2];
    let mut ci = 0;
    while ci < 2 {
        let mut ri = 0;
        while ri < 6 {
            let mut sq = 0;
            while sq < 64 {
                let idx = if ci == 0 { sq ^ 0b11_1000 } else { sq };
                let mg = MG_VALUE[ri] + PST[ri][idx];
                let eg_pst = if ri == 5 { KING_EG_PST[idx] } else { PST[ri][idx] };
                let eg = EG_VALUE[ri] + eg_pst;
                table[ci][ri][sq] = pack_score(mg, eg);
                sq += 1;
            }
            ri += 1;
        }
        ci += 1;
    }
    table
};

/// Game phase weight of each piece (24 = full material).
const PHASE_WEIGHT: [i32; 6] = [0, 1, 1, 2, 4, 0];
const TOTAL_PHASE: i32 = 24;

/// Packed bonus for a passed pawn, indexed by the rank from the pawn owner's side.
const PASSED_BONUS: [i32; 8] = [
    pack_score(0, 0),
    pack_score(5, 10),
    pack_score(10, 20),
    pack_score(20, 40),
    pack_score(35, 70),
    pack_score(60, 120),
    pack_score(100, 200),
    pack_score(0, 0),
];

const BISHOP_PAIR: i32 = pack_score(30, 45);
const DOUBLED_PAWN: i32 = pack_score(12, 20);
const ISOLATED_PAWN: i32 = pack_score(12, 18);
const ROOK_OPEN_FILE: i32 = pack_score(20, 20);
const ROOK_SEMI_OPEN_FILE: i32 = pack_score(10, 10);
const TEMPO_BONUS: i32 = 10;

const fn file_mask(file: usize) -> u64 {
    0x0101_0101_0101_0101 << file
}

const FILE_MASKS: [u64; 8] = {
    let mut masks = [0u64; 8];
    let mut f = 0;
    while f < 8 {
        masks[f] = file_mask(f);
        f += 1;
    }
    masks
};

/// Late Move Reductions lookup table, initialized once and shared across all searches.
static LMR_TABLE: LazyLock<[[i32; 64]; 64]> = LazyLock::new(|| {
    let mut lmr = [[0i32; 64]; 64];
    for (d, row) in lmr.iter_mut().enumerate().skip(1) {
        for (m, cell) in row.iter_mut().enumerate().skip(1) {
            *cell = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.25) as i32;
        }
    }
    lmr
});

/// Fills every square above each set bit (and the bit itself) towards rank 8.
#[inline]
const fn north_fill(mut b: u64) -> u64 {
    b |= b << 8;
    b |= b << 16;
    b |= b << 32;
    b
}

/// Fills every square below each set bit (and the bit itself) towards rank 1.
#[inline]
const fn south_fill(mut b: u64) -> u64 {
    b |= b >> 8;
    b |= b >> 16;
    b |= b >> 32;
    b
}

/// Shifts every set bit one file towards the h-file (no wrap-around).
#[inline]
const fn shift_east(b: u64) -> u64 {
    (b << 1) & !FILE_MASKS[0]
}

/// Shifts every set bit one file towards the a-file (no wrap-around).
#[inline]
const fn shift_west(b: u64) -> u64 {
    (b >> 1) & !FILE_MASKS[7]
}

#[inline]
const fn role_index(role: Role) -> usize {
    role as usize - 1
}

// ---------------------------------------------------------------------------
// Static evaluation
// ---------------------------------------------------------------------------

/// Evaluation of the board from White's point of view (centipawns), without
/// the side-to-move bonus.
pub fn evaluate_board_white(board: &Board) -> i32 {
    let mut score = 0;
    let mut phase = 0;

    let pawns = Color::ALL.map(|color| u64::from(board.by_piece(Role::Pawn.of(color))));
    // `north[c]`: every square on or above a pawn of color c; `files[c]`: every square on a
    // file that holds a pawn of color c.
    let north = pawns.map(north_fill);
    let files = [north[0] | south_fill(pawns[0]), north[1] | south_fill(pawns[1])];

    for color in Color::ALL {
        let (sign, ci) = match color {
            Color::White => (1, 0),
            Color::Black => (-1, 1),
        };
        let own_pawns = pawns[ci];
        let enemy_pawns = pawns[1 - ci];
        let own = board.by_color(color);
        let mut color_score = 0;

        // Pawns: material + PST per pawn; passed, doubled and isolated pawns are found with
        // whole-bitboard fills, so only the (few) passed pawns need a per-pawn bonus lookup.
        let pawn_pst = &PIECE_SQ[ci][role_index(Role::Pawn)];
        for sq in board.pawns() & own {
            color_score += pawn_pst[sq as usize];
        }
        if own_pawns != 0 {
            let neighbour_files = shift_east(files[ci]) | shift_west(files[ci]);
            let doubled = (own_pawns & (north[ci] << 8)).count_ones() as i32;
            let isolated = (own_pawns & !neighbour_files).count_ones() as i32;
            color_score -= DOUBLED_PAWN * doubled + ISOLATED_PAWN * isolated;

            // A pawn is passed when no enemy pawn stands ahead of it on its own or an
            // adjacent file; `ahead` is every square strictly behind an enemy pawn.
            let ahead =
                if ci == 0 { south_fill(enemy_pawns >> 8) } else { north_fill(enemy_pawns << 8) };
            let blocked = ahead | shift_east(ahead) | shift_west(ahead);
            let mut passed = own_pawns & !blocked;
            while passed != 0 {
                let s = passed.trailing_zeros() as usize;
                passed &= passed - 1;
                let rank = s >> 3;
                let rel_rank = if ci == 0 { rank } else { 7 - rank };
                color_score += PASSED_BONUS[rel_rank];
            }
        }

        // Squares a piece can usefully move to: not occupied by own pieces and not attacked by
        // an enemy pawn.
        let enemy_pawn_attacks = if ci == 0 {
            shift_east(enemy_pawns >> 8) | shift_west(enemy_pawns >> 8)
        } else {
            shift_east(enemy_pawns << 8) | shift_west(enemy_pawns << 8)
        };
        let safe = Bitboard(!(u64::from(own) | enemy_pawn_attacks));
        let occupied = board.occupied();

        // Pawn shield: own pawns directly in front of the king (and one rank further).
        let king = u64::from(board.kings() & own);
        if king != 0 {
            let front1 = if ci == 0 { king << 8 } else { king >> 8 };
            let front2 = if ci == 0 { front1 << 8 } else { front1 >> 8 };
            let shield1 = (front1 | shift_east(front1) | shift_west(front1)) & own_pawns;
            let shield2 = (front2 | shift_east(front2) | shift_west(front2)) & own_pawns;
            color_score += pack_score(12, 0) * shield1.count_ones() as i32
                + pack_score(6, 0) * shield2.count_ones() as i32;
        }

        // Non-pawn pieces
        for role in [Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King] {
            let ri = role_index(role);
            let bb = board.by_role(role) & own;
            let count = bb.count() as i32;
            phase += PHASE_WEIGHT[ri] * count;

            let pst = &PIECE_SQ[ci][ri];
            for sq in bb {
                color_score += pst[sq as usize];
                let attacks = match role {
                    Role::Knight => knight_attacks(sq),
                    Role::Bishop => bishop_attacks(sq, occupied),
                    Role::Rook => rook_attacks(sq, occupied),
                    Role::Queen => bishop_attacks(sq, occupied) | rook_attacks(sq, occupied),
                    _ => continue,
                };
                let moves = (attacks & safe).count() as i32;
                let (mg_w, eg_w, base_moves) = MOBILITY[ri];
                color_score += pack_score(mg_w * (moves - base_moves), eg_w * (moves - base_moves));
            }

            if role == Role::Bishop && count >= 2 {
                color_score += BISHOP_PAIR;
            } else if role == Role::Rook {
                // Rooks on a file without own pawns are on a semi-open or open file; those
                // that also face no enemy pawn get the (larger) open-file bonus instead.
                let semi_or_open = u64::from(bb) & !files[ci];
                if semi_or_open != 0 {
                    let open = semi_or_open & !files[1 - ci];
                    color_score += ROOK_SEMI_OPEN_FILE * semi_or_open.count_ones() as i32
                        + (ROOK_OPEN_FILE - ROOK_SEMI_OPEN_FILE) * open.count_ones() as i32;
                }
            }
        }

        score += sign * color_score;
    }

    let mg = mg_value(score);
    let eg = eg_value(score);
    let phase = phase.min(TOTAL_PHASE);
    (mg * phase + eg * (TOTAL_PHASE - phase)) / TOTAL_PHASE
}

/// Evaluates position relative to side to move
pub fn evaluate_position(pos: &Chess) -> i32 {
    let white_score = evaluate_board_white(pos.board());
    let relative = if pos.turn() == Color::White { white_score } else { -white_score };
    relative + TEMPO_BONUS
}

// ---------------------------------------------------------------------------
// Move encoding and hashing helpers
// ---------------------------------------------------------------------------

/// Compact 16-bit move representation: from | to << 6 | promotion << 12.
/// `0` means "no move" (a1a1 is never legal).
#[inline]
fn encode_move(m: Move) -> u16 {
    let from = m.from().map_or(0, |s| s as u16);
    let to = m.to() as u16;
    let promo = m.promotion().map_or(0, |r| r as u16);
    from | (to << 6) | (promo << 12)
}

#[inline]
fn hash_position(pos: &Chess) -> u64 {
    pos.zobrist_hash::<Zobrist64>(EP_MODE).0
}

#[inline]
fn child_of(pos: &Chess, m: Move) -> Chess {
    let mut child = pos.clone();
    child.play_unchecked(m);
    child
}

#[inline]
fn hash_after(parent: &Chess, parent_hash: u64, m: Move, child: &Chess) -> u64 {
    parent
        .update_zobrist_hash::<Zobrist64>(Zobrist64(parent_hash), m, EP_MODE)
        .map_or_else(|| hash_position(child), |h| h.0)
}

/// True if the side to move has any pawn on its 7th rank (able to promote in 1 ply).
#[inline]
fn has_promotable_pawns(pos: &Chess) -> bool {
    let turn = pos.turn();
    let promo_rank = match turn {
        Color::White => 0x00FF_0000_0000_0000u64,
        Color::Black => 0x0000_0000_0000_FF00u64,
    };
    (u64::from(pos.board().by_piece(Role::Pawn.of(turn))) & promo_rank) != 0
}

// ---------------------------------------------------------------------------
// Transposition table (lock-free, shareable between threads)
// ---------------------------------------------------------------------------

const BOUND_EXACT: u8 = 0;
const BOUND_LOWER: u8 = 1;
const BOUND_UPPER: u8 = 2;

#[derive(Clone, Copy)]
struct TtEntry {
    mv: u16,
    score: i32,
    depth: i32,
    bound: u8,
}

#[repr(C, align(16))]
struct TtSlot {
    /// `hash ^ data`, so that torn reads from concurrent writers are detected.
    key: AtomicU64,
    data: AtomicU64,
}

/// Shared transposition table. Safe to use from many threads at once.
pub struct Tt {
    slots: Box<[TtSlot]>,
    mask: usize,
    age: AtomicU8,
}

impl Tt {
    /// Creates a table of roughly `megabytes` MiB (rounded down to a power of two).
    #[allow(
        clippy::panic,
        reason = "`Layout::array` only fails for sizes beyond `isize::MAX`, which the clamped hash \
                  size can never reach; like the standard collections, there is no way to continue \
                  without the table"
    )]
    pub fn new(megabytes: usize) -> Self {
        let slot_size = std::mem::size_of::<TtSlot>();
        let wanted = ((megabytes.max(1) * 1024 * 1024) / slot_size).max(1024);
        let len = if wanted.is_power_of_two() { wanted } else { wanted.next_power_of_two() / 2 };

        let Ok(layout) = std::alloc::Layout::array::<TtSlot>(len) else {
            panic!("hash table too large");
        };
        #[allow(
            unsafe_code,
            clippy::cast_ptr_alignment,
            reason = "zeroed allocation avoids committing the whole table up front; `layout` is \
                      that of `TtSlot`, so the returned pointer is correctly aligned"
        )]
        // SAFETY: an all-zero `TtSlot` (two zero `AtomicU64`s) is a valid value. The memory comes
        // straight from the zeroing allocator, so the operating system only commits the pages
        // the search actually touches instead of the whole table at start-up.
        let slots = unsafe {
            let ptr = std::alloc::alloc_zeroed(layout).cast::<TtSlot>();
            if ptr.is_null() {
                std::alloc::handle_alloc_error(layout);
            }
            Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len))
        };

        Self { slots, mask: len - 1, age: AtomicU8::new(0) }
    }

    /// Call once at the start of every new search.
    pub fn new_search(&self) {
        self.age.fetch_add(1, Ordering::Relaxed);
    }

    /// Prefetches the cache line for `hash` into L1 cache.
    #[inline]
    #[allow(unsafe_code, reason = "cache prefetch hint, see the SAFETY comment below")]
    fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `hash as usize & self.mask` is always in bounds of `self.slots`,
        // and `_mm_prefetch` is a safe hardware hint even for invalid addresses.
        unsafe {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let ptr = self.slots.as_ptr().add(hash as usize & self.mask).cast::<i8>();
            _mm_prefetch(ptr, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    #[inline]
    fn probe(&self, hash: u64) -> Option<TtEntry> {
        let slot = &self.slots[hash as usize & self.mask];
        let data = slot.data.load(Ordering::Relaxed);
        let key = slot.key.load(Ordering::Relaxed);
        if data == 0 || key ^ data != hash {
            return None;
        }
        Some(TtEntry {
            mv: (data & 0xFFFF) as u16,
            score: i32::from(((data >> 16) & 0xFFFF) as u16 as i16),
            depth: ((data >> 32) & 0xFF) as i32,
            bound: ((data >> 40) & 0x3) as u8,
        })
    }

    #[inline]
    fn store(&self, hash: u64, mv: u16, score: i32, depth: i32, bound: u8) {
        let slot = &self.slots[hash as usize & self.mask];
        let age = self.age.load(Ordering::Relaxed);
        let old_data = slot.data.load(Ordering::Relaxed);
        let mut mv = mv;

        if old_data != 0 {
            let old_key = slot.key.load(Ordering::Relaxed);
            let same_position = old_key ^ old_data == hash;
            let old_age = ((old_data >> 48) & 0x7FFF) as u8;
            let old_depth = ((old_data >> 32) & 0xFF) as i32;

            // Keep a clearly deeper entry of the current search for another position.
            if !same_position && old_age == age && old_depth > depth + 2 {
                return;
            }
            // An existing move for the same position is better than no move.
            if same_position && mv == 0 {
                mv = (old_data & 0xFFFF) as u16;
            }
        }

        let data = u64::from(mv)
            | (u64::from(score as i16 as u16) << 16)
            | ((depth.clamp(0, 255) as u64) << 32)
            | (u64::from(bound & 0x3) << 40)
            | (u64::from(age) << 48)
            | (1u64 << 63); // never zero, even for an all-zero payload

        slot.data.store(data, Ordering::Relaxed);
        slot.key.store(hash ^ data, Ordering::Relaxed);
    }
}

/// Selection-sort step: moves the best-scored move among `i..` to index `i`.
#[inline]
fn pick_best(moves: &mut [Move], scores: &mut [i32], i: usize) {
    let mut best = i;
    for j in i + 1..moves.len() {
        if scores[j] > scores[best] {
            best = j;
        }
    }
    moves.swap(i, best);
    scores.swap(i, best);
}

#[inline]
const fn score_to_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score + ply as i32
    } else if score <= -MATE_BOUND {
        score - ply as i32
    } else {
        score
    }
}

#[inline]
const fn score_from_tt(score: i32, ply: usize) -> i32 {
    if score >= MATE_BOUND {
        score - ply as i32
    } else if score <= -MATE_BOUND {
        score + ply as i32
    } else {
        score
    }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

const SCORE_TT_MOVE: i32 = 1 << 26;
const SCORE_LOSING_CAPTURE: i32 = -(1 << 20);
const SCORE_CAPTURE: i32 = 1 << 22;
const SCORE_KILLER_1: i32 = 1 << 21;
const SCORE_KILLER_2: i32 = (1 << 21) - 1;
const HISTORY_MAX: i32 = 16_384;

/// MVV-LVA ordering score for tactical moves (captures and promotions).
#[inline]
/// Static exchange evaluation: does the capture `m` win at least `threshold` centipawns when
/// both sides keep recapturing on the target square with their least valuable attacker?
fn see_ge(pos: &Chess, m: Move, threshold: i32) -> bool {
    let Move::Normal { role, from, capture: Some(victim), to, promotion: None } = m else {
        return true;
    };
    let board = pos.board();
    let mut swap = MG_VALUE[role_index(victim)] - threshold;
    if swap < 0 {
        return false;
    }
    swap = MG_VALUE[role_index(role)] - swap;
    if swap <= 0 {
        return true;
    }

    let diagonal = u64::from(board.bishops() | board.queens());
    let straight = u64::from(board.rooks() | board.queens());
    let mut occ = u64::from(board.occupied()) ^ (1u64 << from as u32) ^ (1u64 << to as u32);
    let mut attackers = u64::from(
        board.attacks_to(to, Color::White, Bitboard(occ))
            | board.attacks_to(to, Color::Black, Bitboard(occ)),
    );
    let mut stm = pos.turn();
    let mut res = true;

    loop {
        stm = !stm;
        attackers &= occ;
        let stm_attackers = attackers & u64::from(board.by_color(stm));
        if stm_attackers == 0 {
            break;
        }
        res = !res;

        let mut picked = None;
        for r in [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King] {
            let bb = stm_attackers & u64::from(board.by_role(r));
            if bb != 0 {
                picked = Some((r, bb.isolate_lowest_one()));
                break;
            }
        }
        let Some((r, lowest)) = picked else { break };
        if r == Role::King {
            // The king can only recapture if the other side has no attacker left.
            return if attackers & !u64::from(board.by_color(stm)) != 0 { !res } else { res };
        }
        swap = MG_VALUE[role_index(r)] - swap;
        if swap < i32::from(res) {
            break;
        }
        occ ^= lowest;
        if matches!(r, Role::Pawn | Role::Bishop | Role::Queen) {
            attackers |= u64::from(bishop_attacks(to, Bitboard(occ))) & diagonal;
        }
        if matches!(r, Role::Rook | Role::Queen) {
            attackers |= u64::from(rook_attacks(to, Bitboard(occ))) & straight;
        }
    }
    res
}

/// A plain capture of a more valuable piece by a less valuable one is never losing; for the
/// others the exchange is evaluated.
fn losing_capture(pos: &Chess, m: Move) -> bool {
    match m {
        Move::Normal { role, capture: Some(victim), promotion: None, .. } => {
            MG_VALUE[role_index(victim)] < MG_VALUE[role_index(role)] && !see_ge(pos, m, 0)
        }
        _ => false,
    }
}

fn score_tactical(m: Move) -> i32 {
    let victim = m.capture().map_or(0, |r| MG_VALUE[role_index(r)]);
    let promo = m.promotion().map_or(0, |r| MG_VALUE[role_index(r)]);
    let attacker = role_index(m.role()) as i32;
    SCORE_CAPTURE + (victim + promo) * 16 - attacker
}

/// Result of a search.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    /// Score in centipawns from the point of view of the side to move.
    /// Values with absolute value >= `MATE - 128` denote forced mates.
    pub score: i32,
    pub depth: u32,
    pub nodes: u64,
    pub elapsed: Duration,
    pub pv: Vec<Move>,
}

impl SearchResult {
    /// Result for positions that need no search: no legal move (game over) or a single
    /// forced move. `None` when there is a real choice to make.
    pub fn trivial(pos: &Chess) -> Option<Self> {
        let legal = pos.legal_moves();
        (legal.len() <= 1).then(|| {
            let best_move = legal.first().copied();
            Self {
                best_move,
                score: 0,
                depth: 0,
                nodes: 0,
                elapsed: Duration::ZERO,
                pv: best_move.into_iter().collect(),
            }
        })
    }

    /// Mate distance in moves if the score is a forced mate
    /// (positive: side to move mates, negative: side to move gets mated).
    pub const fn mate_in(&self) -> Option<i32> {
        if self.score >= MATE_BOUND {
            Some((MATE - self.score + 1) / 2)
        } else if self.score <= -MATE_BOUND {
            Some(-((MATE + self.score + 1) / 2))
        } else {
            None
        }
    }
}

struct SharedSearch<'a> {
    tt: &'a Tt,
    /// The caller's stop request. The search only reads it.
    stop: &'a AtomicBool,
    /// Set by the main thread when it finishes (or by anyone at the deadline): ends the helpers.
    done: AtomicBool,
    deadline: Instant,
}

struct Searcher<'a> {
    shared: &'a SharedSearch<'a>,
    thread_id: usize,
    nodes: u64,
    stopped: bool,
    killers: [[u16; 2]; MAX_PLY],
    /// history[color][from][to]
    history: Vec<i32>,
    /// Zobrist hashes of the positions on the current search path.
    path: Vec<u64>,
    lmr: &'static [[i32; 64]; 64],
}

impl<'a> Searcher<'a> {
    fn new(shared: &'a SharedSearch<'a>, thread_id: usize) -> Self {
        Self {
            shared,
            thread_id,
            nodes: 0,
            stopped: false,
            killers: [[0; 2]; MAX_PLY],
            history: vec![0; 2 * 64 * 64],
            path: Vec::with_capacity(MAX_PLY + 8),
            lmr: &LMR_TABLE,
        }
    }

    /// Counts a node and, every 2048 nodes, checks the stop conditions.
    /// Returns true once the search has to unwind.
    #[inline]
    fn should_stop(&mut self) -> bool {
        if self.stopped {
            return true;
        }
        self.nodes += 1;
        // Check the clock and stop flags every 2048 nodes.
        if self.nodes.trailing_zeros() >= 11 {
            let shared = self.shared;
            if shared.stop.load(Ordering::Relaxed)
                || shared.done.load(Ordering::Relaxed)
                || Instant::now() >= shared.deadline
            {
                shared.done.store(true, Ordering::Relaxed);
                self.stopped = true;
            }
        }
        self.stopped
    }

    #[inline]
    fn history_index(color: Color, m: Move) -> usize {
        let from = m.from().map_or(0, |s| s as usize);
        (color as usize) * 4096 + from * 64 + m.to() as usize
    }

    fn update_history(&mut self, color: Color, m: Move, bonus: i32) {
        let entry = &mut self.history[Self::history_index(color, m)];
        *entry += bonus - *entry * bonus.abs() / HISTORY_MAX;
    }

    /// Ordering score of a move (higher is searched first).
    #[inline]
    fn score_move(&self, pos: &Chess, m: Move, tt_move: u16, ply: usize) -> i32 {
        let code = encode_move(m);
        if code == tt_move {
            return SCORE_TT_MOVE;
        }
        if m.is_capture() || m.is_promotion() {
            if losing_capture(pos, m) {
                return SCORE_LOSING_CAPTURE;
            }
            return score_tactical(m);
        }
        if ply < MAX_PLY {
            if self.killers[ply][0] == code {
                return SCORE_KILLER_1;
            }
            if self.killers[ply][1] == code {
                return SCORE_KILLER_2;
            }
        }
        self.history[Self::history_index(pos.turn(), m)]
    }

    fn has_non_pawn_material(pos: &Chess) -> bool {
        let board = pos.board();
        let ours = board.by_color(pos.turn());
        let non_pawn = board.knights() | board.bishops() | board.rooks_and_queens();
        (ours & non_pawn).any()
    }

    fn is_repetition(&self, hash: u64, halfmoves: u32) -> bool {
        let n = self.path.len();
        if n < 3 {
            return false;
        }
        let limit = (halfmoves as usize).min(n - 1);
        let mut k = 2;
        while k <= limit {
            if self.path[n - 1 - k] == hash {
                return true;
            }
            k += 2;
        }
        false
    }

    fn qsearch(&mut self, pos: &Chess, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.should_stop() {
            return 0;
        }

        let in_check = pos.is_check();
        let mut best;
        let stand_pat;

        if in_check {
            stand_pat = -INF;
            best = -INF;
        } else {
            stand_pat = evaluate_position(pos);
            if ply >= MAX_PLY - 1 || stand_pat >= beta {
                return stand_pat;
            }
            if stand_pat > alpha {
                alpha = stand_pat;
            }
            best = stand_pat;
        }

        let mut moves;
        let mut scores_buf = [MaybeUninit::<i32>::uninit(); 256];
        let count;

        if in_check {
            moves = pos.legal_moves();
            if moves.is_empty() {
                return -(MATE - ply as i32);
            }
            if ply >= MAX_PLY - 1 {
                return evaluate_position(pos);
            }
            count = moves.len();
            for i in 0..count {
                scores_buf[i].write(self.score_move(pos, moves[i], 0, MAX_PLY));
            }
        } else if has_promotable_pawns(pos) {
            moves = pos.legal_moves();
            let mut c = 0;
            for i in 0..moves.len() {
                let m = moves[i];
                if m.is_capture() || m.is_promotion() {
                    let gain = m.capture().map_or(0, |r| MG_VALUE[role_index(r)])
                        + m.promotion().map_or(0, |r| MG_VALUE[role_index(r)] - MG_VALUE[0]);
                    if stand_pat + gain + 200 < alpha {
                        continue;
                    }
                    moves.swap(c, i);
                    scores_buf[c].write(score_tactical(m));
                    c += 1;
                }
            }
            count = c;
        } else {
            // Fast path: no pawn can promote, so legal captures are all qsearch needs.
            moves = pos.capture_moves();
            let mut c = 0;
            for i in 0..moves.len() {
                let m = moves[i];
                let gain = m.capture().map_or(0, |r| MG_VALUE[role_index(r)]);
                if stand_pat + gain + 200 < alpha {
                    continue;
                }
                moves.swap(c, i);
                scores_buf[c].write(score_tactical(m));
                c += 1;
            }
            count = c;
        }

        #[allow(unsafe_code, reason = "view of the initialized prefix of `scores_buf`")]
        // SAFETY: `scores_buf[0..count]` has been initialized in the branches above.
        let scores =
            unsafe { std::slice::from_raw_parts_mut(scores_buf.as_mut_ptr().cast::<i32>(), count) };

        for i in 0..count {
            pick_best(&mut moves[..count], scores, i);
            let m = moves[i];
            if !in_check {
                // Re-check delta pruning in case `alpha` was raised by a previous capture
                let gain = m.capture().map_or(0, |r| MG_VALUE[role_index(r)])
                    + m.promotion().map_or(0, |r| MG_VALUE[role_index(r)] - MG_VALUE[0]);
                if stand_pat + gain + 200 < alpha || losing_capture(pos, m) {
                    continue;
                }
            }
            let child = child_of(pos, m);
            let score = -self.qsearch(&child, -beta, -alpha, ply + 1);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        best
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "core alpha-beta routine: splitting it would add call overhead and scatter the search state"
    )]
    fn search(
        &mut self,
        pos: &Chess,
        hash: u64,
        mut depth: i32,
        mut alpha: i32,
        mut beta: i32,
        ply: usize,
        allow_null: bool,
    ) -> i32 {
        if self.should_stop() {
            return 0;
        }

        let is_pv = beta - alpha > 1;

        if ply > 0 {
            if self.is_repetition(hash, pos.halfmoves()) || pos.is_insufficient_material() {
                return 0;
            }
            // Mate distance pruning
            alpha = alpha.max(-(MATE - ply as i32));
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }

        if ply >= MAX_PLY - 1 {
            return evaluate_position(pos);
        }

        let in_check = pos.is_check();
        if in_check {
            depth += 1; // check extension
        }

        if depth <= 0 {
            return self.qsearch(pos, alpha, beta, ply);
        }

        // When not in check, 50-move rule is always a draw (0), as stalemate also scores 0.
        if !in_check && pos.halfmoves() >= 100 {
            return 0;
        }

        // Transposition table probe
        let mut tt_move = 0u16;
        if let Some(e) = self.shared.tt.probe(hash) {
            tt_move = e.mv;
            if ply > 0 && !is_pv && e.depth >= depth {
                let s = score_from_tt(e.score, ply);
                match e.bound {
                    BOUND_EXACT => return s,
                    BOUND_LOWER if s >= beta => return s,
                    BOUND_UPPER if s <= alpha => return s,
                    _ => {}
                }
            }
        }

        let static_eval = if in_check { -INF } else { evaluate_position(pos) };

        if !is_pv && !in_check && beta.abs() < MATE_BOUND {
            // Reverse futility pruning (before generating legal moves)
            if depth <= 4 && static_eval - 90 * depth >= beta {
                return static_eval - 90 * depth;
            }

            // Null move pruning (before generating legal moves)
            if allow_null
                && depth >= 3
                && static_eval >= beta
                && Self::has_non_pawn_material(pos)
                && let Ok(null_pos) = pos.clone().swap_turn()
            {
                let mut null_hash = hash ^ Zobrist64::zobrist_for_white_turn().0;
                if let Some(ep) = pos.ep_square(EP_MODE) {
                    null_hash ^= Zobrist64::zobrist_for_en_passant_file(ep.file()).0;
                }
                self.shared.tt.prefetch(null_hash);
                let reduction = 2 + depth / 4;
                self.path.push(null_hash);
                let score = -self.search(
                    &null_pos,
                    null_hash,
                    depth - 1 - reduction,
                    -beta,
                    -beta + 1,
                    ply + 1,
                    false,
                );
                self.path.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    return if score >= MATE_BOUND { beta } else { score };
                }
            }
        }

        let mut moves = pos.legal_moves();
        if moves.is_empty() {
            return if in_check { -(MATE - ply as i32) } else { 0 };
        }
        if in_check && pos.halfmoves() >= 100 {
            return 0;
        }

        // Internal iterative reduction
        if tt_move == 0 && depth >= 5 {
            depth -= 1;
        }

        // The TT move is tried first without scoring anything: most nodes that fail high do
        // so on that move, so the other moves are only scored (lazily, in the loop below) when
        // it did not already end the node. Swapping it to the front is exactly the first
        // selection-sort step the full scoring pass used to perform.
        let n = moves.len();
        let tt_index = if tt_move == 0 {
            None
        } else {
            moves.iter().position(|&m| encode_move(m) == tt_move)
        };
        let base = tt_index.map_or(0, |ti| {
            moves.swap(0, ti);
            1
        });
        // Scores are written without zero-initializing the unused tail of the 256-element buffer
        let mut scores_buf = [MaybeUninit::<i32>::uninit(); 256];
        let mut scores: &mut [i32] = &mut [];

        let orig_alpha = alpha;
        let mut best = -INF;
        let mut best_move = 0u16;
        let mut searched = 0usize;
        let mut quiets_tried = [moves[0]; 32];
        let mut quiet_count = 0usize;
        let color = pos.turn();

        for i in 0..n {
            if i >= base {
                if i == base {
                    for j in base..n {
                        scores_buf[j - base].write(self.score_move(pos, moves[j], tt_move, ply));
                    }
                    #[allow(unsafe_code, reason = "view of the initialized prefix of `scores_buf`")]
                    // SAFETY: `scores_buf[0..n - base]` has just been initialized above.
                    let init = unsafe {
                        std::slice::from_raw_parts_mut(scores_buf.as_mut_ptr().cast::<i32>(), n - base)
                    };
                    scores = init;
                }
                pick_best(&mut moves[base..], scores, i - base);
            }
            let m = moves[i];
            let is_quiet = !m.is_capture() && !m.is_promotion();

            // Evaluate cheap LMP and futility conditions before cloning the board or hashing
            let prune_candidate = !is_pv
                && !in_check
                && is_quiet
                && searched > 0
                && best > -MATE_BOUND
                && depth <= 3
                && (searched as i32 > 6 + 4 * depth * depth
                    || static_eval + 100 + 120 * depth <= alpha);

            // Compute incremental hash and issue TT prefetch before `child_of` and `is_check`
            let early_hash = if prune_candidate {
                None
            } else {
                let h = pos
                    .update_zobrist_hash::<Zobrist64>(Zobrist64(hash), m, EP_MODE)
                    .map(|z| z.0);
                if let Some(h) = h {
                    self.shared.tt.prefetch(h);
                }
                h
            };

            let child = child_of(pos, m);
            let gives_check = child.is_check();

            if prune_candidate && !gives_check {
                continue;
            }

            let child_hash = early_hash.unwrap_or_else(|| {
                let h = hash_after(pos, hash, m, &child);
                self.shared.tt.prefetch(h);
                h
            });

            self.path.push(child_hash);
            let new_depth = depth - 1;

            let score = if searched == 0 {
                -self.search(&child, child_hash, new_depth, -beta, -alpha, ply + 1, true)
            } else {
                let mut reduction = 0;
                if depth >= 3 && is_quiet && !in_check && !gives_check && searched >= 3 {
                    reduction = self.lmr[(depth as usize).min(63)][searched.min(63)];
                    if is_pv {
                        reduction -= 1;
                    }
                    reduction = reduction.clamp(0, new_depth - 1);
                }

                let mut s = -self.search(
                    &child,
                    child_hash,
                    new_depth - reduction,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    true,
                );
                if s > alpha && reduction > 0 {
                    s = -self.search(
                        &child,
                        child_hash,
                        new_depth,
                        -alpha - 1,
                        -alpha,
                        ply + 1,
                        true,
                    );
                }
                if s > alpha && s < beta {
                    s = -self.search(&child, child_hash, new_depth, -beta, -alpha, ply + 1, true);
                }
                s
            };

            self.path.pop();

            if self.stopped {
                return 0;
            }

            searched += 1;

            if score > best {
                best = score;
                best_move = encode_move(m);
                if score > alpha {
                    alpha = score;
                    if alpha >= beta {
                        if is_quiet {
                            let code = best_move;
                            if self.killers[ply][0] != code {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = code;
                            }
                            let bonus = (depth * depth).min(1024);
                            self.update_history(color, m, bonus);
                            for q in &quiets_tried[..quiet_count] {
                                self.update_history(color, *q, -bonus);
                            }
                        }
                        break;
                    }
                }
            }

            if is_quiet && quiet_count < quiets_tried.len() {
                quiets_tried[quiet_count] = m;
                quiet_count += 1;
            }
        }

        let bound = if best >= beta {
            BOUND_LOWER
        } else if best > orig_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        self.shared.tt.store(hash, best_move, score_to_tt(best, ply), depth, bound);

        best
    }

    /// Iterative deepening at the root with aspiration windows.
    /// Returns the best move found, its score and the last fully searched depth.
    #[allow(
        clippy::too_many_lines,
        reason = "root iterative deepening with aspiration window loop is clearer in one place"
    )]
    fn iterate(
        &mut self,
        root: &Chess,
        root_hash: u64,
        max_depth: i32,
    ) -> (Option<Move>, i32, i32) {
        let legal = root.legal_moves();
        if legal.is_empty() {
            return (None, 0, 0);
        }

        let mut root_moves: Vec<(Move, i32)> =
            legal.iter().map(|&m| (m, self.score_move(root, m, 0, MAX_PLY))).collect();
        root_moves.sort_by_key(|&(_, s)| -s);

        let mut best_move = root_moves[0].0;
        let mut best_score: i32 = 0;
        let mut completed_depth = 0;

        self.path.clear();
        self.path.push(root_hash);

        for depth in 1..=max_depth {
            // Lazy SMP: helper threads skip some depths so they diverge from the main one.
            if self.thread_id > 0 && depth > 1 && (depth as usize + self.thread_id).is_multiple_of(3)
            {
                continue;
            }

            let mut delta = 25;
            let (mut alpha, mut beta) = if depth >= 5 && best_score.abs() < MATE_BOUND {
                ((best_score - delta).max(-INF), (best_score + delta).min(INF))
            } else {
                (-INF, INF)
            };

            let mut finished = true;

            loop {
                let mut cur_alpha = alpha;
                let mut window_best = -INF;
                let mut iter_best: Option<(usize, i32)> = None;

                for (idx, root_move) in root_moves.iter().enumerate() {
                    let m = root_move.0;
                    let child = child_of(root, m);
                    let child_hash = hash_after(root, root_hash, m, &child);
                    self.shared.tt.prefetch(child_hash);

                    self.path.push(child_hash);
                    let score = if idx == 0 {
                        -self.search(&child, child_hash, depth - 1, -beta, -cur_alpha, 1, true)
                    } else {
                        let mut s = -self.search(
                            &child,
                            child_hash,
                            depth - 1,
                            -cur_alpha - 1,
                            -cur_alpha,
                            1,
                            true,
                        );
                        if s > cur_alpha && s < beta && !self.stopped {
                            s = -self.search(
                                &child,
                                child_hash,
                                depth - 1,
                                -beta,
                                -cur_alpha,
                                1,
                                true,
                            );
                        }
                        s
                    };
                    self.path.pop();

                    if self.stopped {
                        finished = false;
                        break;
                    }

                    if score > window_best {
                        window_best = score;
                    }
                    if score > cur_alpha {
                        cur_alpha = score;
                        iter_best = Some((idx, score));
                        if cur_alpha >= beta {
                            break;
                        }
                    }
                }

                if let Some((idx, score)) = iter_best {
                    // A move that beat the previous best inside an interrupted iteration
                    // is still trustworthy (the previous best was searched first).
                    best_move = root_moves[idx].0;
                    best_score = score;
                    if idx > 0 {
                        root_moves[0..=idx].rotate_right(1);
                    }
                }

                if !finished {
                    break;
                }

                if window_best <= alpha {
                    beta = i32::midpoint(alpha, beta);
                    alpha = (window_best - delta).max(-INF);
                    delta *= 2;
                } else if window_best >= beta {
                    beta = (window_best + delta).min(INF);
                    delta *= 2;
                } else {
                    completed_depth = depth;
                    break;
                }

                if delta > 500 {
                    alpha = -INF;
                    beta = INF;
                }
            }

            if !finished {
                break;
            }

            // Early exit when a forced mate (for either side) is fully resolved
            if best_score.abs() >= MATE_BOUND && depth >= MATE - best_score.abs() {
                break;
            }
            if root_moves.len() == 1 && depth >= 4 {
                break;
            }
        }

        (Some(best_move), best_score, completed_depth)
    }
}

// ---------------------------------------------------------------------------
// Public engine interface
// ---------------------------------------------------------------------------

pub struct ChessEngine {
    max_think_time: Duration,
    tt: Arc<Tt>,
    threads: usize,
}

/// Default transposition table size in MiB.
pub const DEFAULT_TT_MB: usize = 64;

/// Number of search threads to use by default (leaves one core to the UI).
pub fn default_thread_count() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get).saturating_sub(1).clamp(1, 8)
}

impl ChessEngine {
    pub fn with_options(max_think_time: Duration, tt: Arc<Tt>, threads: usize) -> Self {
        Self { max_think_time, tt, threads: threads.max(1) }
    }

    /// Full search. The search ends when the time limit is reached, when
    /// `stop` becomes true, or when the result is certain.
    pub fn search(&self, pos: &Chess, stop: &AtomicBool) -> SearchResult {
        if let Some(result) = SearchResult::trivial(pos) {
            return result;
        }

        let start = Instant::now();
        self.tt.new_search();
        let shared = SharedSearch {
            tt: &self.tt,
            stop,
            done: AtomicBool::new(false),
            deadline: start + self.max_think_time,
        };
        let root_hash = hash_position(pos);

        // Thread 0 is the main one: when it finishes, the helpers are told to stop too.
        #[allow(
            clippy::expect_used,
            reason = "failing to spawn or join a search thread is unrecoverable"
        )]
        let results = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..self.threads)
                .map(|id| {
                    let shared = &shared;
                    std::thread::Builder::new()
                        .name(format!("engine-{id}"))
                        .stack_size(8 * 1024 * 1024)
                        .spawn_scoped(scope, move || {
                            let mut searcher = Searcher::new(shared, id);
                            let found = searcher.iterate(pos, root_hash, MAX_DEPTH);
                            if id == 0 {
                                shared.done.store(true, Ordering::Relaxed);
                            }
                            (found, searcher.nodes)
                        })
                        .expect("failed to spawn engine thread")
                })
                .collect();

            handles
                .into_iter()
                .map(|h| h.join().expect("engine thread panicked"))
                .collect::<Vec<_>>()
        });

        let ((best_move, score, depth), _) = results[0];
        let nodes = results.iter().map(|&(_, n)| n).sum();
        let best_move = best_move.or_else(|| pos.legal_moves().first().copied());
        let pv = best_move.map(|m| extract_pv(&self.tt, pos, m, root_hash)).unwrap_or_default();

        SearchResult {
            best_move,
            score,
            depth: depth.max(0) as u32,
            nodes,
            elapsed: start.elapsed(),
            pv,
        }
    }
}

/// Follows the transposition table to reconstruct the principal variation.
fn extract_pv(tt: &Tt, root: &Chess, first: Move, root_hash: u64) -> Vec<Move> {
    let mut pv = vec![first];
    let mut pos = root.clone();
    let mut hash = root_hash;
    let mut seen = vec![hash];
    let mut m = first;

    for _ in 0..24 {
        let child = child_of(&pos, m);
        hash = hash_after(&pos, hash, m, &child);
        if seen.contains(&hash) {
            break;
        }
        seen.push(hash);
        pos = child;

        let Some(entry) = tt.probe(hash) else { break };
        if entry.mv == 0 {
            break;
        }
        let Some(next) = pos.legal_moves().iter().copied().find(|&cand| encode_move(cand) == entry.mv)
        else {
            break;
        };
        pv.push(next);
        m = next;
    }

    pv
}

/// Parses a FEN into a position (shared by the tests of every module).
#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test helper: an invalid FEN is a bug in the test")]
pub fn position(fen: &str) -> Chess {
    use shakmaty::{CastlingMode, fen::Fen};
    fen.parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    reason = "tests are expected to panic on failure"
)]
mod tests {
    use super::*;
    use shakmaty::uci::UciMove;

    impl ChessEngine {
        fn search_best_move(&self, pos: &Chess) -> Option<Move> {
            self.search(pos, &AtomicBool::new(false)).best_move
        }
    }

    fn engine_ms(ms: u64) -> ChessEngine {
        ChessEngine::with_options(Duration::from_millis(ms), Arc::new(Tt::new(16)), 2)
    }

    fn uci(m: Move) -> String {
        UciMove::from_standard(m).to_string()
    }

    #[test]
    fn test_engine_finds_move() {
        let chess = Chess::default();
        let engine = engine_ms(1000);
        let best_move = engine.search_best_move(&chess);
        assert!(best_move.is_some());
    }

    #[test]
    fn test_no_move_when_checkmated_or_stalemated() {
        let mated = position("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1");
        let stalemate = position("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
        let engine = engine_ms(100);
        assert!(engine.search_best_move(&mated).is_none());
        assert!(engine.search_best_move(&stalemate).is_none());
    }

    #[test]
    fn test_evaluation_is_color_symmetric() {
        // Guards against the flipped piece-square table bug: a position and its
        // color-mirrored twin must have exactly opposite white-relative scores.
        for fen in [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "8/5pk1/6p1/3P4/8/6P1/5PK1/8 w - - 0 1",
            "4k3/8/8/3p4/4P3/8/2P5/4K3 w - - 0 1",
        ] {
            let pos = position(fen);
            let board = pos.board().clone();
            let mirrored = board.clone().into_mirrored();
            assert_eq!(
                evaluate_board_white(&board),
                -evaluate_board_white(&mirrored),
                "asymmetric evaluation for {fen}"
            );
        }
        let start = Chess::default();
        assert_eq!(evaluate_board_white(start.board()), 0);
    }

    #[test]
    fn test_evaluation_prefers_advanced_pawns() {
        // A white pawn on e4 must be better than on e2 (the original tables were flipped).
        let advanced = position("4k3/8/8/8/4P3/8/8/4K3 w - - 0 1");
        let home = position("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
        assert!(evaluate_position(&advanced) > evaluate_position(&home));
    }

    #[test]
    fn test_incremental_zobrist_matches_full_hash() {
        let mut pos = Chess::default();
        let mut hash = hash_position(&pos);
        // deterministic pseudo-random playout
        let mut seed = 0x1234_5678_9abc_def0u64;
        for _ in 0..300 {
            let moves = pos.legal_moves();
            if moves.is_empty() {
                break;
            }
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let m = moves[(seed >> 33) as usize % moves.len()];
            let mut child = pos.clone();
            child.play_unchecked(m);
            hash = hash_after(&pos, hash, m, &child);
            assert_eq!(hash, hash_position(&child), "hash mismatch after {m}");
            pos = child;
        }
    }

    #[test]
    fn test_null_move_hash_matches_full_hash() {
        let pos = position("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3");
        let hash = hash_position(&pos);
        let null_pos = pos.clone().swap_turn().unwrap();
        let mut null_hash = hash ^ Zobrist64::zobrist_for_white_turn().0;
        if let Some(ep) = pos.ep_square(EP_MODE) {
            null_hash ^= Zobrist64::zobrist_for_en_passant_file(ep.file()).0;
        }
        assert_eq!(null_hash, hash_position(&null_pos));
    }

    #[test]
    fn test_tt_roundtrip_and_mate_scores() {
        let tt = Tt::new(1);
        tt.store(0xdead_beef_cafe_f00d, 1234, -77, 9, BOUND_LOWER);
        let e = tt.probe(0xdead_beef_cafe_f00d).unwrap();
        assert_eq!((e.mv, e.score, e.depth, e.bound), (1234, -77, 9, BOUND_LOWER));
        assert!(tt.probe(0x1111_2222_3333_4444).is_none());

        assert_eq!(score_from_tt(score_to_tt(MATE - 5, 3), 3), MATE - 5);
        assert_eq!(score_from_tt(score_to_tt(-MATE + 5, 3), 3), -MATE + 5);
    }

    #[test]
    fn test_finds_mate_in_one() {
        let pos = position("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1");
        let engine = engine_ms(1000);
        let result = engine.search(&pos, &AtomicBool::new(false));
        assert_eq!(uci(result.best_move.unwrap()), "a1a8");
        assert_eq!(result.mate_in(), Some(1));
    }

    #[test]
    fn test_finds_mate_in_two() {
        // Verified with an independent brute-force solver: forced mate in 2.
        let pos = position("2k4K/8/8/8/8/8/Q2R4/8 w - - 0 1");
        let engine = engine_ms(3000);
        let result = engine.search(&pos, &AtomicBool::new(false));
        assert_eq!(result.mate_in(), Some(2), "unexpected result: {result:?}");
    }

    #[test]
    fn test_captures_hanging_queen() {
        let pos = position("rnb1kbnr/pppp1ppp/8/4p3/4P2q/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 1");
        let engine = engine_ms(500);
        let best = engine.search_best_move(&pos).unwrap();
        assert_eq!(uci(best), "f3h4");
    }

    #[test]
    fn test_saves_attacked_queen() {
        // The black queen on d4 is attacked by the e3 pawn.
        let pos = position("rnb1kbnr/pppppppp/8/8/3q4/4P3/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
        let engine = engine_ms(500);
        let best = engine.search_best_move(&pos).unwrap();
        assert_eq!(uci(best).get(0..2), Some("d4"));
    }

    #[test]
    fn test_qsearch_capture_generation_matches_full_move_generation() {
        // (fen, a pawn of the side to move stands on its 7th rank)
        let cases = [
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", false),
            ("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3", false),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", false),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", true),
            ("r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", true),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", true),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", false),
        ];
        for (fen, promotable) in cases {
            let pos = position(fen);
            assert_eq!(has_promotable_pawns(&pos), promotable, "{fen}");

            let mut fast: Vec<Move> = pos.capture_moves().into_iter().collect();
            let mut full: Vec<Move> =
                pos.legal_moves().into_iter().filter(|m| m.is_capture()).collect();
            fast.sort_by_key(|&m| encode_move(m));
            full.sort_by_key(|&m| encode_move(m));
            assert_eq!(fast, full, "captures differ for {fen}");
        }
    }

    #[test]
    fn test_stop_flag_interrupts_search() {
        let pos = Chess::default();
        let engine = ChessEngine::with_options(Duration::from_secs(60), Arc::new(Tt::new(16)), 2);
        let stop = AtomicBool::new(true);
        let start = Instant::now();
        let result = engine.search(&pos, &stop);
        assert!(result.best_move.is_some());
        assert!(start.elapsed() < Duration::from_secs(5));
    }
}