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

use arrayvec::ArrayVec;
use shakmaty::attacks::{bishop_attacks, knight_attacks, rook_attacks};
use shakmaty::zobrist::{Zobrist64, ZobristValue};
use shakmaty::{
    Bitboard, Board, Chess, Color, EnPassantMode, Move, MoveList, Position, Role, Square,
};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const MAX_PLY: usize = 128;
const MAX_PLY_I32: i32 = 128;
const MAX_DEPTH: i32 = 64;
const INF: i32 = 32_000;

/// Score of a checkmate at ply 0. A mate at ply `p` scores `MATE - p`.
pub const MATE: i32 = 30_000;
const MATE_BOUND: i32 = MATE - MAX_PLY_I32;

const EP_MODE: EnPassantMode = EnPassantMode::Legal;

// ---------------------------------------------------------------------------
// Conversion helpers
// ---------------------------------------------------------------------------

/// Converts a small count or index to `i32`, saturating. Every value converted in this module
/// (plies, piece counts, move counts) is far below `i32::MAX`, so saturation is never reached.
#[inline]
fn sat_i32<T: TryInto<i32>>(value: T) -> i32 {
    value.try_into().unwrap_or(i32::MAX)
}

/// Converts a non-negative `i32` (a depth) to an index; negative values map to 0.
#[inline]
fn to_index(value: i32) -> usize {
    usize::try_from(value).unwrap_or_default()
}

#[inline]
fn bits_i32(bits: u64) -> i32 {
    sat_i32(bits.count_ones())
}

#[inline]
fn bb_count_i32(bb: Bitboard) -> i32 {
    sat_i32(bb.count())
}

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

#[inline]
const fn mg_role_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 100,
        Role::Knight => 320,
        Role::Bishop => 330,
        Role::Rook => 500,
        Role::Queen => 900,
        Role::King => 0,
    }
}

#[inline]
const fn eg_role_value(role: Role) -> i32 {
    match role {
        Role::Pawn => 115,
        Role::Knight => 310,
        Role::Bishop => 325,
        Role::Rook => 520,
        Role::Queen => 940,
        Role::King => 0,
    }
}

/// Mobility weights per role: (middlegame, endgame centipawns per square, neutral square count).
#[inline]
const fn mobility_weights(role: Role) -> (i32, i32, i32) {
    match role {
        Role::Pawn | Role::King => (0, 0, 0),
        Role::Knight => (4, 4, 4),
        Role::Bishop => (5, 5, 5),
        Role::Rook => (2, 4, 6),
        Role::Queen => (1, 2, 9),
    }
}

/// Game phase weight of each piece (24 = full material).
#[inline]
const fn phase_weight(role: Role) -> i32 {
    match role {
        Role::Pawn | Role::King => 0,
        Role::Knight | Role::Bishop => 1,
        Role::Rook => 2,
        Role::Queen => 4,
    }
}

const TOTAL_PHASE: i32 = 24;

/// Material + piece-square values packed as `(mg, eg)`, indexed `[role][square]` per colour.
struct PieceSquare {
    white: [[i32; 64]; 6],
    black: [[i32; 64]; 6],
}

static PIECE_SQ: LazyLock<PieceSquare> = LazyLock::new(PieceSquare::build);

/// Reorders a table written with rank 8 first (as in a diagram) so that index 0 is a1 for White.
/// Black reads the diagram as written, which is the mirrored view.
fn oriented(table: &[i32; 64], color: Color) -> [i32; 64] {
    let mut out = *table;
    if color == Color::White {
        for (dst, row) in
            out.as_chunks_mut::<8>().0.iter_mut().zip(table.as_chunks::<8>().0.iter().rev())
        {
            *dst = *row;
        }
    }
    out
}

impl PieceSquare {
    fn build() -> Self {
        Self { white: Self::build_color(Color::White), black: Self::build_color(Color::Black) }
    }

    fn build_color(color: Color) -> [[i32; 64]; 6] {
        let tables: [(Role, &[i32; 64], &[i32; 64]); 6] = [
            (Role::Pawn, &PAWN_PST, &PAWN_PST),
            (Role::Knight, &KNIGHT_PST, &KNIGHT_PST),
            (Role::Bishop, &BISHOP_PST, &BISHOP_PST),
            (Role::Rook, &ROOK_PST, &ROOK_PST),
            (Role::Queen, &QUEEN_PST, &QUEEN_PST),
            (Role::King, &KING_MG_PST, &KING_EG_PST),
        ];
        tables.map(|(role, mg, eg)| Self::build_role(color, role, mg, eg))
    }

    fn build_role(
        color: Color,
        role: Role,
        mg_table: &[i32; 64],
        eg_table: &[i32; 64],
    ) -> [i32; 64] {
        let (mg_base, eg_base) = (mg_role_value(role), eg_role_value(role));
        let (mg_table, eg_table) = (oriented(mg_table, color), oriented(eg_table, color));
        let mut out = [0; 64];
        for ((slot, &mg), &eg) in out.iter_mut().zip(&mg_table).zip(&eg_table) {
            *slot = pack_score(mg_base + mg, eg_base + eg);
        }
        out
    }

    /// Table of `role` for `color`; constant indices, so no bounds checks at run time.
    const fn table(&self, color: Color, role: Role) -> &[i32; 64] {
        let by_role = match color {
            Color::White => &self.white,
            Color::Black => &self.black,
        };
        match role {
            Role::Pawn => &by_role[0],
            Role::Knight => &by_role[1],
            Role::Bishop => &by_role[2],
            Role::Rook => &by_role[3],
            Role::Queen => &by_role[4],
            Role::King => &by_role[5],
        }
    }
}

#[inline]
fn pst_score(table: &[i32; 64], sq: Square) -> i32 {
    table.get(usize::from(sq)).copied().unwrap_or_default()
}

/// Packed bonus for a passed pawn, indexed by the rank from the pawn owner's side.
#[inline]
const fn passed_bonus(rel_rank: u32) -> i32 {
    match rel_rank {
        1 => pack_score(5, 10),
        2 => pack_score(10, 20),
        3 => pack_score(20, 40),
        4 => pack_score(35, 70),
        5 => pack_score(60, 120),
        6 => pack_score(100, 200),
        _ => pack_score(0, 0),
    }
}

const BISHOP_PAIR: i32 = pack_score(30, 45);
const DOUBLED_PAWN: i32 = pack_score(12, 20);
const ISOLATED_PAWN: i32 = pack_score(12, 18);
const ROOK_OPEN_FILE: i32 = pack_score(20, 20);
const ROOK_SEMI_OPEN_FILE: i32 = pack_score(10, 10);
const TEMPO_BONUS: i32 = 10;

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = 0x8080_8080_8080_8080;

/// Late Move Reductions lookup table, initialized once and shared across all searches.
static LMR_TABLE: LazyLock<[[i32; 64]; 64]> = LazyLock::new(|| {
    let mut lmr = [[0i32; 64]; 64];
    for (d, row) in (0u8..).zip(lmr.iter_mut()).skip(1) {
        let d_ln = f64::from(d).ln();
        for (m, cell) in (0u8..).zip(row.iter_mut()).skip(1) {
            let val = 0.75 + d_ln * f64::from(m).ln() / 2.25;
            let mut r = 0i32;
            while r < 63 && f64::from(r + 1) <= val {
                r += 1;
            }
            *cell = r;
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
    (b << 1) & !FILE_A
}

/// Shifts every set bit one file towards the a-file (no wrap-around).
#[inline]
const fn shift_west(b: u64) -> u64 {
    (b >> 1) & !FILE_H
}

#[inline]
const fn role_order(role: Role) -> i32 {
    match role {
        Role::Pawn => 0,
        Role::Knight => 1,
        Role::Bishop => 2,
        Role::Rook => 3,
        Role::Queen => 4,
        Role::King => 5,
    }
}

// ---------------------------------------------------------------------------
// Static evaluation
// ---------------------------------------------------------------------------

/// Pawn structure of one side, seen from that side.
struct SideFiles {
    own_pawns: u64,
    enemy_pawns: u64,
    /// Every square north of (and including) an own pawn.
    own_north: u64,
    own_files: u64,
    enemy_files: u64,
}

struct PawnFiles {
    white: SideFiles,
    black: SideFiles,
}

impl PawnFiles {
    fn new(board: &Board) -> Self {
        let white_pawns = u64::from(board.by_piece(Role::Pawn.of(Color::White)));
        let black_pawns = u64::from(board.by_piece(Role::Pawn.of(Color::Black)));
        let white_north = north_fill(white_pawns);
        let black_north = north_fill(black_pawns);
        let white_files = white_north | south_fill(white_pawns);
        let black_files = black_north | south_fill(black_pawns);
        Self {
            white: SideFiles {
                own_pawns: white_pawns,
                enemy_pawns: black_pawns,
                own_north: white_north,
                own_files: white_files,
                enemy_files: black_files,
            },
            black: SideFiles {
                own_pawns: black_pawns,
                enemy_pawns: white_pawns,
                own_north: black_north,
                own_files: black_files,
                enemy_files: white_files,
            },
        }
    }

    const fn side(&self, color: Color) -> &SideFiles {
        match color {
            Color::White => &self.white,
            Color::Black => &self.black,
        }
    }
}

/// Pawn placement, doubled/isolated penalties and passed-pawn bonuses for one side.
fn evaluate_pawns_for_color(
    board: &Board,
    color: Color,
    side: &SideFiles,
    tables: &PieceSquare,
) -> i32 {
    let SideFiles { own_pawns, enemy_pawns, own_north, own_files, .. } = *side;
    let pawn_pst = tables.table(color, Role::Pawn);
    let mut color_score: i32 =
        (board.pawns() & board.by_color(color)).into_iter().map(|sq| pst_score(pawn_pst, sq)).sum();

    if own_pawns != 0 {
        let neighbour_files = shift_east(own_files) | shift_west(own_files);
        let doubled = bits_i32(own_pawns & (own_north << 8));
        let isolated = bits_i32(own_pawns & !neighbour_files);
        color_score -= DOUBLED_PAWN * doubled + ISOLATED_PAWN * isolated;

        let ahead = match color {
            Color::White => south_fill(enemy_pawns >> 8),
            Color::Black => north_fill(enemy_pawns << 8),
        };
        let blocked = ahead | shift_east(ahead) | shift_west(ahead);
        let mut passed = own_pawns & !blocked;
        while passed != 0 {
            let rank = passed.trailing_zeros() >> 3;
            passed &= passed - 1;
            let rel_rank = match color {
                Color::White => rank,
                Color::Black => 7u32.saturating_sub(rank),
            };
            color_score += passed_bonus(rel_rank);
        }
    }

    color_score
}

/// Pawn shield in front of the king (packed score).
fn king_shield(color: Color, king: u64, own_pawns: u64) -> i32 {
    let (front1, front2) = match color {
        Color::White => (king << 8, king << 16),
        Color::Black => (king >> 8, king >> 16),
    };
    let shield1 = (front1 | shift_east(front1) | shift_west(front1)) & own_pawns;
    let shield2 = (front2 | shift_east(front2) | shift_west(front2)) & own_pawns;
    pack_score(12, 0) * bits_i32(shield1) + pack_score(6, 0) * bits_i32(shield2)
}

/// Pieces other than pawns for one side: placement, mobility, bishop pair, rook files and the
/// king shield. Returns the packed score and the side's share of the game phase.
fn evaluate_pieces_for_color(
    board: &Board,
    color: Color,
    side: &SideFiles,
    tables: &PieceSquare,
) -> (i32, i32) {
    let own = board.by_color(color);
    let mut color_score = 0;
    let mut phase = 0;

    let shifted_pawns = match color {
        Color::White => side.enemy_pawns >> 8,
        Color::Black => side.enemy_pawns << 8,
    };
    let enemy_pawn_attacks = shift_east(shifted_pawns) | shift_west(shifted_pawns);
    let safe = Bitboard(!(u64::from(own) | enemy_pawn_attacks));
    let occupied = board.occupied();

    let king = u64::from(board.kings() & own);
    if king != 0 {
        color_score += king_shield(color, king, side.own_pawns);
    }

    for role in [Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King] {
        let bb = board.by_role(role) & own;
        let count = bb_count_i32(bb);
        phase += phase_weight(role) * count;
        let pst = tables.table(color, role);
        let (mg_w, eg_w, base_moves) = mobility_weights(role);

        for sq in bb {
            color_score += pst_score(pst, sq);
            let attacks = match role {
                Role::Knight => knight_attacks(sq),
                Role::Bishop => bishop_attacks(sq, occupied),
                Role::Rook => rook_attacks(sq, occupied),
                Role::Queen => bishop_attacks(sq, occupied) | rook_attacks(sq, occupied),
                Role::Pawn | Role::King => continue,
            };
            let moves = bb_count_i32(attacks & safe);
            color_score += pack_score(mg_w * (moves - base_moves), eg_w * (moves - base_moves));
        }

        if role == Role::Bishop && count >= 2 {
            color_score += BISHOP_PAIR;
        } else if role == Role::Rook {
            let semi_or_open = u64::from(bb) & !side.own_files;
            if semi_or_open != 0 {
                let open = semi_or_open & !side.enemy_files;
                color_score += ROOK_SEMI_OPEN_FILE * bits_i32(semi_or_open)
                    + (ROOK_OPEN_FILE - ROOK_SEMI_OPEN_FILE) * bits_i32(open);
            }
        }
    }

    (color_score, phase)
}

/// Evaluation of the board from White's point of view (centipawns), without
/// the side-to-move bonus.
pub fn evaluate_board_white(board: &Board) -> i32 {
    let files = PawnFiles::new(board);
    // Dereference the `LazyLock` once per evaluation instead of once per colour and function.
    let tables = &*PIECE_SQ;
    let mut score = 0;
    let mut phase = 0;

    for color in Color::ALL {
        let sign = if color == Color::White { 1 } else { -1 };
        let side = files.side(color);
        let (piece_score, color_phase) = evaluate_pieces_for_color(board, color, side, tables);
        phase += color_phase;
        score += sign * (evaluate_pawns_for_color(board, color, side, tables) + piece_score);
    }

    let mg = mg_value(score);
    let eg = eg_value(score);
    let clamped_phase = phase.min(TOTAL_PHASE);
    (mg * clamped_phase + eg * (TOTAL_PHASE - clamped_phase)) / TOTAL_PHASE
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
    let from = m.from().map_or(0u16, u16::from);
    let to = u16::from(m.to());
    let promo = m.promotion().map_or(0u16, |r| match r {
        Role::Pawn => 1,
        Role::Knight => 2,
        Role::Bishop => 3,
        Role::Rook => 4,
        Role::Queen => 5,
        Role::King => 6,
    });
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
    mask: u64,
    age: AtomicU8,
}

impl Tt {
    /// Creates a table of roughly `megabytes` MiB (rounded down to a power of two).
    pub fn new(megabytes: usize) -> Self {
        let slot_size = std::mem::size_of::<TtSlot>();
        let wanted = ((megabytes.max(1) * 1024 * 1024) / slot_size).max(1024);
        let len = if wanted.is_power_of_two() { wanted } else { wanted.next_power_of_two() / 2 };
        Self {
            slots: Self::zeroed_slots(len),
            mask: u64::try_from(len - 1).unwrap_or(u64::MAX),
            age: AtomicU8::new(0),
        }
    }

    /// Allocates `len` zeroed slots. The zeroing allocator hands out lazily committed pages, so the
    /// operating system only commits the memory the search actually touches instead of the whole
    /// table at start-up (an iterator-built table would write every byte of it up front).
    #[allow(
        unsafe_code,
        reason = "zeroed allocation: `Box::new_zeroed_slice` has no safe `assume_init`"
    )]
    fn zeroed_slots(len: usize) -> Box<[TtSlot]> {
        // SAFETY: an all-zero `TtSlot` (two zero `AtomicU64`s) is a valid value.
        unsafe { Box::<[TtSlot]>::new_zeroed_slice(len).assume_init() }
    }

    /// Call once at the start of every new search.
    pub fn new_search(&self) {
        self.age.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn slot(&self, hash: u64) -> Option<&TtSlot> {
        self.slots.get(usize::try_from(hash & self.mask).ok()?)
    }

    /// Prefetches the cache line for `hash` into L1 cache.
    #[inline]
    #[allow(unsafe_code, reason = "the prefetch intrinsic is an unsafe function")]
    fn prefetch(&self, hash: u64) {
        #[cfg(target_arch = "x86_64")]
        if let Some(slot) = self.slot(hash) {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            // SAFETY: the pointer comes from a live reference and a prefetch never dereferences
            // it architecturally (it cannot fault and has no observable effect).
            unsafe { _mm_prefetch::<_MM_HINT_T0>(std::ptr::from_ref(slot).cast::<i8>()) };
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = hash;
    }

    /// Slot layout (little-endian bytes of `data`): move (2), score (2), depth, bound, age and a
    /// marker byte that keeps the word non-zero.
    #[inline]
    fn probe(&self, hash: u64) -> Option<TtEntry> {
        let slot = self.slot(hash)?;
        let data = slot.data.load(Ordering::Relaxed);
        let key = slot.key.load(Ordering::Relaxed);
        if data == 0 || key ^ data != hash {
            return None;
        }
        let [mv_lo, mv_hi, score_lo, score_hi, depth, bound, _age, _marker] = data.to_le_bytes();
        Some(TtEntry {
            mv: u16::from_le_bytes([mv_lo, mv_hi]),
            score: i32::from(i16::from_le_bytes([score_lo, score_hi])),
            depth: i32::from(depth),
            bound: bound & 0x3,
        })
    }

    #[inline]
    fn store(&self, hash: u64, mv: u16, score: i32, depth: i32, bound: u8) {
        let Some(slot) = self.slot(hash) else {
            return;
        };
        let age = self.age.load(Ordering::Relaxed);
        let old_data = slot.data.load(Ordering::Relaxed);
        let mut mv = mv;

        if old_data != 0 {
            let [old_mv_lo, old_mv_hi, _, _, old_depth, _, old_age, _] = old_data.to_le_bytes();
            let same_position = slot.key.load(Ordering::Relaxed) ^ old_data == hash;
            // Keep a clearly deeper entry of the current search for another position.
            if !same_position && old_age == age && i32::from(old_depth) > depth + 2 {
                return;
            }
            // An existing move for the same position is better than no move.
            if same_position && mv == 0 {
                mv = u16::from_le_bytes([old_mv_lo, old_mv_hi]);
            }
        }

        let [mv_lo, mv_hi] = mv.to_le_bytes();
        let clamped = score.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
        let [score_lo, score_hi] = i16::try_from(clamped).unwrap_or_default().to_le_bytes();
        let depth = u8::try_from(depth.clamp(0, 255)).unwrap_or(u8::MAX);
        let data =
            u64::from_le_bytes([mv_lo, mv_hi, score_lo, score_hi, depth, bound & 0x3, age, 0x80]);

        slot.data.store(data, Ordering::Relaxed);
        slot.key.store(hash ^ data, Ordering::Relaxed);
    }
}

#[inline]
fn score_to_tt(score: i32, ply: usize) -> i32 {
    let p = sat_i32(ply);
    if score >= MATE_BOUND {
        score + p
    } else if score <= -MATE_BOUND {
        score - p
    } else {
        score
    }
}

#[inline]
fn score_from_tt(score: i32, ply: usize) -> i32 {
    let p = sat_i32(ply);
    if score >= MATE_BOUND {
        score - p
    } else if score <= -MATE_BOUND {
        score + p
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

/// Static exchange evaluation: does the capture `m` win at least `threshold` centipawns when
/// both sides keep recapturing on the target square with their least valuable attacker?
fn see_ge(pos: &Chess, m: Move, threshold: i32) -> bool {
    let Move::Normal { role, from, capture: Some(victim), to, promotion: None } = m else {
        return true;
    };

    let board = pos.board();
    let mut swap = mg_role_value(victim) - threshold;
    if swap < 0 {
        return false;
    }
    swap = mg_role_value(role) - swap;
    if swap <= 0 {
        return true;
    }

    let diagonal = u64::from(board.bishops() | board.queens());
    let straight = u64::from(board.rooks() | board.queens());
    let mut occ = u64::from(board.occupied()) ^ (1u64 << u32::from(from)) ^ (1u64 << u32::from(to));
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
            return if attackers & !u64::from(board.by_color(stm)) != 0 { !res } else { res };
        }

        swap = mg_role_value(r) - swap;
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
            mg_role_value(victim) < mg_role_value(role) && !see_ge(pos, m, 0)
        }
        _ => false,
    }
}

/// MVV-LVA ordering score for tactical moves (captures and promotions).
#[inline]
fn score_tactical(m: Move) -> i32 {
    let victim = m.capture().map_or(0, mg_role_value);
    let promo = m.promotion().map_or(0, mg_role_value);
    let attacker = role_order(m.role());
    SCORE_CAPTURE + (victim + promo) * 16 - attacker
}

#[inline]
fn tactical_gain(m: Move) -> i32 {
    m.capture().map_or(0, mg_role_value)
        + m.promotion().map_or(0, |r| mg_role_value(r) - mg_role_value(Role::Pawn))
}

/// Moves paired with their ordering score. Lives on the stack: no allocation per node.
type ScoredMoves = ArrayVec<(Move, i32), 256>;

/// Hands out moves best-first. Each step is one selection-sort pass over the rest of the list,
/// which is cheap because a beta cutoff usually comes after the first few moves. Among equal
/// scores the earlier move wins.
struct MovePicker {
    moves: ScoredMoves,
    next: usize,
}

impl MovePicker {
    #[inline]
    fn new() -> Self {
        Self { moves: ScoredMoves::new(), next: 0 }
    }

    /// Adds moves in place (the buffer is large, so it is never moved around by value).
    fn fill(&mut self, moves: impl IntoIterator<Item = (Move, i32)>) {
        self.moves.extend(moves);
    }

    const fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }
}

impl Iterator for MovePicker {
    type Item = Move;

    #[inline]
    fn next(&mut self) -> Option<Move> {
        let rest = self.moves.get_mut(self.next..)?;
        let (offset, _) = rest
            .iter()
            .enumerate()
            .reduce(|best, cur| if cur.1.1 > best.1.1 { cur } else { best })?;
        rest.swap(0, offset);
        self.next += 1;
        rest.first().map(|&(m, _)| m)
    }
}

/// The moves of a node in search order: the transposition table move first, then the rest
/// best-first. The rest is scored only when it is first needed, i.e. after the table move has
/// been searched (killers and history may have changed by then, and a cutoff on the table move
/// saves the scoring altogether).
struct StagedMoves<'a> {
    moves: &'a MoveList,
    /// Index of the table move in `moves` (it is searched first).
    tt_index: Option<usize>,
    tt_pending: bool,
    rest: MovePicker,
    rest_filled: bool,
}

impl<'a> StagedMoves<'a> {
    fn new(moves: &'a MoveList, tt_move: u16) -> Self {
        let tt_index =
            if tt_move == 0 { None } else { moves.iter().position(|&m| encode_move(m) == tt_move) };
        Self {
            moves,
            tt_index,
            tt_pending: tt_index.is_some(),
            rest: MovePicker::new(),
            rest_filled: false,
        }
    }

    fn next(&mut self, score: impl Fn(Move) -> i32) -> Option<Move> {
        if self.tt_pending {
            self.tt_pending = false;
            return self.tt_index.and_then(|i| self.moves.get(i).copied());
        }
        if !self.rest_filled {
            self.rest_filled = true;
            // The table move is swapped with the first move, so the first move takes its place
            // among the rest (this keeps the order of equally scored moves stable).
            let first = self.moves.first().copied();
            let tt_index = self.tt_index;
            let skip = usize::from(tt_index.is_some());
            self.rest.fill(self.moves.iter().enumerate().skip(skip).map(|(i, &m)| {
                let m = if tt_index == Some(i) { first.unwrap_or(m) } else { m };
                (m, score(m))
            }));
        }
        self.rest.next()
    }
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

/// Parameters of one alpha-beta node.
#[derive(Clone, Copy)]
struct SearchNode {
    hash: u64,
    depth: i32,
    alpha: i32,
    beta: i32,
    ply: usize,
    allow_null: bool,
}

impl SearchNode {
    /// A node reached by a real move (null move allowed below it).
    const fn next(hash: u64, depth: i32, alpha: i32, beta: i32, ply: usize) -> Self {
        Self { hash, depth, alpha, beta, ply, allow_null: true }
    }
}

/// What `search` has already worked out about a node before it walks the moves.
struct NodeInfo {
    /// Principal variation node: entered with a window wider than one point. Decided once, on
    /// entry, and used for every decision about the node (`alpha` rises while its moves are
    /// searched, which would otherwise turn the node into a non-PV node halfway through).
    is_pv: bool,
    in_check: bool,
    static_eval: i32,
    tt_move: u16,
}

/// A child about to be searched.
struct Child {
    hash: u64,
    /// Number of moves already searched at the parent.
    searched: usize,
    /// Quiet move that neither gives nor escapes check: eligible for late move reductions.
    reducible: bool,
    /// The parent is a principal variation node (see `NodeInfo::is_pv`).
    pv_parent: bool,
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
        let color_idx = usize::from(color == Color::White);
        let from = m.from().map_or(0usize, usize::from);
        color_idx * 4096 + from * 64 + usize::from(m.to())
    }

    fn update_history(&mut self, color: Color, m: Move, bonus: i32) {
        let idx = Self::history_index(color, m);
        if let Some(entry) = self.history.get_mut(idx) {
            *entry += bonus - *entry * bonus.abs() / HISTORY_MAX;
        }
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
        if let Some(k) = self.killers.get(ply) {
            if k[0] == code {
                return SCORE_KILLER_1;
            }
            if k[1] == code {
                return SCORE_KILLER_2;
            }
        }
        let idx = Self::history_index(pos.turn(), m);
        self.history.get(idx).copied().unwrap_or(0)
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
        let hm = usize::try_from(halfmoves).unwrap_or(n);
        let limit = hm.min(n - 1);
        let mut k = 2;
        while k <= limit {
            if self.path.get(n - 1 - k).copied() == Some(hash) {
                return true;
            }
            k += 2;
        }
        false
    }

    fn lmr_value(&self, depth: i32, searched: usize) -> i32 {
        let d = to_index(depth).min(63);
        let s = searched.min(63);
        self.lmr.get(d).and_then(|row| row.get(s)).copied().unwrap_or(0)
    }

    fn record_quiet_beta_cutoff(
        &mut self,
        color: Color,
        node: &SearchNode,
        m: Move,
        code: u16,
        quiets: &[Move],
    ) {
        if let Some(k) = self.killers.get_mut(node.ply)
            && k[0] != code
        {
            k[1] = k[0];
            k[0] = code;
        }
        let bonus = (node.depth * node.depth).min(1024);
        self.update_history(color, m, bonus);
        for &q in quiets {
            self.update_history(color, q, -bonus);
        }
    }

    /// Fills `picker` with the candidate moves of the quiescence search and their ordering scores.
    fn fill_qsearch_moves(
        &self,
        picker: &mut MovePicker,
        pos: &Chess,
        in_check: bool,
        stand_pat: i32,
        alpha: i32,
    ) {
        if in_check {
            picker.fill(
                pos.legal_moves().into_iter().map(|m| (m, self.score_move(pos, m, 0, MAX_PLY))),
            );
            return;
        }
        // Without a pawn on its 7th rank, legal captures are all the search needs.
        let moves = if has_promotable_pawns(pos) { pos.legal_moves() } else { pos.capture_moves() };
        picker.fill(
            moves
                .into_iter()
                .filter(|&m| {
                    (m.is_capture() || m.is_promotion())
                        && stand_pat + tactical_gain(m) + 200 >= alpha
                })
                .map(|m| (m, score_tactical(m))),
        );
    }

    fn qsearch(&mut self, pos: &Chess, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.should_stop() {
            return 0;
        }

        let in_check = pos.is_check();
        let stand_pat = if in_check {
            -INF
        } else {
            let eval = evaluate_position(pos);
            if ply >= MAX_PLY - 1 || eval >= beta {
                return eval;
            }
            alpha = alpha.max(eval);
            eval
        };
        let mut best = stand_pat;

        let mut moves = MovePicker::new();
        self.fill_qsearch_moves(&mut moves, pos, in_check, stand_pat, alpha);
        if in_check {
            // Every legal move is a candidate when in check, so an empty list means mate.
            if moves.is_empty() {
                return -(MATE - sat_i32(ply));
            }
            if ply >= MAX_PLY - 1 {
                return evaluate_position(pos);
            }
        }

        // Iterate by reference: `for m in moves` would move the large `MovePicker` by value.
        for m in &mut moves {
            // Re-check delta pruning in case `alpha` was raised by a previous capture.
            if !in_check && (stand_pat + tactical_gain(m) + 200 < alpha || losing_capture(pos, m)) {
                continue;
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

    fn try_null_move(&mut self, pos: &Chess, node: SearchNode, static_eval: i32) -> Option<i32> {
        if !node.allow_null
            || node.depth < 3
            || static_eval < node.beta
            || !Self::has_non_pawn_material(pos)
        {
            return None;
        }
        let null_pos = pos.clone().swap_turn().ok()?;
        let mut null_hash = node.hash ^ Zobrist64::zobrist_for_white_turn().0;
        if let Some(ep) = pos.ep_square(EP_MODE) {
            null_hash ^= Zobrist64::zobrist_for_en_passant_file(ep.file()).0;
        }
        self.shared.tt.prefetch(null_hash);
        let reduction = 2 + node.depth / 4;
        let null_node = SearchNode {
            allow_null: false,
            ..SearchNode::next(
                null_hash,
                node.depth - 1 - reduction,
                -node.beta,
                -node.beta + 1,
                node.ply + 1,
            )
        };
        self.path.push(null_hash);
        let score = -self.search(&null_pos, null_node);
        self.path.pop();
        if self.stopped {
            return Some(0);
        }
        (score >= node.beta).then_some(if score >= MATE_BOUND { node.beta } else { score })
    }

    /// Principal variation search of one child: full window for the first move, then a null
    /// window (reduced for late quiet moves) with re-searches when it fails high.
    fn search_child_pvs(&mut self, child: &Chess, node: SearchNode, how: &Child) -> i32 {
        let new_depth = node.depth - 1;
        let next =
            |depth, alpha, beta| SearchNode::next(how.hash, depth, alpha, beta, node.ply + 1);

        if how.searched == 0 {
            return -self.search(child, next(new_depth, -node.beta, -node.alpha));
        }

        let mut reduction = 0;
        if node.depth >= 3 && how.reducible && how.searched >= 3 {
            reduction = self.lmr_value(node.depth, how.searched) - i32::from(how.pv_parent);
            reduction = reduction.clamp(0, new_depth - 1);
        }

        let null_window = (-node.alpha - 1, -node.alpha);
        let mut s = -self.search(child, next(new_depth - reduction, null_window.0, null_window.1));
        if s > node.alpha && reduction > 0 {
            s = -self.search(child, next(new_depth, null_window.0, null_window.1));
        }
        if s > node.alpha && s < node.beta {
            s = -self.search(child, next(new_depth, -node.beta, -node.alpha));
        }
        s
    }

    /// Late move pruning and futility pruning of quiet moves at shallow depth.
    fn prunes_quiet(node: &SearchNode, info: &NodeInfo, searched: usize, best: i32) -> bool {
        !info.is_pv
            && !info.in_check
            && searched > 0
            && best > -MATE_BOUND
            && node.depth <= 3
            && (sat_i32(searched) > 6 + 4 * node.depth * node.depth
                || info.static_eval + 100 + 120 * node.depth <= node.alpha)
    }

    /// Hash of the position after `m`, from the incremental update when available. The table
    /// line is prefetched as soon as the hash is known.
    fn child_hash(&self, pos: &Chess, parent_hash: u64, m: Move) -> Option<u64> {
        let hash = pos
            .update_zobrist_hash::<Zobrist64>(Zobrist64(parent_hash), m, EP_MODE)
            .map(|z| z.0)?;
        self.shared.tt.prefetch(hash);
        Some(hash)
    }

    fn search_moves(
        &mut self,
        pos: &Chess,
        moves: &MoveList,
        mut node: SearchNode,
        info: &NodeInfo,
    ) -> i32 {
        let color = pos.turn();
        let orig_alpha = node.alpha;
        let mut best = -INF;
        let mut best_move = 0u16;
        let mut searched = 0usize;
        let mut quiets: ArrayVec<Move, 32> = ArrayVec::new();

        let mut ordered = StagedMoves::new(moves, info.tt_move);
        while let Some(m) = ordered.next(|m| self.score_move(pos, m, info.tt_move, node.ply)) {
            let is_quiet = !m.is_capture() && !m.is_promotion();
            let prune_candidate = is_quiet && Self::prunes_quiet(&node, info, searched, best);

            let early_hash =
                if prune_candidate { None } else { self.child_hash(pos, node.hash, m) };
            let child = child_of(pos, m);
            let gives_check = child.is_check();
            if prune_candidate && !gives_check {
                continue;
            }

            let child_hash = early_hash.unwrap_or_else(|| {
                let hash = hash_after(pos, node.hash, m, &child);
                self.shared.tt.prefetch(hash);
                hash
            });
            let how = Child {
                hash: child_hash,
                searched,
                reducible: is_quiet && !info.in_check && !gives_check,
                pv_parent: info.is_pv,
            };
            self.path.push(child_hash);
            let score = self.search_child_pvs(&child, node, &how);
            self.path.pop();
            if self.stopped {
                return 0;
            }

            searched += 1;
            if score > best {
                best = score;
                best_move = encode_move(m);
                if score > node.alpha {
                    node.alpha = score;
                    if node.alpha >= node.beta {
                        if is_quiet {
                            self.record_quiet_beta_cutoff(color, &node, m, best_move, &quiets);
                        }
                        break;
                    }
                }
            }
            if is_quiet && !quiets.is_full() {
                quiets.push(m);
            }
        }

        let bound = if best >= node.beta {
            BOUND_LOWER
        } else if best > orig_alpha {
            BOUND_EXACT
        } else {
            BOUND_UPPER
        };
        self.shared.tt.store(node.hash, best_move, score_to_tt(best, node.ply), node.depth, bound);
        best
    }

    fn search(&mut self, pos: &Chess, mut node: SearchNode) -> i32 {
        if self.should_stop() {
            return 0;
        }

        let is_pv = node.beta - node.alpha > 1;
        let ply_val = sat_i32(node.ply);

        if node.ply > 0 {
            if self.is_repetition(node.hash, pos.halfmoves()) || pos.is_insufficient_material() {
                return 0;
            }
            node.alpha = node.alpha.max(-(MATE - ply_val));
            node.beta = node.beta.min(MATE - ply_val - 1);
            if node.alpha >= node.beta {
                return node.alpha;
            }
        }

        if node.ply >= MAX_PLY - 1 {
            return evaluate_position(pos);
        }

        let in_check = pos.is_check();
        if in_check {
            node.depth += 1;
        }

        if node.depth <= 0 {
            return self.qsearch(pos, node.alpha, node.beta, node.ply);
        }

        if !in_check && pos.halfmoves() >= 100 {
            return 0;
        }

        let mut tt_move = 0u16;
        if let Some(e) = self.shared.tt.probe(node.hash) {
            tt_move = e.mv;
            if node.ply > 0 && !is_pv && e.depth >= node.depth {
                let s = score_from_tt(e.score, node.ply);
                match e.bound {
                    BOUND_EXACT => return s,
                    BOUND_LOWER if s >= node.beta => return s,
                    BOUND_UPPER if s <= node.alpha => return s,
                    _ => {}
                }
            }
        }

        let static_eval = if in_check { -INF } else { evaluate_position(pos) };

        if !is_pv && !in_check && node.beta.abs() < MATE_BOUND {
            if node.depth <= 4 && static_eval - 90 * node.depth >= node.beta {
                return static_eval - 90 * node.depth;
            }
            if let Some(null_score) = self.try_null_move(pos, node, static_eval) {
                return null_score;
            }
        }

        let moves = pos.legal_moves();
        if moves.is_empty() {
            return if in_check { -(MATE - ply_val) } else { 0 };
        }
        if in_check && pos.halfmoves() >= 100 {
            return 0;
        }

        if tt_move == 0 && node.depth >= 5 {
            node.depth -= 1;
        }

        self.search_moves(pos, &moves, node, &NodeInfo { is_pv, in_check, static_eval, tt_move })
    }

    fn search_root_window(
        &mut self,
        root: &Chess,
        root_hash: u64,
        root_moves: &[(Move, i32)],
        depth: i32,
        alpha: i32,
        beta: i32,
    ) -> (i32, Option<(usize, i32)>, bool) {
        let mut cur_alpha = alpha;
        let mut window_best = -INF;
        let mut iter_best: Option<(usize, i32)> = None;

        for (idx, &(m, _)) in root_moves.iter().enumerate() {
            let child = child_of(root, m);
            let child_hash = hash_after(root, root_hash, m, &child);
            self.shared.tt.prefetch(child_hash);
            self.path.push(child_hash);

            let next = |alpha, beta| SearchNode::next(child_hash, depth - 1, alpha, beta, 1);
            let score = if idx == 0 {
                -self.search(&child, next(-beta, -cur_alpha))
            } else {
                let mut s = -self.search(&child, next(-cur_alpha - 1, -cur_alpha));
                if s > cur_alpha && s < beta && !self.stopped {
                    s = -self.search(&child, next(-beta, -cur_alpha));
                }
                s
            };
            self.path.pop();

            if self.stopped {
                return (window_best, iter_best, false);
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

        (window_best, iter_best, true)
    }

    /// Iterative deepening at the root with aspiration windows.
    /// Returns the best move found, its score and the last fully searched depth.
    fn iterate(
        &mut self,
        root: &Chess,
        root_hash: u64,
        max_depth: i32,
    ) -> (Option<Move>, i32, i32) {
        let legal = root.legal_moves();
        let Some(&first_legal) = legal.first() else {
            return (None, 0, 0);
        };

        let mut root_moves: Vec<(Move, i32)> =
            legal.iter().map(|&m| (m, self.score_move(root, m, 0, MAX_PLY))).collect();
        root_moves.sort_by_key(|&(_, s)| -s);

        let mut best_move = root_moves.first().map_or(first_legal, |&(m, _)| m);
        let mut best_score: i32 = 0;
        let mut completed_depth = 0;

        self.path.clear();
        self.path.push(root_hash);

        for depth in 1..=max_depth {
            if self.thread_id > 0
                && depth > 1
                && (to_index(depth) + self.thread_id).is_multiple_of(3)
            {
                continue;
            }

            let mut delta = 25;
            let (mut alpha, mut beta) = if depth >= 5 && best_score.abs() < MATE_BOUND {
                ((best_score - delta).max(-INF), (best_score + delta).min(INF))
            } else {
                (-INF, INF)
            };

            let finished = loop {
                let (window_best, iter_best, completed) =
                    self.search_root_window(root, root_hash, &root_moves, depth, alpha, beta);

                if let Some((idx, score)) = iter_best
                    && let Some(&(m, _)) = root_moves.get(idx)
                {
                    best_move = m;
                    best_score = score;
                    if idx > 0
                        && let Some(prefix) = root_moves.get_mut(0..=idx)
                    {
                        prefix.rotate_right(1);
                    }
                }

                if !completed {
                    break false;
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
                    break true;
                }

                if delta > 500 {
                    alpha = -INF;
                    beta = INF;
                }
            };

            if !finished {
                break;
            }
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

/// Stack size of every search thread.
const SEARCH_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Default transposition table size in MiB.
pub const DEFAULT_TT_MB: usize = 64;

/// Number of search threads to use by default (leaves one core to the UI).
pub fn default_thread_count() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .saturating_sub(1)
        .clamp(1, 8)
}

impl ChessEngine {
    /// Runs one search thread to completion; thread 0 tells the others to stop when it is done.
    fn run_thread(
        shared: &SharedSearch<'_>,
        pos: &Chess,
        root_hash: u64,
        id: usize,
    ) -> ((Option<Move>, i32, i32), u64) {
        let mut searcher = Searcher::new(shared, id);
        let found = searcher.iterate(pos, root_hash, MAX_DEPTH);
        if id == 0 {
            shared.done.store(true, Ordering::Relaxed);
        }
        (found, searcher.nodes)
    }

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

        // Every search thread gets a generous stack: the recursion is up to `MAX_PLY` plies deep.
        let ((best_move, score, depth), nodes) = std::thread::scope(|scope| {
            let spawn = |id: usize| {
                let shared = &shared;
                std::thread::Builder::new()
                    .name(format!("engine-{id}"))
                    .stack_size(SEARCH_STACK_BYTES)
                    .spawn_scoped(scope, move || Self::run_thread(shared, pos, root_hash, id))
            };

            let main = spawn(0);
            let mut helpers = Vec::with_capacity(self.threads.saturating_sub(1));
            for id in 1..self.threads {
                if let Ok(handle) = spawn(id) {
                    helpers.push(handle);
                }
            }

            // If the main thread could not be spawned, search on the calling thread instead.
            let main_result = main.map_or_else(
                |_| Some(Self::run_thread(&shared, pos, root_hash, 0)),
                |handle| handle.join().ok(),
            );
            let helper_nodes: u64 =
                helpers.into_iter().filter_map(|h| h.join().ok()).map(|(_, n)| n).sum();
            let (found, nodes) = main_result.unwrap_or_default();
            (found, nodes + helper_nodes)
        });

        let best_move = best_move.or_else(|| pos.legal_moves().first().copied());
        let pv = best_move.map(|m| extract_pv(&self.tt, pos, m, root_hash)).unwrap_or_default();

        SearchResult {
            best_move,
            score,
            depth: u32::try_from(depth.max(0)).unwrap_or(0),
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
        let Some(next) =
            pos.legal_moves().iter().copied().find(|&cand| encode_move(cand) == entry.mv)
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
pub fn position(fen: &str) -> Chess {
    use shakmaty::{CastlingMode, fen::Fen};
    fen.parse::<Fen>().unwrap().into_position(CastlingMode::Standard).unwrap()
}

#[cfg(test)]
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
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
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
