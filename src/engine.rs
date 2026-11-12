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
use shakmaty::attacks::{
    bishop_attacks, knight_attacks, pawn_attacks, queen_attacks, rook_attacks,
};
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

/// Pawn structure of both sides as one packed score from White's point of view. It depends on
/// the pawns alone, which is why it can be cached.
fn pawn_structure_score(board: &Board, files: &PawnFiles, tables: &PieceSquare) -> i32 {
    evaluate_pawns_for_color(board, Color::White, files.side(Color::White), tables)
        - evaluate_pawns_for_color(board, Color::Black, files.side(Color::Black), tables)
}

/// Number of entries of a `PawnCache` (a power of two).
const PAWN_CACHE_SIZE: usize = 1 << 13;

#[derive(Clone, Copy, Default)]
struct PawnEntry {
    white_pawns: u64,
    black_pawns: u64,
    score: i32,
}

/// Remembers the pawn structure score of recently seen pawn placements. Most moves of a search
/// do not touch the pawns, so the same placements come back constantly. An entry stores both
/// pawn bitboards, so a hit is always exact. One cache per search thread (no sharing, no locks).
struct PawnCache {
    entries: Vec<PawnEntry>,
}

impl PawnCache {
    fn new() -> Self {
        Self { entries: vec![PawnEntry::default(); PAWN_CACHE_SIZE] }
    }

    fn score(&mut self, board: &Board, files: &PawnFiles, tables: &PieceSquare) -> i32 {
        let white_pawns = files.white.own_pawns;
        let black_pawns = files.black.own_pawns;
        let hash = white_pawns.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ black_pawns.rotate_left(29).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        let index = usize::try_from(hash >> 40).unwrap_or(0) & (PAWN_CACHE_SIZE - 1);
        let Some(entry) = self.entries.get_mut(index) else {
            return pawn_structure_score(board, files, tables);
        };
        if entry.white_pawns != white_pawns || entry.black_pawns != black_pawns {
            *entry = PawnEntry {
                white_pawns,
                black_pawns,
                score: pawn_structure_score(board, files, tables),
            };
        }
        entry.score
    }
}

/// Evaluation of the board from White's point of view (centipawns), without the side-to-move
/// bonus. With a cache the pawn structure is looked up instead of worked out.
fn evaluate_board(board: &Board, cache: Option<&mut PawnCache>) -> i32 {
    let files = PawnFiles::new(board);
    // Dereference the `LazyLock` once per evaluation instead of once per colour and function.
    let tables = &*PIECE_SQ;
    let mut score = cache.map_or_else(
        || pawn_structure_score(board, &files, tables),
        |cache| cache.score(board, &files, tables),
    );
    let mut phase = 0;

    for color in Color::ALL {
        let sign = if color == Color::White { 1 } else { -1 };
        let (piece_score, color_phase) =
            evaluate_pieces_for_color(board, color, files.side(color), tables);
        phase += color_phase;
        score += sign * piece_score;
    }

    let mg = mg_value(score);
    let eg = eg_value(score);
    let clamped_phase = phase.min(TOTAL_PHASE);
    (mg * clamped_phase + eg * (TOTAL_PHASE - clamped_phase)) / TOTAL_PHASE
}

/// Evaluation of the board from White's point of view (centipawns), without
/// the side-to-move bonus.
#[cfg(test)]
pub fn evaluate_board_white(board: &Board) -> i32 {
    evaluate_board(board, None)
}

fn relative_to_side_to_move(pos: &Chess, white_score: i32) -> i32 {
    let relative = if pos.turn() == Color::White { white_score } else { -white_score };
    relative + TEMPO_BONUS
}

/// Evaluates position relative to side to move
#[cfg(test)]
pub fn evaluate_position(pos: &Chess) -> i32 {
    relative_to_side_to_move(pos, evaluate_board_white(pos.board()))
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

/// The static evaluation, replaced by the score of the transposition table entry when that
/// entry says the true value lies on the same side of the evaluation as its score does.
fn refine_eval(eval: i32, entry: Option<TtEntry>, ply: usize) -> i32 {
    let Some(entry) = entry else {
        return eval;
    };
    let score = score_from_tt(entry.score, ply);
    if score.abs() >= MATE_BOUND {
        return eval;
    }
    match entry.bound {
        BOUND_EXACT => score,
        BOUND_LOWER if score > eval => score,
        BOUND_UPPER if score < eval => score,
        _ => eval,
    }
}

/// Whether a quiet move (no capture, no promotion, no castling) gives check, worked out from the
/// attacks alone: playing the move on a copy of the position is the expensive way to find out.
/// `None` for the moves this does not cover.
fn quiet_gives_check(pos: &Chess, m: Move) -> Option<bool> {
    let Move::Normal { role, from, to, capture: None, promotion: None } = m else {
        return None;
    };
    let board = pos.board();
    let us = pos.turn();
    let king = board.king_of(!us)?;
    let occupied = (board.occupied() ^ Bitboard::from(from)) | Bitboard::from(to);
    let direct = match role {
        Role::Pawn => pawn_attacks(us, to),
        Role::Knight => knight_attacks(to),
        Role::Bishop => bishop_attacks(to, occupied),
        Role::Rook => rook_attacks(to, occupied),
        Role::Queen => queen_attacks(to, occupied),
        Role::King => Bitboard::EMPTY,
    };
    if direct.contains(king) {
        return Some(true);
    }
    // A discovered check: a slider that did not move now sees the king.
    let ours = board.by_color(us) ^ Bitboard::from(from);
    let diagonal = bishop_attacks(king, occupied) & (board.bishops() | board.queens()) & ours;
    let straight = rook_attacks(king, occupied) & (board.rooks() | board.queens()) & ours;
    Some((diagonal | straight).any())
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

/// A plain capture of a more valuable piece by a less valuable one is never losing: only the
/// other captures need their exchange evaluated.
const fn needs_see(m: Move) -> bool {
    matches!(
        m,
        Move::Normal { role, capture: Some(victim), promotion: None, .. }
            if mg_role_value(victim) < mg_role_value(role)
    )
}

fn losing_capture(pos: &Chess, m: Move) -> bool {
    needs_see(m) && !see_ge(pos, m, 0)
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
/// The score is stored doubled, and its lowest bit marks a capture whose exchange has not been
/// evaluated yet (see `MovePicker::next_verified`).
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
        self.moves.extend(moves.into_iter().map(|(m, score)| (m, score << 1)));
    }

    /// Like `fill`, with a flag per move: set when the move is a capture whose exchange still
    /// has to be evaluated before it can be trusted.
    fn fill_lazy(&mut self, moves: impl IntoIterator<Item = (Move, i32, bool)>) {
        self.moves
            .extend(moves.into_iter().map(|(m, score, lazy)| (m, (score << 1) | i32::from(lazy))));
    }

    const fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }

    /// The best remaining move. A move flagged as lazy is first checked with `keep`: when it
    /// passes it keeps its score, otherwise it drops to the losing captures, and the selection
    /// goes on. So the exchange of a capture is evaluated only if the capture comes up at all,
    /// and the order is the same as if every capture had been evaluated up front.
    #[inline]
    fn next_verified(&mut self, mut keep: impl FnMut(Move) -> bool) -> Option<Move> {
        loop {
            let rest = self.moves.get_mut(self.next..)?;
            let (offset, _) = rest
                .iter()
                .enumerate()
                .reduce(|best, cur| if cur.1.1 >> 1 > best.1.1 >> 1 { cur } else { best })?;
            let entry = rest.get_mut(offset)?;
            if entry.1 & 1 == 1 {
                entry.1 = if keep(entry.0) { entry.1 & !1 } else { SCORE_LOSING_CAPTURE << 1 };
                continue;
            }
            rest.swap(0, offset);
            self.next += 1;
            return rest.first().map(|&(m, _)| m);
        }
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

    fn next(
        &mut self,
        score: impl Fn(Move) -> (i32, bool),
        keep: impl FnMut(Move) -> bool,
    ) -> Option<Move> {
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
            self.rest.fill_lazy(self.moves.iter().enumerate().skip(skip).map(|(i, &m)| {
                let m = if tt_index == Some(i) { first.unwrap_or(m) } else { m };
                let (score, lazy) = score(m);
                (m, score, lazy)
            }));
        }
        self.rest.next_verified(keep)
    }
}

/// Evaluation of a position as shown to the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Score {
    /// Centipawns from the point of view of the side to move.
    Cp(i32),
    /// A forced mate in that many moves: positive when the side to move mates, negative when
    /// it gets mated.
    Mate(i32),
}

impl Score {
    /// Converts a score of the search, where a mate at ply `p` is `MATE - p`.
    pub const fn from_search(score: i32) -> Self {
        if score >= MATE_BOUND {
            Self::Mate((MATE - score + 1) / 2)
        } else if score <= -MATE_BOUND {
            Self::Mate(-((MATE + score + 1) / 2))
        } else {
            Self::Cp(score)
        }
    }

    /// The mate distance in moves, if the score is a forced mate.
    #[cfg(test)]
    pub const fn mate_in(self) -> Option<i32> {
        match self {
            Self::Mate(moves) => Some(moves),
            Self::Cp(_) => None,
        }
    }

    /// One number that orders every score (a quicker mate is better than a slower one, any
    /// mate is better than any centipawn score).
    #[cfg(test)]
    pub const fn rank(self) -> i32 {
        match self {
            Self::Cp(cp) => cp,
            Self::Mate(moves) if moves > 0 => 100_000 - moves,
            Self::Mate(moves) => -100_000 - moves,
        }
    }
}

/// Extra numbers an external engine reports while it searches. A field is `None` when the
/// engine does not say; the built-in engine reports none of them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SearchStats {
    /// Deepest line looked at (`seldepth`), counting the extensions of the search.
    pub seldepth: Option<u32>,
    /// Nodes searched per second.
    pub nps: Option<u64>,
    /// How full the transposition table is, in permille (`hashfull`).
    pub hashfull: Option<u16>,
    /// Endgame tablebase hits.
    pub tbhits: Option<u64>,
}

impl SearchStats {
    /// The numbers of `self`, with every one that `newer` reports replaced by the newer value.
    #[must_use]
    pub fn updated_by(self, newer: Self) -> Self {
        Self {
            seldepth: newer.seldepth.or(self.seldepth),
            nps: newer.nps.or(self.nps),
            hashfull: newer.hashfull.or(self.hashfull),
            tbhits: newer.tbhits.or(self.tbhits),
        }
    }
}

/// One line of a search: a first move, what it is worth and the expected continuation.
#[derive(Debug, Clone)]
pub struct Line {
    pub score: Score,
    /// The line itself; the first move is the move that is being evaluated.
    pub pv: Vec<Move>,
}

/// Result of a search.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub best_move: Option<Move>,
    /// Evaluation of the best move from the point of view of the side to move.
    pub score: Score,
    pub depth: u32,
    pub nodes: u64,
    pub elapsed: Duration,
    pub pv: Vec<Move>,
    /// The next best moves, best first, when more than one line was asked for.
    pub alternatives: Vec<Line>,
    /// What the engine reported besides the result itself.
    pub stats: SearchStats,
}

impl SearchResult {
    /// Result for a position with no legal move (the game is over). `None` when there is a
    /// move to look for, even a forced one: that one still gets a real evaluation.
    pub fn no_moves(pos: &Chess) -> Option<Self> {
        pos.legal_moves().is_empty().then(|| Self {
            best_move: None,
            score: Score::Cp(0),
            depth: 0,
            nodes: 0,
            elapsed: Duration::ZERO,
            pv: Vec::new(),
            alternatives: Vec::new(),
            stats: SearchStats::default(),
        })
    }
}

/// What a search has reached so far, reported each time a depth is completed.
#[derive(Debug, Clone)]
pub struct Progress {
    pub depth: u32,
    pub score: Score,
    pub pv: Vec<Move>,
    pub stats: SearchStats,
}

/// Receives the progress of a search. It is called from a search thread, so it has to be quick.
pub type ProgressCallback<'a> = &'a (dyn Fn(&Progress) + Sync);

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
    /// The static evaluation is better than two plies ago: the side to move is getting ahead,
    /// so its late moves are pruned and reduced a little less.
    improving: bool,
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
    /// See `NodeInfo::improving`.
    improving: bool,
}

struct SharedSearch<'a> {
    tt: &'a Tt,
    /// The caller's stop request. The search only reads it.
    stop: &'a AtomicBool,
    /// Set by the main thread when it finishes (or by anyone at the deadline): ends the helpers.
    done: AtomicBool,
    deadline: Instant,
    /// Every thread stops after this many nodes (`u64::MAX`: no limit).
    max_nodes: u64,
    progress: Option<ProgressCallback<'a>>,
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
    pawn_cache: PawnCache,
    /// Static evaluation of the nodes on the current path, by ply (`-INF` when in check).
    eval_stack: Vec<i32>,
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
            pawn_cache: PawnCache::new(),
            eval_stack: vec![-INF; MAX_PLY + 2],
        }
    }

    /// Static evaluation relative to the side to move, using this thread's pawn cache.
    #[inline]
    fn evaluate(&mut self, pos: &Chess) -> i32 {
        relative_to_side_to_move(pos, evaluate_board(pos.board(), Some(&mut self.pawn_cache)))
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
            let node_limit = shared.max_nodes;
            if shared.stop.load(Ordering::Relaxed)
                || shared.done.load(Ordering::Relaxed)
                || self.nodes >= node_limit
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

    /// Ordering score of a move (higher is searched first), and whether the score is still
    /// provisional: a capture that might lose material is scored as if it did not, and its
    /// exchange is evaluated only when it is about to be picked (see `MovePicker::next_verified`).
    #[inline]
    fn score_move(&self, pos: &Chess, m: Move, tt_move: u16, ply: usize) -> (i32, bool) {
        let code = encode_move(m);
        if code == tt_move {
            return (SCORE_TT_MOVE, false);
        }
        if m.is_capture() || m.is_promotion() {
            return (score_tactical(m), needs_see(m));
        }
        if let Some(k) = self.killers.get(ply) {
            if k[0] == code {
                return (SCORE_KILLER_1, false);
            }
            if k[1] == code {
                return (SCORE_KILLER_2, false);
            }
        }
        let idx = Self::history_index(pos.turn(), m);
        (self.history.get(idx).copied().unwrap_or(0), false)
    }

    /// `score_move` with the exchange of a questionable capture already evaluated.
    fn score_move_exact(&self, pos: &Chess, m: Move, tt_move: u16, ply: usize) -> i32 {
        match self.score_move(pos, m, tt_move, ply) {
            (_, true) if losing_capture(pos, m) => SCORE_LOSING_CAPTURE,
            (score, _) => score,
        }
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
            picker.fill_lazy(pos.legal_moves().into_iter().map(|m| {
                let (score, lazy) = self.score_move(pos, m, 0, MAX_PLY);
                (m, score, lazy)
            }));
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

    fn qsearch(&mut self, pos: &Chess, hash: u64, mut alpha: i32, beta: i32, ply: usize) -> i32 {
        if self.should_stop() {
            return 0;
        }

        // Whatever depth the table entry was searched to, it is at least as good as a
        // quiescence search, so it may cut a node that is not on the principal variation.
        let tt_entry = self.shared.tt.probe(hash);
        if let Some(e) = tt_entry
            && beta - alpha == 1
        {
            let s = score_from_tt(e.score, ply);
            match e.bound {
                BOUND_EXACT => return s,
                BOUND_LOWER if s >= beta => return s,
                BOUND_UPPER if s <= alpha => return s,
                _ => {}
            }
        }

        let orig_alpha = alpha;
        let in_check = pos.is_check();
        let stand_pat = if in_check {
            -INF
        } else {
            let eval = self.evaluate(pos);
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
                return self.evaluate(pos);
            }
        }

        // Picked one by one: iterating `moves` by value would move the large `MovePicker`.
        let mut best_move = 0u16;
        while let Some(m) = moves.next_verified(|m| !losing_capture(pos, m)) {
            // Re-check delta pruning in case `alpha` was raised by a previous capture.
            if !in_check && (stand_pat + tactical_gain(m) + 200 < alpha || losing_capture(pos, m)) {
                continue;
            }

            let child = child_of(pos, m);
            let child_hash = hash_after(pos, hash, m, &child);
            self.shared.tt.prefetch(child_hash);
            let score = -self.qsearch(&child, child_hash, -beta, -alpha, ply + 1);
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    alpha = score;
                    best_move = encode_move(m);
                    if alpha >= beta {
                        break;
                    }
                }
            }
        }

        // An entry searched deeper than a quiescence search is not overwritten by this one.
        if tt_entry.is_none_or(|e| e.depth == 0) {
            let bound = if best >= beta {
                BOUND_LOWER
            } else if best > orig_alpha {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            self.shared.tt.store(hash, best_move, score_to_tt(best, ply), 0, bound);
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
            reduction = self.lmr_value(node.depth, how.searched) - i32::from(how.pv_parent)
                + i32::from(!how.improving);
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

    /// Number of quiet moves after which the later ones are pruned at shallow depth.
    const fn late_move_limit(depth: i32, improving: bool) -> i32 {
        let limit = 6 + 4 * depth * depth;
        if improving { limit } else { limit * 2 / 3 }
    }

    /// Late move pruning and futility pruning of quiet moves at shallow depth.
    fn prunes_quiet(node: &SearchNode, info: &NodeInfo, searched: usize, best: i32) -> bool {
        !info.is_pv
            && !info.in_check
            && searched > 0
            && best > -MATE_BOUND
            && node.depth <= 3
            && (sat_i32(searched) > Self::late_move_limit(node.depth, info.improving)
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
        while let Some(m) = ordered
            .next(|m| self.score_move(pos, m, info.tt_move, node.ply), |m| !losing_capture(pos, m))
        {
            let is_quiet = !m.is_capture() && !m.is_promotion();
            let prune_candidate = is_quiet && Self::prunes_quiet(&node, info, searched, best);

            // A quiet move that is about to be pruned is not played on a copy of the position
            // just to learn that it gives no check.
            if prune_candidate && quiet_gives_check(pos, m) == Some(false) {
                continue;
            }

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
                improving: info.improving,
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
            return self.evaluate(pos);
        }

        let in_check = pos.is_check();
        if in_check {
            node.depth += 1;
        }

        if node.depth <= 0 {
            return self.qsearch(pos, node.hash, node.alpha, node.beta, node.ply);
        }

        if !in_check && pos.halfmoves() >= 100 {
            return 0;
        }

        let tt_entry = self.shared.tt.probe(node.hash);
        let mut tt_move = 0u16;
        if let Some(e) = tt_entry {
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

        let raw_eval = if in_check { -INF } else { self.evaluate(pos) };
        // A score from the table that points the same way is a better guess than the evaluation.
        let static_eval =
            if in_check { raw_eval } else { refine_eval(raw_eval, tt_entry, node.ply) };
        let improving = !in_check
            && node
                .ply
                .checked_sub(2)
                .and_then(|ply| self.eval_stack.get(ply))
                .is_none_or(|&earlier| earlier == -INF || raw_eval > earlier);
        if let Some(slot) = self.eval_stack.get_mut(node.ply) {
            *slot = raw_eval;
        }

        if !is_pv && !in_check && node.beta.abs() < MATE_BOUND {
            let margin = 90 * (node.depth - i32::from(improving));
            if node.depth <= 4 && static_eval - margin >= node.beta {
                return static_eval - margin;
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

        self.search_moves(
            pos,
            &moves,
            node,
            &NodeInfo { is_pv, in_check, static_eval, improving, tt_move },
        )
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

    /// Iterative deepening at the root with aspiration windows. With several lines each depth
    /// searches the best move, then the best of the rest, and so on, so that every line is a
    /// different first move.
    fn iterate(
        &mut self,
        root: &Chess,
        root_hash: u64,
        max_depth: i32,
        multi_pv: usize,
    ) -> RootOutcome {
        let legal = root.legal_moves();
        let mut root_moves: Vec<(Move, i32)> =
            legal.iter().map(|&m| (m, self.score_move_exact(root, m, 0, MAX_PLY))).collect();
        root_moves.sort_by_key(|&(_, s)| -s);
        let line_count = multi_pv.clamp(1, root_moves.len().max(1));

        // The last score of every line: the aspiration windows are centred on it.
        let mut line_scores = vec![0_i32; line_count];
        let mut completed_depth = 0;

        self.path.clear();
        self.path.push(root_hash);

        'deepening: for depth in 1..=max_depth {
            if self.thread_id > 0
                && depth > 1
                && (to_index(depth) + self.thread_id).is_multiple_of(3)
            {
                continue;
            }

            for line in 0..line_count {
                let previous = line_scores.get(line).copied().unwrap_or(0);
                let mut delta = 25;
                let (mut alpha, mut beta) = if depth >= 5 && previous.abs() < MATE_BOUND {
                    ((previous - delta).max(-INF), (previous + delta).min(INF))
                } else {
                    (-INF, INF)
                };

                loop {
                    let Some(candidates) = root_moves.get(line..) else {
                        break 'deepening;
                    };
                    let (window_best, iter_best, completed) =
                        self.search_root_window(root, root_hash, candidates, depth, alpha, beta);

                    if let Some((idx, score)) = iter_best {
                        if let Some(entry) = line_scores.get_mut(line) {
                            *entry = score;
                        }
                        if idx > 0
                            && let Some(prefix) = root_moves.get_mut(line..=line + idx)
                        {
                            prefix.rotate_right(1);
                        }
                    }

                    if !completed {
                        break 'deepening;
                    }

                    if window_best <= alpha {
                        beta = i32::midpoint(alpha, beta);
                        alpha = (window_best - delta).max(-INF);
                        delta *= 2;
                    } else if window_best >= beta {
                        beta = (window_best + delta).min(INF);
                        delta *= 2;
                    } else {
                        break;
                    }

                    if delta > 500 {
                        alpha = -INF;
                        beta = INF;
                    }
                }
            }

            completed_depth = depth;
            let best_score = line_scores.first().copied().unwrap_or(0);
            self.report_progress(root, root_hash, root_moves.first(), best_score, depth);

            if line_count == 1 && best_score.abs() >= MATE_BOUND && depth >= MATE - best_score.abs()
            {
                break;
            }
            if root_moves.len() == 1 && depth >= 4 {
                break;
            }
        }

        let lines = root_moves.iter().zip(&line_scores).map(|(&(m, _), &score)| (m, score));
        RootOutcome { lines: lines.collect(), completed_depth }
    }

    /// Tells the caller what the main thread has found after finishing a depth.
    fn report_progress(
        &self,
        root: &Chess,
        root_hash: u64,
        best: Option<&(Move, i32)>,
        score: i32,
        depth: i32,
    ) {
        let (Some(progress), Some(&(best_move, _)), 0) =
            (self.shared.progress, best, self.thread_id)
        else {
            return;
        };
        progress(&Progress {
            depth: u32::try_from(depth).unwrap_or(0),
            score: Score::from_search(score),
            pv: extract_pv(self.shared.tt, root, best_move, root_hash),
            stats: SearchStats::default(),
        });
    }
}

/// What a search thread found at the root.
struct RootOutcome {
    /// The best moves with their scores, best first (one per requested line).
    lines: Vec<(Move, i32)>,
    /// The last depth that was searched completely.
    completed_depth: i32,
}

// ---------------------------------------------------------------------------
// Public engine interface
// ---------------------------------------------------------------------------

pub struct ChessEngine {
    max_think_time: Duration,
    tt: Arc<Tt>,
    threads: usize,
    /// Deepest iteration of iterative deepening (`MAX_DEPTH` unless limited, e.g. by the bench).
    max_depth: i32,
    /// Node limit of every thread (`u64::MAX`: none).
    max_nodes: u64,
    /// How many lines (best moves) to look for.
    multi_pv: usize,
}

/// Stack size of every search thread.
const SEARCH_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Smallest and largest transposition table (MiB) that `tt_mb_for` hands out.
const MIN_TT_MB: usize = 8;
const MAX_TT_MB: usize = 64;

/// Transposition table size (MiB, a power of two) for a search of `think` on `threads` threads:
/// half a MiB per thread-second, between `MIN_TT_MB` and `MAX_TT_MB`.
///
/// More memory does not make this engine faster. Measured with one thread on depth 17 and 18
/// searches of 12 positions (7 to 11 million nodes each, a table shared by all of them):
/// the node count did not move between 8 MiB and 256 MiB (130 to 137 million at depth 18), and
/// even 1 MiB needed no more nodes; but the smaller the table, the more nodes per second (a
/// small table stays in the CPU caches), so 8 MiB reached depth 18 in 45 s and 64 MiB in 53 s.
/// The size still grows with the work, to stay inside the range that was measured: around 100
/// nodes per slot (a slot is 16 bytes) was still fine.
pub fn tt_mb_for(think: Duration, threads: usize) -> usize {
    let seconds = usize::try_from(think.as_secs().max(1)).unwrap_or(usize::MAX);
    let thread_seconds = seconds.saturating_mul(threads.max(1));
    thread_seconds.div_ceil(2).next_power_of_two().clamp(MIN_TT_MB, MAX_TT_MB)
}

/// Hard limit on the threads of one search: far above any processor, it only guards against
/// absurd values.
const MAX_SEARCH_THREADS: usize = 256;

/// Number of logical processors (hardware threads) the program may run on.
pub fn logical_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZero::get)
}

/// What a search is asked to do (the same for both engines).
#[derive(Debug, Clone, Copy)]
pub struct SearchOptions {
    /// How long the engine may think.
    pub think: Duration,
    /// How many lines (best moves) to look for.
    pub lines: usize,
    /// How many threads to search with.
    pub threads: usize,
    /// Stop after this many nodes even if there is time left (`None`: only the time counts).
    /// With a node limit and one thread the search is reproducible, which the strength
    /// measurement relies on.
    pub nodes: Option<u64>,
}

impl SearchOptions {
    /// A single line on a single thread.
    pub const fn new(think: Duration) -> Self {
        Self { think, lines: 1, threads: 1, nodes: None }
    }

    /// Limits the search to `nodes` nodes (the time still applies as an upper bound).
    #[cfg(test)]
    #[must_use]
    pub const fn with_nodes(mut self, nodes: u64) -> Self {
        self.nodes = Some(nodes);
        self
    }

    #[must_use]
    pub const fn with_lines(mut self, lines: usize) -> Self {
        self.lines = lines;
        self
    }

    #[must_use]
    pub const fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
}

/// Runs the calling search thread below the priority of the window's thread, so that the window
/// keeps responding even when the search uses every logical processor.
#[cfg(windows)]
#[allow(unsafe_code, reason = "FFI calls to Win32, see the SAFETY comment below")]
fn lower_thread_priority() {
    use std::ffi::c_void;

    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
    }

    // SAFETY: `GetCurrentThread` returns a pseudo handle that is always valid for the calling
    // thread and needs no closing; `SetThreadPriority` only reads its arguments. If it fails,
    // the thread simply keeps its priority.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

#[cfg(not(windows))]
const fn lower_thread_priority() {}

impl ChessEngine {
    /// Runs one search thread to completion; thread 0 tells the others to stop when it is done.
    fn run_thread(
        shared: &SharedSearch<'_>,
        pos: &Chess,
        root_hash: u64,
        id: usize,
        limits: (i32, usize),
    ) -> (RootOutcome, u64) {
        lower_thread_priority();
        let mut searcher = Searcher::new(shared, id);
        let outcome = searcher.iterate(pos, root_hash, limits.0, limits.1);
        if id == 0 {
            shared.done.store(true, Ordering::Relaxed);
        }
        (outcome, searcher.nodes)
    }

    pub fn with_options(max_think_time: Duration, tt: Arc<Tt>, threads: usize) -> Self {
        Self {
            max_think_time,
            tt,
            threads: threads.clamp(1, MAX_SEARCH_THREADS),
            max_depth: MAX_DEPTH,
            max_nodes: u64::MAX,
            multi_pv: 1,
        }
    }

    /// Limits the iterative deepening to `depth` plies (at least 1).
    #[cfg(test)]
    #[must_use]
    pub const fn with_max_depth(mut self, depth: i32) -> Self {
        self.max_depth = if depth < 1 {
            1
        } else if depth > MAX_DEPTH {
            MAX_DEPTH
        } else {
            depth
        };
        self
    }

    /// Stops every thread after `nodes` nodes.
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

    /// Full search. The search ends when the time limit is reached, when
    /// `stop` becomes true, or when the result is certain.
    #[cfg(test)]
    pub fn search(&self, pos: &Chess, stop: &AtomicBool) -> SearchResult {
        self.search_with_progress(pos, stop, None)
    }

    /// Like `search`, and tells `progress` what has been found after every completed depth.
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
        let shared = SharedSearch {
            tt: &self.tt,
            stop,
            done: AtomicBool::new(false),
            deadline: start + self.max_think_time,
            max_nodes: self.max_nodes,
            progress,
        };
        let root_hash = hash_position(pos);

        // Every search thread gets a generous stack: the recursion is up to `MAX_PLY` plies deep.
        // Only the main thread looks for several lines, the others just fill the table.
        let (max_depth, multi_pv) = (self.max_depth, self.multi_pv);
        let mut outcomes = std::thread::scope(|scope| {
            let spawn = |id: usize| {
                let shared = &shared;
                let limits = (max_depth, if id == 0 { multi_pv } else { 1 });
                std::thread::Builder::new()
                    .name(format!("engine-{id}"))
                    .stack_size(SEARCH_STACK_BYTES)
                    .spawn_scoped(scope, move || {
                        Self::run_thread(shared, pos, root_hash, id, limits)
                    })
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
                |_| Some(Self::run_thread(&shared, pos, root_hash, 0, (max_depth, multi_pv))),
                |handle| handle.join().ok(),
            );
            let mut outcomes: Vec<(RootOutcome, u64)> = main_result.into_iter().collect();
            outcomes.extend(helpers.into_iter().filter_map(|h| h.join().ok()));
            outcomes
        });

        let nodes = outcomes.iter().map(|(_, n)| n).sum();
        // The main thread's result stands, unless it was cut short while a helper had
        // completed a deeper iteration (only with a single line: the helpers have no others).
        let mut chosen = 0;
        if multi_pv == 1 {
            for (i, (outcome, _)) in outcomes.iter().enumerate() {
                let deepest = outcomes.get(chosen).map_or(0, |(o, _)| o.completed_depth);
                if outcome.completed_depth > deepest {
                    chosen = i;
                }
            }
        }
        let outcome = if chosen < outcomes.len() {
            outcomes.swap_remove(chosen).0
        } else {
            RootOutcome { lines: Vec::new(), completed_depth: 0 }
        };

        let line_of = |&(m, score): &(Move, i32)| Line {
            score: Score::from_search(score),
            pv: extract_pv(&self.tt, pos, m, root_hash),
        };
        let mut lines = outcome.lines.iter().map(line_of);
        let best = lines.next();
        let alternatives: Vec<Line> = lines.collect();
        let best_move =
            outcome.lines.first().map(|&(m, _)| m).or_else(|| pos.legal_moves().first().copied());

        SearchResult {
            best_move,
            score: best.as_ref().map_or(Score::Cp(0), |line| line.score),
            depth: u32::try_from(outcome.completed_depth.max(0)).unwrap_or(0),
            nodes,
            elapsed: start.elapsed(),
            pv: best.map(|line| line.pv).unwrap_or_default(),
            alternatives,
            stats: SearchStats::default(),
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

/// Opening, middlegame, endgame and tactical positions shared by the tests, the bench and the
/// strength measurement.
#[cfg(test)]
pub const TEST_FENS: [&str; 12] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 0 1",
    "2rq1rk1/pp1bppbp/3p1np1/8/2PNP3/2N1BP2/PP1Q2PP/2KR1B1R w - - 0 1",
    "r2q1rk1/ppp2ppp/2n1bn2/2bpp3/4P3/2PP1N2/PPQNBPPP/R1B2RK1 b - - 0 9",
    "8/8/4kpp1/3p1b2/p6P/2B5/6P1/6K1 b - - 0 47",
    "6k1/5pp1/7p/8/3q4/6P1/5P1P/3Q2K1 w - - 0 1",
    "rnbqkb1r/pp2pppp/3p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R b KQkq - 2 5",
];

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
        assert_eq!(result.score.mate_in(), Some(1));
    }

    #[test]
    fn test_finds_mate_in_two() {
        // Verified with an independent brute-force solver: forced mate in 2.
        let pos = position("2k4K/8/8/8/8/8/Q2R4/8 w - - 0 1");
        let engine = engine_ms(3000);
        let result = engine.search(&pos, &AtomicBool::new(false));
        assert_eq!(result.score.mate_in(), Some(2), "unexpected result: {result:?}");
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

    /// Fixed-depth, single-thread benchmark of the built-in engine. The node total is
    /// deterministic, so it doubles as a signature: a change that does not alter the search
    /// tree must keep it, and one that does shows up as a different number.
    /// Run it with `cargo bench-engine`.
    #[test]
    #[ignore = "benchmark: run with `cargo bench-engine`"]
    #[allow(clippy::cast_precision_loss, reason = "the numbers are only printed")]
    fn bench_engine() {
        // `BENCH_DEPTH`, `BENCH_TT_MB` and `BENCH_THREADS` change the depth, the table size and the
        // number of threads (default: 12, 64, 1). With `BENCH_SHARED_TT=1` one table serves all
        // the positions, as in the program, where the table lives from one search to the next.
        let from_env = |name: &str, default: usize| {
            std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
        };
        let bench_depth = i32::try_from(from_env("BENCH_DEPTH", 12)).unwrap_or(12);
        let bench_tt_mb = from_env("BENCH_TT_MB", 64);
        let bench_threads = from_env("BENCH_THREADS", 1);
        let shared_tt = Arc::new(Tt::new(bench_tt_mb));
        let shared = from_env("BENCH_SHARED_TT", 0) == 1;
        // With `BENCH_MOVETIME_MS` every position is searched for that long instead of to a
        // fixed depth, and the depths reached are added up: deeper in the same time is better.
        let movetime = std::env::var("BENCH_MOVETIME_MS").ok().and_then(|v| v.parse::<u64>().ok());
        let mut depth_sum = 0u64;

        let (mut total_nodes, mut total_secs) = (0u64, 0f64);
        for fen in TEST_FENS {
            let engine = ChessEngine::with_options(
                movetime.map_or(Duration::from_secs(600), Duration::from_millis),
                if shared { Arc::clone(&shared_tt) } else { Arc::new(Tt::new(bench_tt_mb)) },
                bench_threads,
            )
            .with_max_depth(bench_depth);
            let result = engine.search(&position(fen), &AtomicBool::new(false));
            let secs = result.elapsed.as_secs_f64();
            println!(
                "depth {:>2} nodes {:>9} {:>7.0} knps  {fen}",
                result.depth,
                result.nodes,
                result.nodes as f64 / secs / 1000.0
            );
            total_nodes += result.nodes;
            total_secs += secs;
            depth_sum += u64::from(result.depth);
        }
        println!(
            "BENCH nodes {total_nodes} time {total_secs:.2}s nps {:.0} depth_sum {depth_sum}",
            total_nodes as f64 / total_secs
        );
    }

    /// Positions met while playing pseudo-random moves from each of the bench positions.
    fn sample_positions() -> Vec<Chess> {
        let mut positions = Vec::new();
        for (n, fen) in TEST_FENS.iter().enumerate() {
            let mut pos = position(fen);
            let mut seed = 0x9E37_79B9_7F4A_7C15_u64 ^ (n as u64);
            for _ in 0..160 {
                positions.push(pos.clone());
                let moves = pos.legal_moves();
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let pick = usize::try_from(seed >> 40).unwrap_or(0) % moves.len().max(1);
                let Some(&m) = moves.get(pick) else { break };
                pos.play_unchecked(m);
            }
        }
        positions
    }

    #[test]
    fn test_quiet_gives_check_matches_playing_the_move() {
        let (mut checked, mut checks) = (0u32, 0u32);
        for pos in sample_positions() {
            for &m in &pos.legal_moves() {
                if let Some(gives_check) = quiet_gives_check(&pos, m) {
                    assert_eq!(gives_check, child_of(&pos, m).is_check(), "{pos:?}: {m:?}");
                    checked += 1;
                    checks += u32::from(gives_check);
                }
            }
        }
        assert!(checked > 2000, "only {checked} quiet moves were compared");
        assert!(checks > 50, "only {checks} checking moves were compared");
    }

    #[test]
    fn test_pawn_cache_gives_the_same_evaluation() {
        // One cache for all positions: hits, misses and replacements are all exercised.
        let mut cache = PawnCache::new();
        let positions = sample_positions();
        for pos in &positions {
            let expected = evaluate_board(pos.board(), None);
            assert_eq!(evaluate_board(pos.board(), Some(&mut cache)), expected, "{pos:?}");
            // The second time the entry is a hit.
            assert_eq!(evaluate_board(pos.board(), Some(&mut cache)), expected, "{pos:?}");
        }
        assert!(positions.len() > 1000);
    }

    #[test]
    fn test_score_from_the_search_encoding() {
        assert_eq!(Score::from_search(37), Score::Cp(37));
        assert_eq!(Score::from_search(-250), Score::Cp(-250));
        for n in 1..=6 {
            assert_eq!(Score::from_search(MATE - (2 * n - 1)), Score::Mate(n));
            assert_eq!(Score::from_search(-(MATE - (2 * n))), Score::Mate(-n));
            assert_eq!(Score::Mate(n).mate_in(), Some(n));
        }
        assert_eq!(Score::Cp(10).mate_in(), None);
    }

    #[test]
    fn test_score_rank_orders_every_score() {
        let ranked = [
            Score::Mate(-1),
            Score::Mate(-4),
            Score::Cp(-900),
            Score::Cp(0),
            Score::Cp(120),
            Score::Mate(5),
            Score::Mate(2),
        ];
        // Mated sooner is worse than mated later; a quicker mate is better than a slower one.
        assert!(Score::Mate(-1).rank() < Score::Mate(-4).rank());
        assert!(Score::Mate(-4).rank() < Score::Cp(-900).rank());
        assert!(Score::Mate(5).rank() < Score::Mate(2).rank());
        assert!(ranked.windows(2).skip(1).all(|w| w[0].rank() < w[1].rank()));
    }

    #[test]
    fn test_a_forced_move_still_gets_a_real_evaluation() {
        // White is in check from the rook and has exactly one legal move.
        let pos = position("8/4k3/8/8/8/3q4/K7/2r5 w - - 0 1");
        assert_eq!(pos.legal_moves().len(), 1);
        let started = Instant::now();
        let result = engine_ms(5000).search(&pos, &AtomicBool::new(false));
        assert!(started.elapsed() < Duration::from_secs(2), "took {:?}", started.elapsed());
        assert_eq!(result.best_move, pos.legal_moves().first().copied());
        assert!(result.depth >= 1 && result.nodes > 0, "{result:?}");
        assert_eq!(result.pv.first(), result.best_move.as_ref());
    }

    #[test]
    fn test_no_moves_only_in_a_finished_game() {
        let mated = position("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1");
        assert!(SearchResult::no_moves(&mated).is_some());
        assert!(SearchResult::no_moves(&Chess::default()).is_none());
        let result = engine_ms(200).search(&mated, &AtomicBool::new(false));
        assert!(result.best_move.is_none() && result.pv.is_empty());
    }

    #[test]
    fn test_several_lines_start_with_different_legal_moves() {
        let pos = Chess::default();
        let engine = engine_ms(600).with_multi_pv(3);
        let result = engine.search(&pos, &AtomicBool::new(false));
        assert_eq!(result.alternatives.len(), 2, "{result:?}");

        let mut firsts = vec![result.best_move.unwrap()];
        firsts.extend(result.alternatives.iter().map(|line| line.pv[0]));
        assert!(firsts.iter().all(|m| pos.legal_moves().contains(m)));
        firsts.sort_by_key(|&m| uci(m));
        firsts.dedup();
        assert_eq!(firsts.len(), 3, "the lines must start with different moves");

        // A single line has no alternatives.
        assert!(engine_ms(200).search(&pos, &AtomicBool::new(false)).alternatives.is_empty());
    }

    #[test]
    fn test_lines_never_exceed_the_legal_moves() {
        // Two legal moves, five lines asked for.
        let pos = position("7k/8/8/8/8/8/6q1/5K2 w - - 0 1");
        assert_eq!(pos.legal_moves().len(), 2);
        let result = engine_ms(300).with_multi_pv(5).search(&pos, &AtomicBool::new(false));
        assert_eq!(result.alternatives.len() + 1, pos.legal_moves().len());
    }

    #[test]
    fn test_progress_is_reported_once_per_completed_depth() {
        use std::sync::Mutex;
        let depths = Mutex::new(Vec::new());
        let on_progress = |progress: &Progress| {
            assert!(matches!(progress.pv.as_slice(), [_, ..]));
            depths.lock().unwrap().push(progress.depth);
        };
        let result = engine_ms(500).search_with_progress(
            &Chess::default(),
            &AtomicBool::new(false),
            Some(&on_progress),
        );
        let depths = depths.into_inner().unwrap();
        assert!(depths.len() >= 4, "{depths:?}");
        assert!(depths.windows(2).all(|w| w[0] < w[1]), "{depths:?}");
        assert!(depths.last().is_some_and(|&d| d <= result.depth.max(1) + 1));
    }

    #[test]
    fn test_node_limit_ends_the_search() {
        let engine = ChessEngine::with_options(Duration::from_secs(30), Arc::new(Tt::new(16)), 1)
            .with_max_nodes(60_000);
        let started = Instant::now();
        let result = engine.search(&Chess::default(), &AtomicBool::new(false));
        assert!(started.elapsed() < Duration::from_secs(10));
        assert!(result.best_move.is_some());
        assert!(result.nodes < 60_000 + 4096, "{} nodes", result.nodes);
    }

    #[test]
    fn test_table_size_follows_the_work_within_its_limits() {
        let size = |secs, threads| tt_mb_for(Duration::from_secs(secs), threads);
        // Short searches get the smallest table, long ones on many threads the largest.
        assert_eq!(size(1, 1), MIN_TT_MB);
        assert_eq!(size(1, 7), MIN_TT_MB);
        assert_eq!(size(10, 7), MAX_TT_MB);
        assert_eq!(size(600, 64), MAX_TT_MB);
        assert_eq!(tt_mb_for(Duration::ZERO, 0), MIN_TT_MB);
        for secs in 1..=40 {
            for threads in 1..=16 {
                let mb = size(secs, threads);
                assert!(mb.is_power_of_two() && (MIN_TT_MB..=MAX_TT_MB).contains(&mb));
                assert!(mb <= size(secs + 1, threads) && mb <= size(secs, threads + 1));
            }
        }
    }

    #[test]
    fn test_the_thread_count_of_a_search_is_kept_sane() {
        assert!(logical_threads() >= 1);
        let tt = || Arc::new(Tt::new(8));
        let think = Duration::from_millis(50);
        assert_eq!(ChessEngine::with_options(think, tt(), 0).threads, 1);
        assert_eq!(ChessEngine::with_options(think, tt(), 6).threads, 6);
        assert_eq!(ChessEngine::with_options(think, tt(), 100_000).threads, MAX_SEARCH_THREADS);
    }

    #[test]
    fn test_search_options_builders() {
        let options = SearchOptions::new(Duration::from_secs(2)).with_lines(3).with_threads(5);
        assert_eq!((options.lines, options.threads), (3, 5));
        assert_eq!(options.think, Duration::from_secs(2));
        let default = SearchOptions::new(Duration::from_secs(1));
        assert_eq!((default.lines, default.threads), (1, 1));
    }

    #[test]
    fn test_many_threads_find_the_same_mate() {
        // More threads than cores: the search must stay correct, whatever the machine.
        let pos = position("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
        let engine =
            ChessEngine::with_options(Duration::from_millis(600), Arc::new(Tt::new(8)), 24);
        let result = engine.search(&pos, &AtomicBool::new(false));
        assert_eq!(result.score.mate_in(), Some(1), "{result:?}");
        assert_eq!(uci(result.best_move.unwrap()), "d1d8");
    }
}
