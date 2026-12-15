//! What the search needs from a board. The native board implements it directly; `giga` adapts
//! the gigachess board to it, so both engines run the same search and the same NNUE.

use crate::native::board::Position;
use crate::native::eval;
use crate::native::movegen::{self, GEN_ALL, MoveList};
use crate::native::see;
use crate::native::types::{Color, Move, Piece, PieceType, Square};

pub trait SearchBoard: Copy + Send + Sync + 'static {
    fn hash(&self) -> u64;
    fn side_to_move(&self) -> Color;
    fn in_check(&self) -> bool;
    fn halfmove_clock(&self) -> u16;
    fn piece_on(&self, sq: Square) -> Option<Piece>;
    fn has_non_pawn_material(&self, color: Color) -> bool;
    /// The pawns of `color` as a bitboard (key of the correction history).
    fn pawns(&self, color: Color) -> u64;
    fn insufficient_material(&self) -> bool;
    /// The board after `mv`, which must be legal here.
    fn make_move(&self, mv: Move) -> Self;
    /// Does the legal move `mv` give check? (The default plays it to find out.)
    fn gives_check(&self, mv: Move) -> bool {
        self.make_move(mv).in_check()
    }
    /// The board after the side to move passes.
    fn make_null_move(&self) -> Self;
    /// Legal moves of one kind (`GEN_ALL`, `GEN_TACTICAL`, ...), appended to `list`.
    fn generate<const MODE: u8>(&self, list: &mut MoveList);
    /// Static exchange evaluation: does `mv` gain at least `threshold`?
    fn see_ge(&self, mv: Move, threshold: i32) -> bool;
    /// Mop-up evaluation when one side has only a king and the other a rook or queen.
    fn bare_king_eval(&self) -> Option<i32>;
    /// Hand-written evaluation, used only when no network is loaded.
    fn classical_eval(&self) -> i32;

    fn legal_moves(&self) -> MoveList {
        let mut list = MoveList::new();
        self.generate::<GEN_ALL>(&mut list);
        list
    }
    /// The position as FEN (only for diagnostics).
    fn fen(&self) -> String;
}

impl SearchBoard for Position {
    #[inline(always)]
    fn hash(&self) -> u64 {
        Position::hash(self)
    }
    #[inline(always)]
    fn side_to_move(&self) -> Color {
        Position::side_to_move(self)
    }
    #[inline(always)]
    fn in_check(&self) -> bool {
        Position::in_check(self)
    }
    #[inline(always)]
    fn halfmove_clock(&self) -> u16 {
        Position::halfmove_clock(self)
    }
    #[inline(always)]
    fn piece_on(&self, sq: Square) -> Option<Piece> {
        Position::piece_on(self, sq)
    }
    #[inline(always)]
    fn has_non_pawn_material(&self, color: Color) -> bool {
        Position::has_non_pawn_material(self, color)
    }
    #[inline(always)]
    fn pawns(&self, color: Color) -> u64 {
        self.pieces(color, PieceType::Pawn).0
    }
    #[inline(always)]
    fn insufficient_material(&self) -> bool {
        Position::insufficient_material(self)
    }
    #[inline(always)]
    fn make_move(&self, mv: Move) -> Self {
        Position::make_move(self, mv)
    }
    #[inline(always)]
    fn gives_check(&self, mv: Move) -> bool {
        Position::gives_check(self, mv)
    }
    #[inline(always)]
    fn make_null_move(&self) -> Self {
        Position::make_null_move(self)
    }
    #[inline(always)]
    fn generate<const MODE: u8>(&self, list: &mut MoveList) {
        movegen::generate::<MODE>(self, list);
    }
    #[inline(always)]
    fn see_ge(&self, mv: Move, threshold: i32) -> bool {
        see::see_ge(self, mv, threshold)
    }
    #[inline(always)]
    fn bare_king_eval(&self) -> Option<i32> {
        eval::bare_king_eval(self)
    }
    fn classical_eval(&self) -> i32 {
        eval::evaluate(self)
    }
    fn fen(&self) -> String {
        self.to_fen()
    }
}
