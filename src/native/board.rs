use core::fmt;
use core::str::FromStr;

use crate::native::attacks::{
    bishop_attacks, king_attacks, knight_attacks, pawn_attacks, rook_attacks,
};
use crate::native::bitboard::Bitboard;
use crate::native::types::{Color, Move, Piece, PieceType, Square, flag};
use crate::native::zobrist::ZOBRIST;

pub const WHITE_KING_SIDE: u8 = 1;
pub const WHITE_QUEEN_SIDE: u8 = 2;
pub const BLACK_KING_SIDE: u8 = 4;
pub const BLACK_QUEEN_SIDE: u8 = 8;
pub const ALL_CASTLING: u8 = 15;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const NO_SQUARE: u8 = 64;

const fn build_castle_mask() -> [u8; 64] {
    let mut mask = [ALL_CASTLING; 64];
    mask[Square::A1.idx()] = ALL_CASTLING & !WHITE_QUEEN_SIDE;
    mask[Square::E1.idx()] = ALL_CASTLING & !(WHITE_KING_SIDE | WHITE_QUEEN_SIDE);
    mask[Square::H1.idx()] = ALL_CASTLING & !WHITE_KING_SIDE;
    mask[Square::A8.idx()] = ALL_CASTLING & !BLACK_QUEEN_SIDE;
    mask[Square::E8.idx()] = ALL_CASTLING & !(BLACK_KING_SIDE | BLACK_QUEEN_SIDE);
    mask[Square::H8.idx()] = ALL_CASTLING & !BLACK_KING_SIDE;
    mask
}

static CASTLE_MASK: [u8; 64] = build_castle_mask();

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FenError {
    MissingField(&'static str),
    Invalid(&'static str),
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FenError::MissingField(name) => write!(f, "FEN is missing the {name} field"),
            FenError::Invalid(reason) => write!(f, "invalid FEN: {reason}"),
        }
    }
}

impl std::error::Error for FenError {}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C, align(64))]
pub struct Position {
    pieces: [Bitboard; 6],
    colors: [Bitboard; 2],
    mailbox: [Option<Piece>; 64],
    hash: u64,
    fullmove: u16,
    halfmove: u16,
    side: Color,
    castling: u8,
    ep: u8,
}

impl Position {
    fn empty() -> Position {
        Position {
            pieces: [Bitboard::EMPTY; 6],
            colors: [Bitboard::EMPTY; 2],
            mailbox: [None; 64],
            hash: 0,
            fullmove: 1,
            halfmove: 0,
            side: Color::White,
            castling: 0,
            ep: NO_SQUARE,
        }
    }

    pub fn startpos() -> Position {
        match Position::from_fen(START_FEN) {
            Ok(pos) => pos,
            Err(_) => Position::empty(),
        }
    }

    #[inline(always)]
    pub fn side_to_move(&self) -> Color {
        self.side
    }

    #[inline(always)]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    #[inline(always)]
    pub fn castling(&self) -> u8 {
        self.castling
    }

    #[inline(always)]
    pub fn halfmove_clock(&self) -> u16 {
        self.halfmove
    }

    #[inline(always)]
    pub fn fullmove_number(&self) -> u16 {
        self.fullmove
    }

    #[inline(always)]
    pub fn ep_square(&self) -> Option<Square> {
        if self.ep == NO_SQUARE { None } else { Some(Square(self.ep)) }
    }

    #[inline(always)]
    pub fn piece_on(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.idx()]
    }

    #[inline(always)]
    pub fn pieces(&self, color: Color, piece_type: PieceType) -> Bitboard {
        self.pieces[piece_type.idx()] & self.colors[color.idx()]
    }

    #[inline(always)]
    pub fn piece_bb(&self, piece_type: PieceType) -> Bitboard {
        self.pieces[piece_type.idx()]
    }

    #[inline(always)]
    pub fn color_bb(&self, color: Color) -> Bitboard {
        self.colors[color.idx()]
    }

    #[inline(always)]
    pub fn occupied(&self) -> Bitboard {
        self.colors[0] | self.colors[1]
    }

    #[inline(always)]
    pub fn king_square(&self, color: Color) -> Square {
        self.pieces(color, PieceType::King).lsb()
    }

    #[inline(always)]
    pub fn attackers_to(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let pawns = (pawn_attacks(Color::White, sq) & self.pieces(Color::Black, PieceType::Pawn))
            | (pawn_attacks(Color::Black, sq) & self.pieces(Color::White, PieceType::Pawn));
        let knights = knight_attacks(sq) & self.pieces[PieceType::Knight.idx()];
        let kings = king_attacks(sq) & self.pieces[PieceType::King.idx()];
        let diagonal = self.pieces[PieceType::Bishop.idx()] | self.pieces[PieceType::Queen.idx()];
        let straight = self.pieces[PieceType::Rook.idx()] | self.pieces[PieceType::Queen.idx()];
        pawns
            | knights
            | kings
            | (bishop_attacks(sq, occ) & diagonal)
            | (rook_attacks(sq, occ) & straight)
    }

    #[inline(always)]
    pub fn attacked_by(&self, sq: Square, by: Color, occ: Bitboard) -> bool {
        let theirs = self.colors[by.idx()];
        let diagonal =
            (self.pieces[PieceType::Bishop.idx()] | self.pieces[PieceType::Queen.idx()]) & theirs;
        let straight =
            (self.pieces[PieceType::Rook.idx()] | self.pieces[PieceType::Queen.idx()]) & theirs;
        (pawn_attacks(by.flip(), sq) & self.pieces[PieceType::Pawn.idx()] & theirs).any()
            || (knight_attacks(sq) & self.pieces[PieceType::Knight.idx()] & theirs).any()
            || (king_attacks(sq) & self.pieces[PieceType::King.idx()] & theirs).any()
            || (bishop_attacks(sq, occ) & diagonal).any()
            || (rook_attacks(sq, occ) & straight).any()
    }

    #[inline(always)]
    pub fn checkers(&self) -> Bitboard {
        let king = self.king_square(self.side);
        self.attackers_to(king, self.occupied()) & self.colors[self.side.flip().idx()]
    }

    #[inline(always)]
    pub fn in_check(&self) -> bool {
        self.attacked_by(self.king_square(self.side), self.side.flip(), self.occupied())
    }

    /// Does the legal move `mv` give check? Worked out without playing it for every move that
    /// is not castling (direct check from the destination square, or a slider uncovered by the
    /// move, en passant and promotions included).
    #[inline(always)]
    pub fn gives_check(&self, mv: Move) -> bool {
        if mv.is_castle() {
            return self.make_move(mv).in_check();
        }
        let us = self.side;
        let king = self.king_square(us.flip());
        let (from, to) = (mv.from_sq(), mv.to_sq());
        let Some(moved) = self.piece_on(from) else {
            return false;
        };
        let landed = mv.promotion_piece().unwrap_or(moved.piece_type());
        let mut occ = (self.occupied() & !from.bb()) | to.bb();
        if mv.is_en_passant() {
            occ &= !to.offset(if us == Color::White { -8 } else { 8 }).bb();
        }
        let ours = self.colors[us.idx()];
        let queens = self.pieces[PieceType::Queen.idx()];
        let mut diagonal = (self.pieces[PieceType::Bishop.idx()] | queens) & ours & !from.bb();
        let mut straight = (self.pieces[PieceType::Rook.idx()] | queens) & ours & !from.bb();
        match landed {
            PieceType::Pawn => {
                if (pawn_attacks(us, to) & king.bb()).any() {
                    return true;
                }
            }
            PieceType::Knight => {
                if (knight_attacks(to) & king.bb()).any() {
                    return true;
                }
            }
            PieceType::Bishop => diagonal |= to.bb(),
            PieceType::Rook => straight |= to.bb(),
            PieceType::Queen => {
                diagonal |= to.bb();
                straight |= to.bb();
            }
            PieceType::King => {}
        }
        // A captured slider on `to` is gone: `ours` never contained it.
        (bishop_attacks(king, occ) & diagonal).any() || (rook_attacks(king, occ) & straight).any()
    }

    #[inline(always)]
    pub fn has_non_pawn_material(&self, color: Color) -> bool {
        let others = self.pieces[PieceType::Pawn.idx()] | self.pieces[PieceType::King.idx()];
        (self.colors[color.idx()] & !others).any()
    }

    pub fn insufficient_material(&self) -> bool {
        let heavy = self.pieces[PieceType::Pawn.idx()]
            | self.pieces[PieceType::Rook.idx()]
            | self.pieces[PieceType::Queen.idx()];
        if heavy.any() {
            return false;
        }
        let minors = self.pieces[PieceType::Knight.idx()] | self.pieces[PieceType::Bishop.idx()];
        minors.count() <= 1
    }

    #[inline(always)]
    fn put_piece(&mut self, piece: Piece, sq: Square) {
        let bit = sq.bb();
        self.pieces[piece.piece_type().idx()] |= bit;
        self.colors[piece.color().idx()] |= bit;
        self.mailbox[sq.idx()] = Some(piece);
        self.hash ^= ZOBRIST.piece_square[piece.idx()][sq.idx()];
    }

    #[inline(always)]
    fn remove_piece(&mut self, sq: Square) {
        if let Some(piece) = self.mailbox[sq.idx()] {
            let bit = sq.bb();
            self.pieces[piece.piece_type().idx()] ^= bit;
            self.colors[piece.color().idx()] ^= bit;
            self.mailbox[sq.idx()] = None;
            self.hash ^= ZOBRIST.piece_square[piece.idx()][sq.idx()];
        }
    }

    #[inline(always)]
    fn move_piece(&mut self, from: Square, to: Square) {
        if let Some(piece) = self.mailbox[from.idx()] {
            let bits = from.bb() | to.bb();
            self.pieces[piece.piece_type().idx()] ^= bits;
            self.colors[piece.color().idx()] ^= bits;
            self.mailbox[from.idx()] = None;
            self.mailbox[to.idx()] = Some(piece);
            self.hash ^= ZOBRIST.piece_square[piece.idx()][from.idx()]
                ^ ZOBRIST.piece_square[piece.idx()][to.idx()];
        }
    }

    pub fn compute_hash(&self) -> u64 {
        let mut hash = 0u64;
        for sq in self.occupied() {
            if let Some(piece) = self.mailbox[sq.idx()] {
                hash ^= ZOBRIST.piece_square[piece.idx()][sq.idx()];
            }
        }
        hash ^= ZOBRIST.castling[self.castling as usize];
        if self.ep != NO_SQUARE {
            hash ^= ZOBRIST.ep_file[(self.ep & 7) as usize];
        }
        if self.side == Color::Black {
            hash ^= ZOBRIST.side;
        }
        hash
    }

    pub fn is_consistent(&self) -> bool {
        let mut pieces = [Bitboard::EMPTY; 6];
        let mut colors = [Bitboard::EMPTY; 2];
        for (i, piece) in self.mailbox.iter().enumerate() {
            if let Some(piece) = piece {
                pieces[piece.piece_type().idx()] |= Square::from_idx(i).bb();
                colors[piece.color().idx()] |= Square::from_idx(i).bb();
            }
        }
        pieces == self.pieces
            && colors == self.colors
            && (self.colors[0] & self.colors[1]).is_empty()
            && self.hash == self.compute_hash()
    }

    pub fn make_move(&self, mv: Move) -> Position {
        let mut next = *self;
        next.apply_move(mv);
        next
    }

    fn apply_move(&mut self, mv: Move) {
        let us = self.side;
        let them = us.flip();
        let from = mv.from_sq();
        let to = mv.to_sq();
        let flags = mv.flags();
        let Some(piece) = self.mailbox[from.idx()] else {
            debug_assert!(false, "make_move from an empty square");
            return;
        };

        if self.ep != NO_SQUARE {
            self.hash ^= ZOBRIST.ep_file[(self.ep & 7) as usize];
            self.ep = NO_SQUARE;
        }

        if mv.is_capture() {
            let captured_sq = if flags == flag::EN_PASSANT {
                to.offset(if us == Color::White { -8 } else { 8 })
            } else {
                to
            };
            self.remove_piece(captured_sq);
        }

        match mv.promotion_piece() {
            Some(promoted) => {
                self.remove_piece(from);
                self.put_piece(Piece::new(us, promoted), to);
            }
            None => self.move_piece(from, to),
        }

        if flags == flag::KING_CASTLE {
            self.move_piece(to.offset(1), to.offset(-1));
        } else if flags == flag::QUEEN_CASTLE {
            self.move_piece(to.offset(-2), to.offset(1));
        }

        let new_castling = self.castling & CASTLE_MASK[from.idx()] & CASTLE_MASK[to.idx()];
        self.hash ^=
            ZOBRIST.castling[self.castling as usize] ^ ZOBRIST.castling[new_castling as usize];
        self.castling = new_castling;

        if flags == flag::DOUBLE_PUSH {
            let ep_sq = from.offset(if us == Color::White { 8 } else { -8 });
            if (pawn_attacks(us, ep_sq) & self.pieces(them, PieceType::Pawn)).any() {
                self.ep = ep_sq.0;
                self.hash ^= ZOBRIST.ep_file[ep_sq.file() as usize];
            }
        }

        if piece.piece_type() == PieceType::Pawn || mv.is_capture() {
            self.halfmove = 0;
        } else {
            self.halfmove = self.halfmove.saturating_add(1);
        }
        if us == Color::Black {
            self.fullmove = self.fullmove.saturating_add(1);
        }

        self.side = them;
        self.hash ^= ZOBRIST.side;
    }

    pub fn make_null_move(&self) -> Position {
        let mut next = *self;
        if next.ep != NO_SQUARE {
            next.hash ^= ZOBRIST.ep_file[(next.ep & 7) as usize];
            next.ep = NO_SQUARE;
        }
        next.halfmove = next.halfmove.saturating_add(1);
        next.side = next.side.flip();
        next.hash ^= ZOBRIST.side;
        next
    }

    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        let mut fields = fen.split_whitespace();
        let placement = fields.next().ok_or(FenError::MissingField("piece placement"))?;
        let side_field = fields.next().ok_or(FenError::MissingField("side to move"))?;
        let castling_field = fields.next().unwrap_or("-");
        let ep_field = fields.next().unwrap_or("-");
        let halfmove_field = fields.next().unwrap_or("0");
        let fullmove_field = fields.next().unwrap_or("1");

        let mut pos = Position::empty();

        let mut rank_count = 0usize;
        for (i, row) in placement.split('/').enumerate() {
            if i >= 8 {
                return Err(FenError::Invalid("more than eight ranks"));
            }
            let rank = 7 - i as u8;
            let mut file = 0u8;
            for ch in row.chars() {
                if let Some(digit) = ch.to_digit(10) {
                    if digit == 0 || digit > 8 {
                        return Err(FenError::Invalid("bad empty-square count"));
                    }
                    file += digit as u8;
                    if file > 8 {
                        return Err(FenError::Invalid("rank is wider than eight files"));
                    }
                } else if let Some(piece) = Piece::from_char(ch) {
                    if file >= 8 {
                        return Err(FenError::Invalid("rank is wider than eight files"));
                    }
                    pos.put_piece(piece, Square::new(file, rank));
                    file += 1;
                } else {
                    return Err(FenError::Invalid("unknown piece character"));
                }
            }
            if file != 8 {
                return Err(FenError::Invalid("rank does not cover eight files"));
            }
            rank_count += 1;
        }
        if rank_count != 8 {
            return Err(FenError::Invalid("fewer than eight ranks"));
        }

        pos.side = match side_field {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err(FenError::Invalid("side to move must be w or b")),
        };

        for color in Color::ALL {
            if pos.pieces(color, PieceType::King).count() != 1 {
                return Err(FenError::Invalid("each side needs exactly one king"));
            }
            if pos.pieces(color, PieceType::Pawn).count() > 8 {
                return Err(FenError::Invalid("more than eight pawns"));
            }
            if pos.color_bb(color).count() > 16 {
                return Err(FenError::Invalid("more than sixteen pieces"));
            }
        }
        if (pos.piece_bb(PieceType::Pawn) & (Bitboard::RANK_1 | Bitboard::RANK_8)).any() {
            return Err(FenError::Invalid("pawn on the first or last rank"));
        }
        if pos.attacked_by(pos.king_square(pos.side.flip()), pos.side, pos.occupied()) {
            return Err(FenError::Invalid("the side not to move is in check"));
        }

        let mut rights = 0u8;
        for ch in castling_field.chars() {
            match ch {
                'K' => rights |= WHITE_KING_SIDE,
                'Q' => rights |= WHITE_QUEEN_SIDE,
                'k' => rights |= BLACK_KING_SIDE,
                'q' => rights |= BLACK_QUEEN_SIDE,
                '-' => {}
                _ => return Err(FenError::Invalid("unknown castling character")),
            }
        }
        let home = |king: Square, rook: Square, color: Color| {
            pos.piece_on(king) == Some(Piece::new(color, PieceType::King))
                && pos.piece_on(rook) == Some(Piece::new(color, PieceType::Rook))
        };
        if !home(Square::E1, Square::H1, Color::White) {
            rights &= !WHITE_KING_SIDE;
        }
        if !home(Square::E1, Square::A1, Color::White) {
            rights &= !WHITE_QUEEN_SIDE;
        }
        if !home(Square::E8, Square::H8, Color::Black) {
            rights &= !BLACK_KING_SIDE;
        }
        if !home(Square::E8, Square::A8, Color::Black) {
            rights &= !BLACK_QUEEN_SIDE;
        }
        pos.castling = rights;

        if ep_field != "-" {
            let ep_sq =
                Square::parse(ep_field).ok_or(FenError::Invalid("bad en passant square"))?;
            let us = pos.side;
            let them = us.flip();
            let expected_rank = if us == Color::White { 5 } else { 2 };
            if ep_sq.rank() != expected_rank {
                return Err(FenError::Invalid("en passant square on the wrong rank"));
            }
            let pawn_sq = ep_sq.offset(if us == Color::White { -8 } else { 8 });
            let origin_sq = ep_sq.offset(if us == Color::White { 8 } else { -8 });
            let playable = pos.piece_on(pawn_sq) == Some(Piece::new(them, PieceType::Pawn))
                && pos.piece_on(ep_sq).is_none()
                && pos.piece_on(origin_sq).is_none()
                && (pawn_attacks(them, ep_sq) & pos.pieces(us, PieceType::Pawn)).any();
            if playable {
                pos.ep = ep_sq.0;
            }
        }

        pos.halfmove =
            halfmove_field.parse().map_err(|_| FenError::Invalid("bad halfmove clock"))?;
        pos.fullmove = fullmove_field
            .parse::<u16>()
            .map_err(|_| FenError::Invalid("bad fullmove number"))?
            .max(1);

        pos.hash = pos.compute_hash();
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::with_capacity(90);
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.mailbox[Square::new(file, rank).idx()] {
                    Some(piece) => {
                        if empty > 0 {
                            out.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        out.push(piece.to_char());
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                out.push((b'0' + empty) as char);
            }
            if rank > 0 {
                out.push('/');
            }
        }
        out.push(' ');
        out.push(if self.side == Color::White { 'w' } else { 'b' });
        out.push(' ');
        if self.castling == 0 {
            out.push('-');
        } else {
            for (bit, ch) in [
                (WHITE_KING_SIDE, 'K'),
                (WHITE_QUEEN_SIDE, 'Q'),
                (BLACK_KING_SIDE, 'k'),
                (BLACK_QUEEN_SIDE, 'q'),
            ] {
                if self.castling & bit != 0 {
                    out.push(ch);
                }
            }
        }
        out.push(' ');
        match self.ep_square() {
            Some(sq) => out.push_str(&sq.to_string()),
            None => out.push('-'),
        }
        out.push_str(&format!(" {} {}", self.halfmove, self.fullmove));
        out
    }
}

impl FromStr for Position {
    type Err = FenError;

    fn from_str(s: &str) -> Result<Position, FenError> {
        Position::from_fen(s)
    }
}

impl Default for Position {
    fn default() -> Position {
        Position::startpos()
    }
}

impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for rank in (0..8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8 {
                let ch = match self.mailbox[Square::new(file, rank).idx()] {
                    Some(piece) => piece.to_char(),
                    None => '.',
                };
                write!(f, "{ch} ")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "  a b c d e f g h")?;
        writeln!(f, "Fen: {}", self.to_fen())?;
        write!(f, "Key: {:016x}", self.hash)
    }
}
