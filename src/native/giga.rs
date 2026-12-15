//! The gigachess board (crates.io, MIT) as a board for the shared search.
//!
//! Gigachess moves are plain from/to/promotion words, and castling is written as the king taking
//! its own rook. The search wants flagged moves (capture, en passant, castling, double push) with
//! the king landing on its destination square, so every move is translated on the way in and out.

use crate::native::backend::SearchBoard;
use crate::native::eval::{CENTER_DISTANCE, EG_VALUE, MOP_UP_CLOSE, MOP_UP_EDGE, TEMPO};
use crate::native::movegen::{GEN_ALL, GEN_QUIET, GEN_TACTICAL, MoveList};
use crate::native::see::SEE_VALUE;
use crate::native::types::{Color, Move, Piece, PieceType, Square, flag};
use gigachess::attacks::{bishop_attacks, rook_attacks};
use gigachess::{Board, Color as GColor, Role, Square as GSquare};

#[derive(Clone, Copy)]
pub struct GigaPosition {
    board: Board,
    /// Piece on every square, kept in step with the board (the gigachess board has none).
    mailbox: [Option<Piece>; 64],
}

const ROLES: [Role; 6] =
    [Role::Pawn, Role::Knight, Role::Bishop, Role::Rook, Role::Queen, Role::King];

const fn gcolor(color: Color) -> GColor {
    match color {
        Color::White => GColor::White,
        Color::Black => GColor::Black,
    }
}

const fn from_gcolor(color: GColor) -> Color {
    match color {
        GColor::White => Color::White,
        GColor::Black => Color::Black,
    }
}

/// Raw index (`0..=63`) of a gigachess square; its inner byte is private since gigachess 0.5.
const fn square_index(sq: GSquare) -> u8 {
    sq.rank() * 8 + sq.file()
}

impl GigaPosition {
    pub fn from_fen(fen: &str) -> Result<Self, String> {
        let board = gigachess::fen::parse_fen(fen).map_err(|e| format!("{e:?}"))?;
        let mut mailbox = [None; 64];
        for (index, slot) in (0u8..).zip(mailbox.iter_mut()) {
            *slot = board
                .piece_at(GSquare::new(index))
                .map(|p| Piece::new(from_gcolor(p.color), PieceType::ALL[p.role.index()]));
        }
        Ok(Self { board, mailbox })
    }

    pub fn board(&self) -> &Board {
        &self.board
    }

    fn bb(&self, color: Color, piece_type: PieceType) -> u64 {
        self.board.piece_bb(gcolor(color), ROLES[piece_type.idx()])
    }

    /// A gigachess move as the search's flagged move.
    fn to_native(&self, raw: gigachess::Move) -> Move {
        let word = raw.0;
        let from = (word & 63) as u8;
        let mut to = ((word >> 6) & 63) as u8;
        let promotion = word >> 12;
        let Some(piece) = self.mailbox[usize::from(from)] else {
            return Move::NONE;
        };
        let target = self.mailbox[usize::from(to)];
        if piece.piece_type() == PieceType::King
            && target.is_some_and(|t| t.color() == piece.color())
        {
            let kingside = to > from;
            to = (from & !7) | if kingside { 6 } else { 2 };
            let kind = if kingside { flag::KING_CASTLE } else { flag::QUEEN_CASTLE };
            return Move::new(Square(from), Square(to), kind);
        }
        let capture = if target.is_some() { flag::CAPTURE } else { 0 };
        if promotion != 0 {
            let kind = flag::PROMO_KNIGHT - 1 + promotion;
            return Move::new(Square(from), Square(to), kind | capture);
        }
        if piece.piece_type() == PieceType::Pawn {
            if target.is_none() && (from & 7) != (to & 7) {
                return Move::new(Square(from), Square(to), flag::EN_PASSANT);
            }
            if (i16::from(from) - i16::from(to)).abs() == 16 {
                return Move::new(Square(from), Square(to), flag::DOUBLE_PUSH);
            }
        }
        Move::new(Square(from), Square(to), capture)
    }

    /// The search's move as a gigachess move.
    fn to_giga(mv: Move) -> gigachess::Move {
        let from = mv.from_sq().0;
        let mut to = mv.to_sq().0;
        if mv.is_castle() {
            to = (from & !7) | if mv.flags() == flag::KING_CASTLE { 7 } else { 0 };
        }
        let promotion = mv.promotion_piece().map(|p| ROLES[p.idx()]);
        gigachess::Move::new(GSquare::new(from), GSquare::new(to), promotion)
    }

    /// Pieces of `color` that cannot leave the line to their king, and the sliders pinning them.
    fn pins(&self, color: Color) -> (u64, u64) {
        let king = square_index(self.board.king_square(gcolor(color)));
        let them = color.flip();
        let occ = self.board.occupied();
        let diagonal = self.bb(them, PieceType::Bishop) | self.bb(them, PieceType::Queen);
        let straight = self.bb(them, PieceType::Rook) | self.bb(them, PieceType::Queen);
        let mut snipers = (diagonal & bishop_attacks(king, 0)) | (straight & rook_attacks(king, 0));
        let own = self.board.occ_color(gcolor(color));
        let (mut pinned, mut pinners) = (0u64, 0u64);
        while snipers != 0 {
            let sniper = snipers.trailing_zeros() as u8;
            snipers &= snipers - 1;
            let sniper_bit = 1u64 << sniper;
            let king_bit = 1u64 << king;
            let between = if (sniper & 7 == king & 7) || (sniper >> 3 == king >> 3) {
                rook_attacks(king, sniper_bit) & rook_attacks(sniper, king_bit)
            } else {
                bishop_attacks(king, sniper_bit) & bishop_attacks(sniper, king_bit)
            };
            let blockers = between & occ;
            if blockers != 0 && blockers & (blockers - 1) == 0 && blockers & own != 0 {
                pinned |= blockers;
                pinners |= sniper_bit;
            }
        }
        (pinned, pinners)
    }
}

impl SearchBoard for GigaPosition {
    #[inline(always)]
    fn hash(&self) -> u64 {
        self.board.zobrist()
    }

    #[inline(always)]
    fn side_to_move(&self) -> Color {
        from_gcolor(self.board.turn())
    }

    #[inline(always)]
    fn in_check(&self) -> bool {
        self.board.in_check()
    }

    #[inline(always)]
    fn halfmove_clock(&self) -> u16 {
        self.board.halfmove_clock()
    }

    #[inline(always)]
    fn piece_on(&self, sq: Square) -> Option<Piece> {
        self.mailbox[usize::from(sq.0)]
    }

    fn has_non_pawn_material(&self, color: Color) -> bool {
        let c = gcolor(color);
        [Role::Knight, Role::Bishop, Role::Rook, Role::Queen]
            .into_iter()
            .any(|role| self.board.piece_bb(c, role) != 0)
    }

    #[inline(always)]
    fn pawns(&self, color: Color) -> u64 {
        self.board.piece_bb(gcolor(color), Role::Pawn)
    }

    fn insufficient_material(&self) -> bool {
        let heavy = [Role::Pawn, Role::Rook, Role::Queen].into_iter().any(|role| {
            self.board.piece_bb(GColor::White, role) | self.board.piece_bb(GColor::Black, role) != 0
        });
        if heavy {
            return false;
        }
        let minors: u32 = [GColor::White, GColor::Black]
            .into_iter()
            .flat_map(|c| [Role::Knight, Role::Bishop].into_iter().map(move |r| (c, r)))
            .map(|(c, r)| self.board.piece_bb(c, r).count_ones())
            .sum();
        minors <= 1
    }

    #[inline(always)]
    fn make_move(&self, mv: Move) -> Self {
        let mut board = self.board;
        board.make_move_unchecked(Self::to_giga(mv));
        let mut mailbox = self.mailbox;
        let us = self.side_to_move();
        let (from, to) = (usize::from(mv.from_sq().0), usize::from(mv.to_sq().0));
        let moved = mailbox[from];
        mailbox[from] = None;
        if mv.is_en_passant() {
            mailbox[if us == Color::White { to - 8 } else { to + 8 }] = None;
        } else if mv.is_castle() {
            let rank = from & !7;
            let rook = Some(Piece::new(us, PieceType::Rook));
            let (rook_from, rook_to) = if mv.flags() == flag::KING_CASTLE {
                (rank + 7, rank + 5)
            } else {
                (rank, rank + 3)
            };
            mailbox[rook_from] = None;
            mailbox[rook_to] = rook;
        }
        mailbox[to] = mv.promotion_piece().map_or(moved, |p| Some(Piece::new(us, p)));
        Self { board, mailbox }
    }

    #[inline(always)]
    fn make_null_move(&self) -> Self {
        let mut board = self.board;
        // The search never passes while in check, the only case this refuses.
        let _ = board.make_null_move();
        Self { board, mailbox: self.mailbox }
    }

    fn generate<const MODE: u8>(&self, list: &mut MoveList) {
        for raw in &self.board.legal_moves() {
            let mv = self.to_native(*raw);
            if mv.is_none() {
                continue;
            }
            let tactical = mv.is_capture() || mv.is_promotion();
            let wanted = match MODE {
                GEN_ALL => true,
                GEN_TACTICAL => tactical,
                GEN_QUIET => !tactical,
                _ => false,
            };
            if wanted {
                list.push(mv);
            }
        }
    }

    fn see_ge(&self, mv: Move, threshold: i32) -> bool {
        if mv.is_castle() || mv.is_en_passant() || mv.is_promotion() {
            return 0 >= threshold;
        }
        let from = mv.from_sq();
        let to = mv.to_sq();
        let Some(attacker) = self.piece_on(from) else {
            return true;
        };
        let captured = self.piece_on(to).map_or(0, |p| SEE_VALUE[p.piece_type().idx()]);
        let mut swap = captured - threshold;
        if swap < 0 {
            return false;
        }
        swap = SEE_VALUE[attacker.piece_type().idx()] - swap;
        if swap <= 0 {
            return true;
        }

        let (from_bit, to_bit) = (1u64 << from.0, 1u64 << to.0);
        let mut occ = self.board.occupied() ^ from_bit ^ to_bit;
        let mut side = self.side_to_move();
        let attackers_of = |occ: u64| {
            self.board.attackers_to(to.0, GColor::White, occ)
                | self.board.attackers_to(to.0, GColor::Black, occ)
        };
        let mut attackers = attackers_of(occ);
        let any = |t: PieceType| self.bb(Color::White, t) | self.bb(Color::Black, t);
        let diagonal = any(PieceType::Bishop) | any(PieceType::Queen);
        let straight = any(PieceType::Rook) | any(PieceType::Queen);
        let mut result = 1i32;
        let pins = [self.pins(Color::White), self.pins(Color::Black)];

        loop {
            side = side.flip();
            attackers &= occ;
            let mut mine = attackers & self.board.occ_color(gcolor(side));
            let (pinned, pinners) = pins[side.idx()];
            if pinners & occ != 0 {
                mine &= !pinned;
            }
            if mine == 0 {
                break;
            }
            result ^= 1;

            let pick = |t: PieceType| mine & any(t);
            let (pawns, knights, bishops, rooks, queens) = (
                pick(PieceType::Pawn),
                pick(PieceType::Knight),
                pick(PieceType::Bishop),
                pick(PieceType::Rook),
                pick(PieceType::Queen),
            );
            let lowest = |bits: u64| bits.isolate_lowest_one();
            if pawns != 0 {
                swap = SEE_VALUE[PieceType::Pawn.idx()] - swap;
                if swap < result {
                    break;
                }
                occ ^= lowest(pawns);
                attackers |= bishop_attacks(to.0, occ) & diagonal;
            } else if knights != 0 {
                swap = SEE_VALUE[PieceType::Knight.idx()] - swap;
                if swap < result {
                    break;
                }
                occ ^= lowest(knights);
            } else if bishops != 0 {
                swap = SEE_VALUE[PieceType::Bishop.idx()] - swap;
                if swap < result {
                    break;
                }
                occ ^= lowest(bishops);
                attackers |= bishop_attacks(to.0, occ) & diagonal;
            } else if rooks != 0 {
                swap = SEE_VALUE[PieceType::Rook.idx()] - swap;
                if swap < result {
                    break;
                }
                occ ^= lowest(rooks);
                attackers |= rook_attacks(to.0, occ) & straight;
            } else if queens != 0 {
                swap = SEE_VALUE[PieceType::Queen.idx()] - swap;
                if swap < result {
                    break;
                }
                occ ^= lowest(queens);
                attackers |=
                    (bishop_attacks(to.0, occ) & diagonal) | (rook_attacks(to.0, occ) & straight);
            } else {
                let opponent_left = attackers & !self.board.occ_color(gcolor(side)) != 0;
                return if opponent_left { (result ^ 1) != 0 } else { result != 0 };
            }
        }
        result != 0
    }

    fn bare_king_eval(&self) -> Option<i32> {
        for strong in Color::ALL {
            let weak = strong.flip();
            let weak_has_only_king =
                self.board.occ_color(gcolor(weak)) == self.bb(weak, PieceType::King);
            let heavy = self.bb(strong, PieceType::Rook) | self.bb(strong, PieceType::Queen) != 0;
            if !weak_has_only_king || !heavy {
                continue;
            }
            let mut material = 0i32;
            for piece_type in [
                PieceType::Pawn,
                PieceType::Knight,
                PieceType::Bishop,
                PieceType::Rook,
                PieceType::Queen,
            ] {
                material +=
                    EG_VALUE[piece_type.idx()] * self.bb(strong, piece_type).count_ones() as i32;
            }
            let weak_king = self.board.king_square(gcolor(weak));
            let strong_king = self.board.king_square(gcolor(strong));
            let (wf, wr) = (i32::from(weak_king.file()), i32::from(weak_king.rank()));
            let (sf, sr) = (i32::from(strong_king.file()), i32::from(strong_king.rank()));
            let edge = CENTER_DISTANCE[wf as usize] + CENTER_DISTANCE[wr as usize];
            let close = 14 - ((wf - sf).abs() + (wr - sr).abs());
            let score = material + MOP_UP_EDGE * edge + MOP_UP_CLOSE * close;
            return Some(if self.side_to_move() == strong {
                score + TEMPO
            } else {
                -score + TEMPO
            });
        }
        None
    }

    fn classical_eval(&self) -> i32 {
        crate::native::board::Position::from_fen(&self.fen())
            .map_or(0, |pos| crate::native::eval::evaluate(&pos))
    }

    fn fen(&self) -> String {
        self.board.to_fen()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::TEST_FENS;
    use crate::native::board::Position;
    use crate::native::movegen::legal_moves;
    use crate::native::see::see_ge;

    fn sorted(list: &MoveList) -> Vec<u16> {
        let mut raw: Vec<u16> = list.iter().map(|m| m.raw()).collect();
        raw.sort_unstable();
        raw
    }

    /// Everything the search asks of a board has to agree between the two implementations.
    fn assert_same(native: &Position, giga: &GigaPosition, context: &str) {
        assert_eq!(giga.hash(), giga.board.zobrist_full(), "incremental hash, {context}");
        assert_eq!(native.in_check(), giga.in_check(), "check, {context}");
        assert_eq!(native.side_to_move(), giga.side_to_move(), "side, {context}");
        assert_eq!(native.halfmove_clock(), giga.halfmove_clock(), "halfmove clock, {context}");
        assert_eq!(native.insufficient_material(), giga.insufficient_material(), "{context}");
        for color in Color::ALL {
            assert_eq!(native.has_non_pawn_material(color), giga.has_non_pawn_material(color));
        }
        assert_eq!(native.bare_king_eval(), giga.bare_king_eval(), "mop-up, {context}");
        for index in 0..64u8 {
            assert_eq!(native.piece_on(Square(index)), giga.piece_on(Square(index)), "{context}");
        }

        let theirs = legal_moves(native);
        let mut ours = MoveList::new();
        giga.generate::<GEN_ALL>(&mut ours);
        assert_eq!(sorted(&theirs), sorted(&ours), "legal moves, {context}");

        let (mut tactical, mut quiet) = (MoveList::new(), MoveList::new());
        giga.generate::<GEN_TACTICAL>(&mut tactical);
        giga.generate::<GEN_QUIET>(&mut quiet);
        assert_eq!(tactical.len() + quiet.len(), ours.len(), "{context}");
        let (mut native_tactical, mut native_quiet) = (MoveList::new(), MoveList::new());
        crate::native::movegen::generate::<GEN_TACTICAL>(native, &mut native_tactical);
        crate::native::movegen::generate::<GEN_QUIET>(native, &mut native_quiet);
        assert_eq!(sorted(&native_tactical), sorted(&tactical), "tactical moves, {context}");
        assert_eq!(sorted(&native_quiet), sorted(&quiet), "quiet moves, {context}");

        for &mv in theirs.iter() {
            for threshold in [-200, -1, 0, 1, 100, 300] {
                assert_eq!(
                    see_ge(native, mv, threshold),
                    giga.see_ge(mv, threshold),
                    "SEE of {mv} >= {threshold}, {context}"
                );
            }
        }
    }

    #[test]
    fn test_the_gigachess_board_agrees_with_the_native_board() {
        for fen in TEST_FENS {
            let native = Position::from_fen(fen).expect("valid FEN");
            let giga = GigaPosition::from_fen(fen).expect("valid FEN");
            assert_same(&native, &giga, fen);
        }
    }

    #[test]
    fn test_random_games_keep_the_gigachess_board_in_step() {
        let mut seed = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..30 {
            let mut native = Position::startpos();
            let mut giga = GigaPosition::from_fen(&native.to_fen()).expect("valid FEN");
            for ply in 0..160 {
                let moves = legal_moves(&native);
                if moves.is_empty() {
                    break;
                }
                assert_same(&native, &giga, &format!("{} (ply {ply})", native.to_fen()));
                // A pass when the side to move is not in check: both boards must agree on it.
                if !native.in_check() {
                    let passed_native = native.make_null_move();
                    let passed_giga = giga.make_null_move();
                    assert_eq!(passed_giga.hash(), passed_giga.board.zobrist_full());
                    assert_eq!(passed_native.in_check(), passed_giga.in_check());
                }
                let pick = usize::try_from(next() % moves.len() as u64).unwrap_or(0);
                let mv = moves[pick];
                native = native.make_move(mv);
                giga = giga.make_move(mv);
            }
        }
    }
}
