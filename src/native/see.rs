use crate::native::attacks::{between, bishop_attacks, rook_attacks};
use crate::native::bitboard::Bitboard;
use crate::native::board::Position;
use crate::native::types::{Color, Move, PieceType};

pub const SEE_VALUE: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

fn pin_info(pos: &Position, color: Color) -> (Bitboard, Bitboard) {
    let king = pos.king_square(color);
    let them = !color;
    let occ = pos.occupied();
    let snipers = ((pos.pieces(them, PieceType::Bishop) | pos.pieces(them, PieceType::Queen))
        & bishop_attacks(king, Bitboard::EMPTY))
        | ((pos.pieces(them, PieceType::Rook) | pos.pieces(them, PieceType::Queen))
            & rook_attacks(king, Bitboard::EMPTY));
    let mut pinned = Bitboard::EMPTY;
    let mut pinners = Bitboard::EMPTY;
    for sniper in snipers {
        let blockers = between(king, sniper) & occ;
        if blockers.any() && !blockers.more_than_one() && (blockers & pos.color_bb(color)).any() {
            pinned |= blockers;
            pinners |= sniper.bb();
        }
    }
    (pinned, pinners)
}

pub fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    if mv.is_castle() || mv.is_en_passant() || mv.is_promotion() {
        return 0 >= threshold;
    }

    let from = mv.from_sq();
    let to = mv.to_sq();
    let Some(attacker) = pos.piece_on(from) else {
        return true;
    };

    let captured = pos.piece_on(to).map_or(0, |p| SEE_VALUE[p.piece_type().idx()]);
    let mut swap = captured - threshold;
    if swap < 0 {
        return false;
    }
    swap = SEE_VALUE[attacker.piece_type().idx()] - swap;
    if swap <= 0 {
        return true;
    }

    let mut occ = pos.occupied() ^ from.bb() ^ to.bb();
    let mut side = pos.side_to_move();
    let mut attackers = pos.attackers_to(to, occ);
    let diagonal = pos.piece_bb(PieceType::Bishop) | pos.piece_bb(PieceType::Queen);
    let straight = pos.piece_bb(PieceType::Rook) | pos.piece_bb(PieceType::Queen);
    let mut result = 1i32;
    // Pins are worked out only for a side that really has a recapture to make, and once.
    let mut pins: [Option<(Bitboard, Bitboard)>; 2] = [None, None];

    loop {
        side = !side;
        attackers &= occ;
        let mut mine = attackers & pos.color_bb(side);
        if mine.is_empty() {
            break;
        }
        let (pinned, pinners) = *pins[side.idx()].get_or_insert_with(|| pin_info(pos, side));
        if (pinners & occ).any() {
            mine &= !pinned;
        }
        if mine.is_empty() {
            break;
        }
        result ^= 1;

        let pawns = mine & pos.piece_bb(PieceType::Pawn);
        let knights = mine & pos.piece_bb(PieceType::Knight);
        let bishops = mine & pos.piece_bb(PieceType::Bishop);
        let rooks = mine & pos.piece_bb(PieceType::Rook);
        let queens = mine & pos.piece_bb(PieceType::Queen);

        if pawns.any() {
            swap = SEE_VALUE[PieceType::Pawn.idx()] - swap;
            if swap < result {
                break;
            }
            occ ^= pawns.lsb().bb();
            attackers |= bishop_attacks(to, occ) & diagonal;
        } else if knights.any() {
            swap = SEE_VALUE[PieceType::Knight.idx()] - swap;
            if swap < result {
                break;
            }
            occ ^= knights.lsb().bb();
        } else if bishops.any() {
            swap = SEE_VALUE[PieceType::Bishop.idx()] - swap;
            if swap < result {
                break;
            }
            occ ^= bishops.lsb().bb();
            attackers |= bishop_attacks(to, occ) & diagonal;
        } else if rooks.any() {
            swap = SEE_VALUE[PieceType::Rook.idx()] - swap;
            if swap < result {
                break;
            }
            occ ^= rooks.lsb().bb();
            attackers |= rook_attacks(to, occ) & straight;
        } else if queens.any() {
            swap = SEE_VALUE[PieceType::Queen.idx()] - swap;
            if swap < result {
                break;
            }
            occ ^= queens.lsb().bb();
            attackers |= (bishop_attacks(to, occ) & diagonal) | (rook_attacks(to, occ) & straight);
        } else {
            let opponent_left = (attackers & !pos.color_bb(side)).any();
            return if opponent_left { (result ^ 1) != 0 } else { result != 0 };
        }
    }

    result != 0
}
