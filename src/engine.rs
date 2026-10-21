use shakmaty::{Board, Chess, Color, Move, Piece, Position, Role};
use std::time::{Duration, Instant};

/// Piece values for static evaluation (in centipawns)
const PAWN_VALUE: i32 = 100;
const KNIGHT_VALUE: i32 = 320;
const BISHOP_VALUE: i32 = 330;
const ROOK_VALUE: i32 = 500;
const QUEEN_VALUE: i32 = 900;
const KING_VALUE: i32 = 20000;

/// Piece-Square Tables (from White's perspective, A1 is index 0 or board rank 1, file A)
/// Flipped for Black.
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
const KING_MIDGAME_PST: [i32; 64] = [
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -10,-20,-20,-20,-20,-20,-20,-10,
     20, 20,  0,  0,  0,  0, 20, 20,
     20, 30, 10,  0,  0, 10, 30, 20,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PositionValidationError {
    MissingWhiteKing,
    MissingBlackKing,
    MultipleWhiteKings,
    MultipleBlackKings,
    TooManyPawns(Color),
    TooManyQueens(Color),
    TooManyRooks(Color),
    TooManyKnights(Color),
    TooManyBishops(Color),
}

impl std::fmt::Display for PositionValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingWhiteKing => write!(f, "Position must have exactly 1 White King!"),
            Self::MissingBlackKing => write!(f, "Position must have exactly 1 Black King!"),
            Self::MultipleWhiteKings => write!(f, "Multiple White Kings on board!"),
            Self::MultipleBlackKings => write!(f, "Multiple Black Kings on board!"),
            Self::TooManyPawns(c) => write!(f, "Too many pawns from palette for {:?}", c),
            Self::TooManyQueens(c) => write!(f, "Too many queens from palette for {:?}", c),
            Self::TooManyRooks(c) => write!(f, "Too many rooks from palette for {:?}", c),
            Self::TooManyKnights(c) => write!(f, "Too many knights from palette for {:?}", c),
            Self::TooManyBishops(c) => write!(f, "Too many bishops from palette for {:?}", c),
        }
    }
}

/// Validation for position kings count
pub fn validate_kings(board: &Board) -> Result<(), PositionValidationError> {
    let mut white_kings = 0u8;
    let mut black_kings = 0u8;

    for (_sq, piece) in board.iter() {
        if piece.role == Role::King {
            match piece.color {
                Color::White => white_kings += 1,
                Color::Black => black_kings += 1,
            }
        }
    }

    if white_kings == 0 {
        return Err(PositionValidationError::MissingWhiteKing);
    }
    if white_kings > 1 {
        return Err(PositionValidationError::MultipleWhiteKings);
    }
    if black_kings == 0 {
        return Err(PositionValidationError::MissingBlackKing);
    }
    if black_kings > 1 {
        return Err(PositionValidationError::MultipleBlackKings);
    }

    Ok(())
}

/// Check whether placing a piece from the palette exceeds manual placement limits
pub fn can_place_from_palette(board: &Board, piece_to_place: Piece) -> Result<(), PositionValidationError> {
    let mut count = 0u8;
    for (_sq, piece) in board.iter() {
        if piece == piece_to_place {
            count += 1;
        }
    }

    let max_allowed = match piece_to_place.role {
        Role::King => 1,
        Role::Queen => 1,
        Role::Rook => 2,
        Role::Bishop => 2,
        Role::Knight => 2,
        Role::Pawn => 8,
    };

    if count >= max_allowed {
        match piece_to_place.role {
            Role::Pawn => Err(PositionValidationError::TooManyPawns(piece_to_place.color)),
            Role::Queen => Err(PositionValidationError::TooManyQueens(piece_to_place.color)),
            Role::Rook => Err(PositionValidationError::TooManyRooks(piece_to_place.color)),
            Role::Knight => Err(PositionValidationError::TooManyKnights(piece_to_place.color)),
            Role::Bishop => Err(PositionValidationError::TooManyBishops(piece_to_place.color)),
            Role::King => {
                if piece_to_place.color == Color::White {
                    Err(PositionValidationError::MultipleWhiteKings)
                } else {
                    Err(PositionValidationError::MultipleBlackKings)
                }
            }
        }
    } else {
        Ok(())
    }
}

/// Evaluates position relative to side to move
pub fn evaluate_position(pos: &Chess) -> i32 {
    let board = pos.board();
    let turn = pos.turn();

    let mut score = 0;

    for (sq, piece) in board.iter() {
        let piece_val = match piece.role {
            Role::Pawn => PAWN_VALUE,
            Role::Knight => KNIGHT_VALUE,
            Role::Bishop => BISHOP_VALUE,
            Role::Rook => ROOK_VALUE,
            Role::Queen => QUEEN_VALUE,
            Role::King => KING_VALUE,
        };

        let sq_idx = sq as usize;
        let pst_idx = if piece.color == Color::White {
            sq_idx
        } else {
            sq_idx ^ 56 // Flip rank for Black
        };

        let pst_val = match piece.role {
            Role::Pawn => PAWN_PST[pst_idx],
            Role::Knight => KNIGHT_PST[pst_idx],
            Role::Bishop => BISHOP_PST[pst_idx],
            Role::Rook => ROOK_PST[pst_idx],
            Role::Queen => QUEEN_PST[pst_idx],
            Role::King => KING_MIDGAME_PST[pst_idx],
        };

        let total_val = piece_val + pst_val;

        if piece.color == Color::White {
            score += total_val;
        } else {
            score -= total_val;
        }
    }

    if turn == Color::White {
        score
    } else {
        -score
    }
}

pub struct ChessEngine {
    max_think_time: Duration,
    nodes_visited: u64,
}

impl ChessEngine {
    pub fn new(think_time_secs: u64) -> Self {
        Self {
            max_think_time: Duration::from_secs(think_time_secs),
            nodes_visited: 0,
        }
    }

    /// Search best move using iterative deepening alpha-beta pruning
    pub fn search_best_move(&mut self, pos: &Chess) -> Option<Move> {
        let legal_moves = pos.legal_moves();
        if legal_moves.is_empty() {
            return None;
        }
        if legal_moves.len() == 1 {
            return Some(legal_moves[0].clone());
        }

        let start_time = Instant::now();
        let mut best_move = legal_moves[0].clone();
        self.nodes_visited = 0;

        // Iterative deepening from depth 1 to 64
        for depth in 1..=64 {
            if start_time.elapsed() >= self.max_think_time {
                break;
            }

            let mut current_best = best_move.clone();
            let mut alpha = -100_000;
            let beta = 100_000;

            let mut ordered_moves = legal_moves.clone();
            // Move ordering: put previous iteration's best move first
            if let Some(pos_idx) = ordered_moves.iter().position(|m| m == &best_move) {
                ordered_moves.swap(0, pos_idx);
            }

            let mut found_move = false;

            for m in ordered_moves {
                let next_pos = pos.clone().play(&m).unwrap();
                let score = -self.alpha_beta(&next_pos, depth - 1, -beta, -alpha, start_time);

                if start_time.elapsed() >= self.max_think_time {
                    break;
                }

                if score > alpha {
                    alpha = score;
                    current_best = m;
                    found_move = true;
                }
            }

            if found_move {
                best_move = current_best;
            }
        }

        Some(best_move)
    }

    fn alpha_beta(
        &mut self,
        pos: &Chess,
        depth: u32,
        mut alpha: i32,
        beta: i32,
        start_time: Instant,
    ) -> i32 {
        self.nodes_visited += 1;

        if depth == 0 || pos.is_game_over() {
            if pos.is_checkmate() {
                return -30000 - (depth as i32); // Prefer faster mate
            }
            if pos.is_stalemate() {
                return 0;
            }
            return evaluate_position(pos);
        }

        // Time check periodically
        if self.nodes_visited % 1024 == 0 && start_time.elapsed() >= self.max_think_time {
            return evaluate_position(pos);
        }

        let legal_moves = pos.legal_moves();
        if legal_moves.is_empty() {
            if pos.is_checkmate() {
                return -30000 - (depth as i32);
            }
            return 0;
        }

        for m in legal_moves {
            let next_pos = pos.clone().play(&m).unwrap();
            let score = -self.alpha_beta(&next_pos, depth - 1, -beta, -alpha, start_time);

            if score >= beta {
                return beta; // Cut-off
            }
            if score > alpha {
                alpha = score;
            }
        }

        alpha
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_initial_board_kings() {
        let chess = Chess::default();
        assert!(validate_kings(chess.board()).is_ok());
    }

    #[test]
    fn test_engine_finds_move() {
        let chess = Chess::default();
        let mut engine = ChessEngine::new(1);
        let best_move = engine.search_best_move(&chess);
        assert!(best_move.is_some());
    }
}
