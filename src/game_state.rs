use shakmaty::{Bitboard, Board, CastlingMode, Chess, Color, File, Piece, Rank, Role, Setup, Square};

use crate::engine::validate_kings;

const WHITE_KINGSIDE: usize = 0;
const WHITE_QUEENSIDE: usize = 1;
const BLACK_KINGSIDE: usize = 2;
const BLACK_QUEENSIDE: usize = 3;

/// Chess position and rules that are independent of the windowing toolkit and engine.
pub(crate) struct GameState {
    pub(crate) board: Board,
    pub(crate) turn: Color,
    pub(crate) last_move: Option<(Square, Square)>,
    pub(crate) castling: [bool; 4],
    pub(crate) ep_square: Option<Square>,
    pub(crate) mirrored: bool,
    pub(crate) selected_square: Option<Square>,
    pub(crate) selected_palette_piece: Option<Piece>,
}

impl Default for GameState {
    fn default() -> Self {
        Self {
            board: Board::default(),
            turn: Color::White,
            last_move: None,
            castling: [true; 4],
            ep_square: None,
            mirrored: false,
            selected_square: None,
            selected_palette_piece: None,
        }
    }
}

impl GameState {
    /// Color whose army stands on the 1st-rank side of the board.
    pub(crate) fn rank1_color(&self) -> Color {
        if self.mirrored { Color::Black } else { Color::White }
    }

    /// Treat mirrored positions as normal chess positions with colors swapped.
    pub(crate) fn swap_if_mirrored(&self, board: Board, turn: Color) -> (Board, Color) {
        if self.mirrored { (board.into_swapped_colors(), !turn) } else { (board, turn) }
    }

    pub(crate) fn castling_flag(color: Color, kingside: bool) -> usize {
        match (color, kingside) {
            (Color::White, true) => WHITE_KINGSIDE,
            (Color::White, false) => WHITE_QUEENSIDE,
            (Color::Black, true) => BLACK_KINGSIDE,
            (Color::Black, false) => BLACK_QUEENSIDE,
        }
    }

    /// Moving a king or rook, or capturing a rook on its original square, ends its right.
    pub(crate) fn note_square_vacated(&mut self, sq: Square) {
        let color = match sq.rank() {
            Rank::First => self.rank1_color(),
            Rank::Eighth => !self.rank1_color(),
            _ => return,
        };
        match sq.file() {
            File::E => {
                self.castling[Self::castling_flag(color, true)] = false;
                self.castling[Self::castling_flag(color, false)] = false;
            }
            File::H => self.castling[Self::castling_flag(color, true)] = false,
            File::A => self.castling[Self::castling_flag(color, false)] = false,
            _ => {}
        }
    }

    /// Only report castling rights whose king and rook are still on their original squares.
    pub(crate) fn effective_castling_rights(&self) -> Bitboard {
        let mut rights = Bitboard::EMPTY;
        for color in Color::ALL {
            let rank = if color == self.rank1_color() { Rank::First } else { Rank::Eighth };
            if self.board.piece_at(Square::from_coords(File::E, rank))
                != Some(Piece { color, role: Role::King })
            {
                continue;
            }
            for (kingside, file) in [(true, File::H), (false, File::A)] {
                let rook_sq = Square::from_coords(file, rank);
                if self.castling[Self::castling_flag(color, kingside)]
                    && self.board.piece_at(rook_sq) == Some(Piece { color, role: Role::Rook })
                {
                    rights.add(rook_sq);
                }
            }
        }
        rights
    }

    /// Infer which army starts at the top, while keeping the current orientation in sparse positions.
    pub(crate) fn refresh_orientation(&mut self) {
        let mean = |color: Color| {
            let pieces = self.board.by_color(color);
            let sum: f32 = pieces.into_iter().map(|sq| (sq as usize / 8) as f32).sum();
            (pieces.count(), sum / pieces.count().max(1) as f32)
        };
        let (white_count, white_mean) = mean(Color::White);
        let (black_count, black_mean) = mean(Color::Black);
        if white_count >= 5 && black_count >= 5 && (white_mean - black_mean).abs() >= 1.5 {
            self.mirrored = white_mean > black_mean;
        }
    }

    pub(crate) fn promotion_rank(&self, color: Color) -> Rank {
        if color == self.rank1_color() { Rank::Eighth } else { Rank::First }
    }

    pub(crate) fn is_pawn_on_last_rank(&self, sq: Square) -> bool {
        matches!(self.board.piece_at(sq), Some(Piece { color, role: Role::Pawn }) if sq.rank() == self.promotion_rank(color))
    }

    /// Build the position consumed by shakmaty and the engines.
    pub(crate) fn current_chess_position(&self) -> Result<Chess, String> {
        validate_kings(&self.board)?;
        if (self.board.pawns() & Bitboard::BACKRANKS).any() {
            return Err("A pawn is on its last rank. Drag a piece from the Palette onto it to replace it.".into());
        }

        let (board, turn) = self.swap_if_mirrored(self.board.clone(), self.turn);
        let mut setup = Setup::empty();
        setup.board = board;
        setup.turn = turn;
        setup.castling_rights = self.effective_castling_rights();
        setup.ep_square = self.ep_square;
        let build = |setup: Setup| setup.position::<Chess>(CastlingMode::Standard);

        match build(setup.clone()) {
            Ok(position) => Ok(position),
            Err(_) if setup.ep_square.is_some() => {
                let mut without_ep = setup;
                without_ep.ep_square = None;
                build(without_ep).map_err(|_| illegal_position_message())
            }
            Err(_) => Err(illegal_position_message()),
        }
    }
}

fn illegal_position_message() -> String {
    "Illegal position on chess board! Check piece placements or invalid checks.".to_string()
}
