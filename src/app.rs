use crossbeam_channel::{unbounded, Receiver, Sender};
use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Vec2};
use shakmaty::{
    Board, CastlingMode, Chess, Color, Move, Piece, Position, Role, Setup, Square,
};
use std::thread;

use crate::engine::{can_place_from_palette, validate_kings, ChessEngine};

pub struct EngineResult {
    pub best_move: Option<Move>,
}

pub struct RustChessMoveApp {
    // Game & Board State
    board: Board,
    turn: Color,
    last_move: Option<(Square, Square)>,

    // UI & Interaction state
    selected_square: Option<Square>,
    dragged_piece: Option<(Piece, Option<Square>)>, // (piece, source_square: None if from palette)
    dragged_pos: Option<Pos2>,
    flipped: bool,

    // Engine settings
    think_time_secs: u64,
    auto_move: bool,
    engine_color: Color, // Color::Black or Color::White
    is_calculating: bool,

    // Status / Validation message
    status_message: String,

    // Communication channels for async engine search
    tx: Sender<EngineResult>,
    rx: Receiver<EngineResult>,
}

impl RustChessMoveApp {
    pub fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = unbounded();

        Self {
            board: Board::default(),
            turn: Color::White,
            last_move: None,
            selected_square: None,
            dragged_piece: None,
            dragged_pos: None,
            flipped: false,
            think_time_secs: 5,
            auto_move: false,
            engine_color: Color::Black, // Default: engine plays Black
            is_calculating: false,
            status_message: "RustChessMove ready. Move pieces or click 'Calculate next move'.".to_string(),
            tx,
            rx,
        }
    }

    /// Convert board into current shakmaty Chess position if valid
    fn current_chess_position(&self) -> Result<Chess, String> {
        validate_kings(&self.board).map_err(|e| e.to_string())?;

        let mut setup = Setup::empty();
        setup.board = self.board.clone();
        setup.turn = self.turn;

        let chess = setup
            .position(CastlingMode::Standard)
            .map_err(|_| "Illegal position on chess board! Check piece placements or invalid checks.".to_string())?;

        Ok(chess)
    }

    /// Trigger calculation in background thread strictly when 'Calculate next move' is clicked
    fn calculate_next_move(&mut self) {
        if self.is_calculating {
            return;
        }

        // Set turn strictly to engine_color for calculation
        self.turn = self.engine_color;

        let chess_pos = match self.current_chess_position() {
            Ok(pos) => pos,
            Err(err) => {
                self.status_message = format!("Error: {}", err);
                return;
            }
        };

        self.is_calculating = true;
        self.status_message = format!(
            "Calculating next move for {:?} - time limit: {} sec...",
            self.turn, self.think_time_secs
        );

        let think_time = self.think_time_secs;
        let tx = self.tx.clone();
        let pos_clone = chess_pos.clone();

        thread::spawn(move || {
            let mut engine = ChessEngine::new(think_time);
            let best_move = engine.search_best_move(&pos_clone);
            let _ = tx.send(EngineResult { best_move });
        });
    }

    /// Make a move on board
    fn apply_move(&mut self, m: &Move) {
        let from = m.from().unwrap_or(Square::A1);
        let to = m.to();

        if let Ok(pos) = self.current_chess_position() {
            if let Ok(next_pos) = pos.play(m) {
                self.board = next_pos.board().clone();
                self.turn = next_pos.turn();
                self.last_move = Some((from, to));
                self.selected_square = None;
                self.status_message = format!("Move executed: {}", m);
            }
        }
    }

    /// Returns solid piece symbol for role
    fn role_symbol(role: Role) -> &'static str {
        match role {
            Role::King => "♚",
            Role::Queen => "♛",
            Role::Rook => "♜",
            Role::Bishop => "♝",
            Role::Knight => "♞",
            Role::Pawn => "♟",
        }
    }

    /// Draw piece with crisp filled graphics and solid White interior
    fn draw_piece(painter: &egui::Painter, center: Pos2, piece: Piece, square_size: f32) {
        let symbol = Self::role_symbol(piece.role);
        let font_size = square_size * 0.72;

        if piece.color == Color::White {
            // White Piece: Draw black silhouette first, then white fill on top
            for offset in [
                Pos2::new(-1.5, 0.0),
                Pos2::new(1.5, 0.0),
                Pos2::new(0.0, -1.5),
                Pos2::new(0.0, 1.5),
                Pos2::new(-1.0, -1.0),
                Pos2::new(1.0, 1.0),
                Pos2::new(-1.0, 1.0),
                Pos2::new(1.0, -1.0),
            ] {
                painter.text(
                    center + offset.to_vec2(),
                    Align2::CENTER_CENTER,
                    symbol,
                    FontId::proportional(font_size),
                    Color32::from_rgb(20, 20, 20),
                );
            }

            painter.text(
                center,
                Align2::CENTER_CENTER,
                symbol,
                FontId::proportional(font_size),
                Color32::WHITE,
            );
        } else {
            // Black Piece: Draw dark body with subtle light outline
            for offset in [
                Pos2::new(-1.0, 0.0),
                Pos2::new(1.0, 0.0),
                Pos2::new(0.0, -1.0),
                Pos2::new(0.0, 1.0),
            ] {
                painter.text(
                    center + offset.to_vec2(),
                    Align2::CENTER_CENTER,
                    symbol,
                    FontId::proportional(font_size),
                    Color32::from_rgb(220, 220, 220),
                );
            }

            painter.text(
                center,
                Align2::CENTER_CENTER,
                symbol,
                FontId::proportional(font_size),
                Color32::from_rgb(15, 15, 15),
            );
        }
    }

    /// Renders piece palette with direct drag & drop support
    fn render_palette(&mut self, ui: &mut egui::Ui, color: Color) {
        ui.horizontal(|ui| {
            ui.label(format!("{:?} Palette: ", color));

            let roles = [
                Role::King,
                Role::Queen,
                Role::Rook,
                Role::Bishop,
                Role::Knight,
                Role::Pawn,
            ];

            for role in roles {
                let piece = Piece { color, role };
                let symbol = Self::role_symbol(role);

                let piece_text = if color == Color::White {
                    egui::RichText::new(symbol)
                        .font(FontId::proportional(28.0))
                        .color(Color32::WHITE)
                        .background_color(Color32::from_rgb(40, 40, 40))
                } else {
                    egui::RichText::new(symbol)
                        .font(FontId::proportional(28.0))
                        .color(Color32::BLACK)
                };

                let piece_btn = ui.add(
                    egui::Button::new(piece_text)
                        .fill(Color32::from_gray(200))
                        .sense(Sense::click_and_drag()),
                );

                // Direct Drag & Drop or Click from palette
                if piece_btn.drag_started() || piece_btn.clicked() || piece_btn.is_pointer_button_down_on() {
                    if self.dragged_piece.is_none() {
                        self.dragged_piece = Some((piece, None));
                        if let Some(pos) = ui.input(|i| i.pointer.interact_pos()) {
                            self.dragged_pos = Some(pos);
                        }
                        self.status_message = format!(
                            "Dragging {:?} {:?} from palette.",
                            piece.color, piece.role
                        );
                    }
                }
            }

            if let Some((p, None)) = self.dragged_piece {
                if p.color == color {
                    if ui.button("X Cancel").clicked() {
                        self.dragged_piece = None;
                    }
                }
            }
        });
    }

    /// Render 8x8 Chess Board
    fn render_board(&mut self, ui: &mut egui::Ui) {
        let board_size = ui.available_width().min(ui.available_height() - 100.0).max(320.0);
        let (response, painter) = ui.allocate_painter(Vec2::splat(board_size), Sense::click_and_drag());
        let board_rect = response.rect;
        let square_size = board_size / 8.0;

        // Colors
        let light_square_color = Color32::from_rgb(240, 217, 181);
        let dark_square_color = Color32::from_rgb(181, 136, 99);
        let highlight_move_color = Color32::from_rgba_unmultiplied(205, 210, 106, 180);
        let selected_square_color = Color32::from_rgba_unmultiplied(100, 110, 255, 180);

        // Map visual (row, col) -> Square
        let get_square = |row: usize, col: usize, flipped: bool| -> Square {
            let (rank_idx, file_idx) = if !flipped {
                (7 - row, col)
            } else {
                (row, 7 - col)
            };
            Square::new((rank_idx * 8 + file_idx) as u32)
        };

        // Determine legal moves for current selection
        let legal_moves = if let Ok(pos) = self.current_chess_position() {
            pos.legal_moves()
        } else {
            shakmaty::MoveList::new()
        };

        let legal_dests_for_selected: Vec<Square> = if let Some(sel_sq) = self.selected_square {
            legal_moves
                .iter()
                .filter(|m| m.from() == Some(sel_sq))
                .map(|m| m.to())
                .collect()
        } else {
            Vec::new()
        };

        // Handle pointer interactions
        if let Some(pointer_pos) = ui.input(|i| i.pointer.interact_pos()) {
            self.dragged_pos = Some(pointer_pos);

            let is_over_board = board_rect.contains(pointer_pos);
            let hover_col = if is_over_board {
                ((pointer_pos.x - board_rect.min.x) / square_size).floor() as usize
            } else {
                999
            };
            let hover_row = if is_over_board {
                ((pointer_pos.y - board_rect.min.y) / square_size).floor() as usize
            } else {
                999
            };

            // Drag start on board square
            if response.drag_started() && is_over_board {
                if hover_col < 8 && hover_row < 8 {
                    let clicked_sq = get_square(hover_row, hover_col, self.flipped);
                    if let Some(piece) = self.board.piece_at(clicked_sq) {
                        // Pick up piece from board
                        self.dragged_piece = Some((piece, Some(clicked_sq)));
                        let _ = self.board.remove_piece_at(clicked_sq);
                        self.selected_square = None;
                    }
                }
            }

            // Drag release
            if ui.input(|i| i.pointer.any_released()) {
                if let Some((piece, src_sq)) = self.dragged_piece.take() {
                    if is_over_board && hover_col < 8 && hover_row < 8 {
                        let target_sq = get_square(hover_row, hover_col, self.flipped);

                        // If from palette, check palette limits
                        if src_sq.is_none() {
                            if let Err(err) = can_place_from_palette(&self.board, piece) {
                                self.status_message = format!("Error: {}", err);
                            } else {
                                self.board.set_piece_at(target_sq, piece);
                                self.status_message = format!("Placed {:?} on {:?}", piece, target_sq);
                            }
                        } else if let Some(from_sq) = src_sq {
                            // Freely place/reposition piece on board square
                            self.board.set_piece_at(target_sq, piece);
                            self.last_move = Some((from_sq, target_sq));
                            self.status_message = format!("Moved {:?} from {:?} to {:?}", piece, from_sq, target_sq);
                        }
                    } else {
                        // Released OFF-BOARD: Remove piece permanently!
                        if let Some(from_sq) = src_sq {
                            self.status_message = format!("Removed {:?} from board.", piece);
                            self.last_move = None;
                            let _ = from_sq;
                        } else {
                            self.status_message = "Cancelled piece placement.".to_string();
                        }
                    }
                }
            }

            // Regular clicks (Select / Move)
            if response.clicked() && is_over_board {
                if hover_col < 8 && hover_row < 8 {
                    let clicked_sq = get_square(hover_row, hover_col, self.flipped);

                    if let Some(sel_sq) = self.selected_square {
                        if sel_sq == clicked_sq {
                            self.selected_square = None;
                        } else {
                            // Find legal move or move freely
                            if let Some(found_move) = legal_moves.iter().find(|m| {
                                m.from() == Some(sel_sq) && m.to() == clicked_sq
                            }) {
                                self.apply_move(&found_move.clone());
                            } else if let Some(piece) = self.board.piece_at(sel_sq) {
                                // Move freely to square
                                let _ = self.board.remove_piece_at(sel_sq);
                                self.board.set_piece_at(clicked_sq, piece);
                                self.last_move = Some((sel_sq, clicked_sq));
                                self.selected_square = None;
                                self.status_message = format!("Free move from {:?} to {:?}", sel_sq, clicked_sq);
                            } else {
                                self.selected_square = None;
                            }
                        }
                    } else if self.board.piece_at(clicked_sq).is_some() {
                        self.selected_square = Some(clicked_sq);
                    }
                }
            }
        }

        // Secondary click / Right click to clear square
        if response.secondary_clicked() {
            if let Some(pointer_pos) = response.interact_pointer_pos() {
                let col = ((pointer_pos.x - board_rect.min.x) / square_size).floor() as usize;
                let row = ((pointer_pos.y - board_rect.min.y) / square_size).floor() as usize;
                if col < 8 && row < 8 {
                    let clicked_sq = get_square(row, col, self.flipped);
                    let _ = self.board.remove_piece_at(clicked_sq);
                    self.status_message = format!("Removed piece from {:?}", clicked_sq);
                }
            }
        }

        // Render board grid
        for row in 0..8 {
            for col in 0..8 {
                let sq = get_square(row, col, self.flipped);
                let is_light = (row + col) % 2 == 0;
                let sq_color = if is_light {
                    light_square_color
                } else {
                    dark_square_color
                };

                let sq_min = Pos2::new(
                    board_rect.min.x + col as f32 * square_size,
                    board_rect.min.y + row as f32 * square_size,
                );
                let sq_rect = Rect::from_min_size(sq_min, Vec2::splat(square_size));

                // Paint square base
                painter.rect_filled(sq_rect, 0.0, sq_color);

                // Last move highlight (Source & Destination)
                if let Some((from_sq, to_sq)) = self.last_move {
                    if sq == from_sq || sq == to_sq {
                        painter.rect_filled(sq_rect, 0.0, highlight_move_color);
                    }
                }

                // Selected square highlight
                if self.selected_square == Some(sq) {
                    painter.rect_filled(sq_rect, 0.0, selected_square_color);
                }

                // Legal destination hint
                if legal_dests_for_selected.contains(&sq) {
                    let center = sq_rect.center();
                    painter.circle_filled(
                        center,
                        square_size * 0.18,
                        Color32::from_rgba_unmultiplied(40, 180, 40, 180),
                    );
                }

                // Render piece if present
                if let Some(piece) = self.board.piece_at(sq) {
                    Self::draw_piece(&painter, sq_rect.center(), piece, square_size);
                }

                // Coordinate annotations on board edges
                if col == 0 {
                    let rank_char = if !self.flipped {
                        (b'1' + (7 - row) as u8) as char
                    } else {
                        (b'1' + row as u8) as char
                    };
                    painter.text(
                        Pos2::new(sq_rect.min.x + 4.0, sq_rect.min.y + 4.0),
                        Align2::LEFT_TOP,
                        rank_char.to_string(),
                        FontId::proportional(12.0),
                        Color32::GRAY,
                    );
                }
                if row == 7 {
                    let file_char = if !self.flipped {
                        (b'a' + col as u8) as char
                    } else {
                        (b'a' + (7 - col) as u8) as char
                    };
                    painter.text(
                        Pos2::new(sq_rect.max.x - 10.0, sq_rect.max.y - 14.0),
                        Align2::LEFT_TOP,
                        file_char.to_string(),
                        FontId::proportional(12.0),
                        Color32::GRAY,
                    );
                }
            }
        }

        // Render dragged piece at cursor position if currently dragging
        if let Some((drag_piece, _)) = self.dragged_piece {
            if let Some(pos) = self.dragged_pos {
                Self::draw_piece(&painter, pos, drag_piece, square_size * 1.1);
            }
        }
    }
}

impl eframe::App for RustChessMoveApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        // Handle incoming background engine calculation results
        if let Ok(res) = self.rx.try_recv() {
            self.is_calculating = false;
            if let Some(m) = res.best_move {
                let from = m.from().unwrap_or(Square::A1);
                let to = m.to();

                if self.auto_move {
                    // Automatically execute move on board
                    self.status_message = format!("Engine calculated & played: {}", m);
                    self.apply_move(&m);
                } else {
                    // Highlight move source & destination WITHOUT moving piece on board!
                    self.last_move = Some((from, to));
                    self.status_message = format!("Engine calculated move: {} (Highlighted on board)", m);
                }
            } else {
                self.status_message =
                    "Engine: No legal moves available or game ended!".to_string();
            }
            ctx.request_repaint();
        }

        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("RustChessMove - Next Chess Move Clone");
            ui.separator();

            ui.horizontal(|ui| {
                // Main board and palettes panel on left
                ui.vertical(|ui| {
                    // Top piece palette (Black if not flipped, White if flipped)
                    let top_color = if !self.flipped {
                        Color::Black
                    } else {
                        Color::White
                    };
                    self.render_palette(ui, top_color);

                    ui.add_space(5.0);

                    // Board
                    self.render_board(ui);

                    ui.add_space(5.0);

                    // Bottom piece palette (White if not flipped, Black if flipped)
                    let bottom_color = if !self.flipped {
                        Color::White
                    } else {
                        Color::Black
                    };
                    self.render_palette(ui, bottom_color);
                });

                ui.add_space(15.0);

                // Control panel on right
                ui.vertical(|ui| {
                    ui.group(|ui| {
                        ui.heading("Options & Controls");
                        ui.separator();

                        // Thinking time slider (1 to 30 seconds)
                        ui.horizontal(|ui| {
                            ui.label("Thinking time (seconds):");
                            ui.add(egui::Slider::new(&mut self.think_time_secs, 1..=30));
                        });

                        ui.add_space(5.0);

                        // Move automatically checkbox
                        ui.checkbox(
                            &mut self.auto_move,
                            "Move automatically",
                        );

                        ui.add_space(10.0);

                        // Engine side selector (Black or White)
                        ui.horizontal(|ui| {
                            ui.label("Engine plays as:");
                            ui.radio_value(&mut self.engine_color, Color::Black, "Black");
                            ui.radio_value(&mut self.engine_color, Color::White, "White");
                        });

                        ui.add_space(15.0);

                        // Calculate next move button
                        if ui
                            .add_enabled(
                                !self.is_calculating,
                                egui::Button::new("♟ Calculate next move")
                                    .min_size(Vec2::new(200.0, 40.0)),
                            )
                            .clicked()
                        {
                            self.calculate_next_move();
                        }

                        ui.add_space(15.0);

                        // Flip Board and Reset Board buttons stacked vertically
                        if ui
                            .add(egui::Button::new("🔄 Flip Board").min_size(Vec2::new(200.0, 32.0)))
                            .clicked()
                        {
                            self.flipped = !self.flipped;
                        }

                        ui.add_space(5.0);

                        if ui
                            .add(egui::Button::new("Reset Board").min_size(Vec2::new(200.0, 32.0)))
                            .clicked()
                        {
                            self.board = Board::default();
                            self.turn = Color::White;
                            self.last_move = None;
                            self.selected_square = None;
                            self.status_message =
                                "Board reset to initial position.".to_string();
                        }
                    });

                    ui.add_space(10.0);

                    // Status box
                    ui.group(|ui| {
                        ui.label(egui::RichText::new("Status / Info:").strong());
                        ui.label(&self.status_message);

                        if self.is_calculating {
                            ui.spinner();
                        }
                    });
                });
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_apply_move_updates_last_move() {
        let (tx, rx) = unbounded();
        let mut app = RustChessMoveApp {
            board: Board::default(),
            turn: Color::White,
            last_move: None,
            selected_square: None,
            dragged_piece: None,
            dragged_pos: None,
            flipped: false,
            think_time_secs: 1,
            auto_move: false,
            engine_color: Color::Black,
            is_calculating: false,
            status_message: String::new(),
            tx,
            rx,
        };

        let chess = app.current_chess_position().unwrap();
        let m = chess.legal_moves()[0].clone();
        let from = m.from().unwrap();
        let to = m.to();

        app.apply_move(&m);

        assert_eq!(app.last_move, Some((from, to)));
        assert_eq!(app.turn, Color::Black);
    }

    #[test]
    fn test_free_piece_repositioning_and_removal() {
        let (tx, rx) = unbounded();
        let mut app = RustChessMoveApp {
            board: Board::default(),
            turn: Color::White,
            last_move: None,
            selected_square: None,
            dragged_piece: None,
            dragged_pos: None,
            flipped: false,
            think_time_secs: 1,
            auto_move: false,
            engine_color: Color::Black,
            is_calculating: false,
            status_message: String::new(),
            tx,
            rx,
        };

        // Initially White Pawn on A2 (Square::A2)
        assert!(app.board.piece_at(Square::A2).is_some());

        // Remove piece from A2 (simulating dragging off-board)
        let piece = app.board.remove_piece_at(Square::A2).unwrap();
        assert!(app.board.piece_at(Square::A2).is_none());

        // Place piece on E4 freely
        app.board.set_piece_at(Square::E4, piece);
        assert_eq!(app.board.piece_at(Square::E4), Some(piece));
    }
}
