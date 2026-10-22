use std::time::Duration;

use xilem::masonry::accesskit::{Node, Role};
use xilem::masonry::core::{
    AccessCtx, BoxConstraints, ChildrenIds, EventCtx, LayoutCtx, PaintCtx, PointerButton,
    PointerEvent, PropertiesMut, PropertiesRef, RegisterCtx, Widget,
};
use xilem::masonry::kurbo::{Point, Size};
use xilem::masonry::vello::Scene;
use shakmaty::{Color, Piece, Position, Role as ChessRole, Square};
use xilem::core::{MessageContext, MessageResult, Mut, View, ViewMarker};
use xilem::masonry::properties::types::AsUnit;
use xilem::style::Style as _;
use xilem::view::{
    Axis, FlexExt as _, checkbox, flex, flex_col, flex_row, label, portal, sized_box, slider,
    task, text_button, zstack,
};
use xilem::{Color as UiColor, EventLoop, ViewCtx, WidgetView, WindowOptions, Xilem};

use crate::app::{
    BASE_BOARD_SIZE, DEFAULT_BOARD_SCALE_PCT, EngineKind, MAX_BOARD_SCALE_PCT,
    MIN_BOARD_SCALE_PCT, RustChessMoveApp, SurfaceButton, SurfaceTarget,
};

const PALETTE_ROLES: [ChessRole; 6] = [
    ChessRole::King,
    ChessRole::Queen,
    ChessRole::Rook,
    ChessRole::Bishop,
    ChessRole::Knight,
    ChessRole::Pawn,
];
const PALETTE_LABEL_WIDTH: f32 = 100.0;
const PALETTE_TILE: f32 = 44.0;
const PALETTE_GAP: f32 = 5.0;
const DRAG_THRESHOLD: f64 = 6.0;

#[derive(Debug)]
struct SurfaceGesture {
    start: Point,
    end: Point,
    button: SurfaceButton,
}

#[derive(Debug)]
struct PointerPress {
    start: Point,
    button: PointerButton,
}

#[derive(Debug)]
struct InputSurface {
    press: Option<PointerPress>,
}

impl Widget for InputSurface {
    type Action = SurfaceGesture;

    fn register_children(&mut self, _: &mut RegisterCtx<'_>) {}

    fn layout(
        &mut self,
        _: &mut LayoutCtx<'_>,
        _: &mut PropertiesMut<'_>,
        constraints: &BoxConstraints,
    ) -> Size {
        constraints.max()
    }

    fn paint(&mut self, _: &mut PaintCtx<'_>, _: &PropertiesRef<'_>, _: &mut Scene) {}

    fn accessibility_role(&self) -> Role {
        Role::GenericContainer
    }

    fn accessibility(&mut self, _: &mut AccessCtx<'_>, _: &PropertiesRef<'_>, _: &mut Node) {}

    fn children_ids(&self) -> ChildrenIds {
        ChildrenIds::new()
    }

    fn on_pointer_event(
        &mut self,
        ctx: &mut EventCtx<'_>,
        _: &mut PropertiesMut<'_>,
        event: &PointerEvent,
    ) {
        match event {
            PointerEvent::Down(event) => {
                if let Some(button @ (PointerButton::Primary | PointerButton::Secondary)) = event.button {
                    self.press = Some(PointerPress {
                        start: local_position(ctx, event.state.logical_point()),
                        button,
                    });
                    ctx.capture_pointer();
                }
            }
            PointerEvent::Up(event) => {
                if let Some(press) = self.press.take() {
                    let end = local_position(ctx, event.state.logical_point());
                    let button = match press.button {
                        PointerButton::Primary => SurfaceButton::Primary,
                        PointerButton::Secondary => SurfaceButton::Secondary,
                        _ => return,
                    };
                    ctx.submit_action::<SurfaceGesture>(SurfaceGesture {
                        start: press.start,
                        end,
                        button,
                    });
                }
            }
            PointerEvent::Cancel(_) => self.press = None,
            _ => {}
        }
    }
}

fn local_position(ctx: &EventCtx<'_>, point: Point) -> Point {
    let origin = ctx.window_origin();
    Point::new(point.x - origin.x, point.y - origin.y)
}

#[derive(Clone, Copy)]
struct InputSurfaceView;

impl ViewMarker for InputSurfaceView {}

impl View<RustChessMoveApp, (), ViewCtx> for InputSurfaceView {
    type Element = xilem::Pod<InputSurface>;
    type ViewState = ();

    fn build(
        &self,
        ctx: &mut ViewCtx,
        _: &mut RustChessMoveApp,
    ) -> (Self::Element, Self::ViewState) {
        ctx.with_leaf_action_widget(|ctx| ctx.create_pod(InputSurface { press: None }))
    }

    fn rebuild(
        &self,
        _: &Self,
        _: &mut Self::ViewState,
        _: &mut ViewCtx,
        _: Mut<'_, Self::Element>,
        _: &mut RustChessMoveApp,
    ) {
    }

    fn teardown(
        &self,
        _: &mut Self::ViewState,
        ctx: &mut ViewCtx,
        element: Mut<'_, Self::Element>,
    ) {
        ctx.teardown_leaf(element);
    }

    fn message(
        &self,
        _: &mut Self::ViewState,
        message: &mut MessageContext,
        _: Mut<'_, Self::Element>,
        app: &mut RustChessMoveApp,
    ) -> MessageResult<()> {
        let Some(gesture) = message.take_message::<SurfaceGesture>() else {
            return MessageResult::Stale;
        };
        let moved = (gesture.end.x - gesture.start.x).hypot(gesture.end.y - gesture.start.y)
            > DRAG_THRESHOLD;
        let source = target_at(app, gesture.start);
        let mut destination = target_at(app, gesture.end);
        // A piece dragged away from the board is removed, including when released over a palette.
        if matches!(source, SurfaceTarget::Board(_))
            && matches!(destination, SurfaceTarget::Palette(_))
            && moved
        {
            destination = SurfaceTarget::Outside;
        }
        app.handle_surface_gesture(source, destination, moved, gesture.button);
        MessageResult::Action(())
    }
}

fn target_at(app: &RustChessMoveApp, point: Point) -> SurfaceTarget {
    let scale = app.board_scale();
    let board_size = BASE_BOARD_SIZE * scale;
    let palette_height = PALETTE_TILE * scale;
    let gap = PALETTE_GAP * scale;
    let board_top = palette_height + gap;
    let top_color = if app.flipped { Color::White } else { Color::Black };

    let palette_piece = |y: f64, color: Color| {
        let start = if y < f64::from(palette_height) {
            0.0
        } else {
            f64::from(board_top + board_size + gap)
        };
        let tile = f64::from(PALETTE_TILE * scale);
        let label = f64::from(PALETTE_LABEL_WIDTH * scale);
        if y < start || y >= start + tile || point.x < label {
            return None;
        }
        let index = ((point.x - label) / tile).floor() as usize;
        PALETTE_ROLES.get(index).copied().map(|role| Piece { color, role })
    };

    if let Some(piece) = palette_piece(point.y, top_color) {
        return SurfaceTarget::Palette(piece);
    }
    if let Some(piece) = palette_piece(point.y, !top_color) {
        return SurfaceTarget::Palette(piece);
    }
    let y = point.y - f64::from(board_top);
    if point.x >= 0.0 && point.x < f64::from(board_size) && y >= 0.0 && y < f64::from(board_size) {
        let square_size = f64::from(board_size / 8.0);
        let row = (y / square_size) as usize;
        let col = (point.x / square_size) as usize;
        let (rank, file) = if app.flipped { (row, 7 - col) } else { (7 - row, col) };
        return SurfaceTarget::Board(Square::new((rank * 8 + file) as u32));
    }
    SurfaceTarget::Outside
}

fn app_logic(app: &mut RustChessMoveApp) -> impl WidgetView<RustChessMoveApp> + use<> {
    let engine = engine_controls(app);
    let board_size = BASE_BOARD_SIZE * app.board_scale();
    let surface_height = 2.0 * PALETTE_TILE * app.board_scale()
        + 2.0 * PALETTE_GAP * app.board_scale()
        + board_size;
    let board = board_content(app);
    let board_with_input = zstack((
        board,
        sized_box(InputSurfaceView)
            .width(board_size.px())
            .height(surface_height.px()),
    ));

    let content = flex_row((
        portal(flex_col((label("RustChessMove").text_size(24.0), board_with_input)))
            .flex(1.0),
        sized_box(portal(engine)).width(370.0.px()),
    ))
    .gap(12.0.px())
    .padding(12.0);

    let search_poll = app.is_calculating.then(|| task(
            |proxy| async move {
                let mut tick = xilem::tokio::time::interval(Duration::from_millis(100));
                loop {
                    tick.tick().await;
                    if proxy.message(()).is_err() {
                        break;
                    }
                }
            },
            |app: &mut RustChessMoveApp, ()| app.process_engine_messages(),
        ));
    let engine_cleanup = task(
        |proxy| async move {
            let mut tick = xilem::tokio::time::interval(Duration::from_secs(60));
            loop {
                tick.tick().await;
                if proxy.message(()).is_err() {
                    break;
                }
            }
        },
        |app: &mut RustChessMoveApp, ()| app.process_engine_messages(),
    );
    xilem::core::fork(content, (engine_cleanup, search_poll))
}

fn board_content(app: &RustChessMoveApp) -> impl WidgetView<RustChessMoveApp> + use<> {
    let top = if app.flipped { Color::White } else { Color::Black };
    let scale = app.board_scale();
    let board_size = BASE_BOARD_SIZE * scale;
    let square_size = board_size / 8.0;
    let legal_moves = app
        .selected_square
        .and_then(|_| app.current_chess_position().ok())
        .map(|position| position.legal_moves())
        .unwrap_or_default();
    let destinations: Vec<Square> = app.selected_square.map_or_else(Vec::new, |selected| {
        legal_moves
            .iter()
            .filter(|mv| mv.from() == Some(selected))
            .map(|mv| mv.to())
            .collect()
    });

    let grid = (0..8)
        .map(|row| {
            let cells = (0..8)
                .map(|col| square_view(app, row, col, square_size, &destinations))
                .collect::<Vec<_>>();
            flex(Axis::Horizontal, cells)
        })
        .collect::<Vec<_>>();
    flex_col((
        palette_view(top, scale, app.selected_palette_piece),
        sized_box(label("")).height((PALETTE_GAP * scale).px()),
        flex(Axis::Vertical, grid),
        sized_box(label("")).height((PALETTE_GAP * scale).px()),
        palette_view(!top, scale, app.selected_palette_piece),
    ))
}

fn square_view(
    app: &RustChessMoveApp,
    row: usize,
    col: usize,
    square_size: f32,
    destinations: &[Square],
) -> impl WidgetView<RustChessMoveApp> + use<> {
    let square = if app.flipped {
        Square::new((row * 8 + 7 - col) as u32)
    } else {
        Square::new(((7 - row) * 8 + col) as u32)
    };
    let piece = app.board.piece_at(square);
    let symbol = piece.map_or_else(
        || if destinations.contains(&square) { "•" } else { "" },
        |piece| piece_symbol(piece),
    );
    let white = piece.is_some_and(|piece| piece.color == Color::White);
    let text_color = if white { UiColor::from_rgb8(20, 20, 20) } else { UiColor::from_rgb8(15, 15, 15) };
    let base = if (row + col) % 2 == 0 {
        UiColor::from_rgb8(240, 217, 181)
    } else {
        UiColor::from_rgb8(181, 136, 99)
    };
    let background = if app.last_move.is_some_and(|(from, to)| square == from || square == to) {
        UiColor::from_rgb8(205, 210, 106)
    } else if app.selected_square == Some(square) {
        UiColor::from_rgb8(110, 130, 240)
    } else if app.is_pawn_on_last_rank(square) {
        UiColor::from_rgb8(235, 150, 75)
    } else if destinations.contains(&square) {
        UiColor::from_rgb8(120, 190, 110)
    } else {
        base
    };
    let piece_size = (square_size * 0.72).round();
    let annotation = if piece.is_none() && (col == 0 || row == 7) {
        format!("{symbol} {}{}", if col == 0 { square.rank().char() } else { ' ' }, if row == 7 { square.file().char() } else { ' ' })
    } else {
        symbol.to_string()
    };
    sized_box(
        label(annotation)
            .text_alignment(xilem::TextAlign::Center)
            .text_size(if symbol.is_empty() { 12.0 } else { piece_size })
            .color(text_color),
    )
    .width(square_size.px())
    .height(square_size.px())
    .background_color(background)
}

fn palette_view(
    color: Color,
    scale: f32,
    selected: Option<Piece>,
) -> impl WidgetView<RustChessMoveApp> + use<> {
    let label_text = format!("{color:?} Palette:");
    let tile = PALETTE_TILE * scale;
    let pieces = PALETTE_ROLES
        .into_iter()
        .map(|role| {
            let piece = Piece { color, role };
            let selected = selected == Some(piece);
            sized_box(
                label(piece_symbol(piece))
                    .text_alignment(xilem::TextAlign::Center)
                    .text_size((28.0 * scale).round())
                    .color(if color == Color::White {
                        UiColor::WHITE
                    } else {
                        UiColor::BLACK
                    }),
            )
            .width(tile.px())
            .height(tile.px())
            .background_color(if selected {
                UiColor::from_rgb8(120, 190, 110)
            } else if color == Color::White {
                UiColor::from_rgb8(40, 40, 40)
            } else {
                UiColor::from_rgb8(200, 200, 200)
            })
        })
        .collect::<Vec<_>>();
    flex_row((
        sized_box(label(label_text).text_size((14.0 * scale).round()))
            .width((PALETTE_LABEL_WIDTH * scale).px())
            .height(tile.px()),
        flex(Axis::Horizontal, pieces),
    ))
    .gap(0.0.px())
}

fn piece_symbol(piece: Piece) -> &'static str {
    match (piece.color, piece.role) {
        (Color::White, ChessRole::King) => "♔",
        (Color::White, ChessRole::Queen) => "♕",
        (Color::White, ChessRole::Rook) => "♖",
        (Color::White, ChessRole::Bishop) => "♗",
        (Color::White, ChessRole::Knight) => "♘",
        (Color::White, ChessRole::Pawn) => "♙",
        (Color::Black, ChessRole::King) => "♚",
        (Color::Black, ChessRole::Queen) => "♛",
        (Color::Black, ChessRole::Rook) => "♜",
        (Color::Black, ChessRole::Bishop) => "♝",
        (Color::Black, ChessRole::Knight) => "♞",
        (Color::Black, ChessRole::Pawn) => "♟",
    }
}

fn engine_controls(app: &RustChessMoveApp) -> impl WidgetView<RustChessMoveApp> + use<> {
    let mut controls = vec![
        label("Options & Controls").text_size(20.0).boxed(),
        label(format!("Thinking time: {} sec", app.think_time_secs)).boxed(),
        slider(
            1.0,
            30.0,
            app.think_time_secs as f64,
            |app: &mut RustChessMoveApp, value| {
                app.think_time_secs = value.round().clamp(1.0, 30.0) as u64;
            },
        )
        .step(1.0)
        .boxed(),
        checkbox(
            "Move automatically",
            app.auto_move,
            |app: &mut RustChessMoveApp, checked| app.auto_move = checked,
        )
        .boxed(),
        label("Engine plays as:").boxed(),
        flex_row((
            text_button(
                if app.engine_color == Color::White { "✓ White" } else { "White" },
                |app: &mut RustChessMoveApp| app.engine_color = Color::White,
            ),
            text_button(
                if app.engine_color == Color::Black { "✓ Black" } else { "Black" },
                |app: &mut RustChessMoveApp| app.engine_color = Color::Black,
            ),
        ))
        .boxed(),
        label(format!("Engine: {:?}", app.engine_kind)).boxed(),
    ];
    controls.push(
        flex_row((
            text_button("Built-in", |app: &mut RustChessMoveApp| {
                app.engine_kind = EngineKind::Builtin;
            }),
            if app.reckless_available() {
                text_button(
                    if app.engine_kind == EngineKind::Reckless {
                        "✓ Reckless"
                    } else {
                        "Reckless"
                    },
                    |app: &mut RustChessMoveApp| app.engine_kind = EngineKind::Reckless,
                )
                .boxed()
            } else {
                label("Reckless unavailable").boxed()
            },
        ))
        .boxed(),
    );
    controls.extend([
        label(format!("Board & palette size: {}%", app.board_scale_pct)).boxed(),
        slider(
            MIN_BOARD_SCALE_PCT as f64,
            MAX_BOARD_SCALE_PCT as f64,
            app.board_scale_pct as f64,
            |app: &mut RustChessMoveApp, value| app.board_scale_pct = value.round() as u32,
        )
        .step(5.0)
        .boxed(),
        text_button("Reset zoom", |app: &mut RustChessMoveApp| {
            app.board_scale_pct = DEFAULT_BOARD_SCALE_PCT;
        })
        .boxed(),
        text_button("Calculate next move", |app: &mut RustChessMoveApp| {
            app.calculate_next_move();
        })
        .boxed(),
    ]);
    if app.is_calculating {
        controls.push(text_button("Stop search", |app: &mut RustChessMoveApp| app.stop_search()).boxed());
    }
    controls.extend([
        text_button("Flip board", |app: &mut RustChessMoveApp| app.flipped = !app.flipped).boxed(),
        text_button("Reset board", |app: &mut RustChessMoveApp| app.reset_board()).boxed(),
    ]);
    if app.selected_palette_piece.is_some() {
        controls.push(
            text_button("Cancel palette selection", |app: &mut RustChessMoveApp| {
                app.selected_palette_piece = None;
            })
            .boxed(),
        );
    }
    controls.extend([
        label("Status / Info:").text_size(16.0).boxed(),
        label(app.status_message.clone()).boxed(),
        label(if app.is_calculating { "Thinking…" } else { "" }).boxed(),
    ]);
    flex_col(controls).gap(8.0.px())
}

pub(crate) fn run(app: RustChessMoveApp) -> Result<(), xilem::winit::error::EventLoopError> {
    Xilem::new_simple(
        app,
        app_logic,
        WindowOptions::new("RustChessMove")
            .with_initial_inner_size(xilem::dpi::LogicalSize::new(900.0, 680.0))
            .with_min_inner_size(xilem::dpi::LogicalSize::new(750.0, 580.0)),
    )
    .run_in(EventLoop::with_user_event())
}
