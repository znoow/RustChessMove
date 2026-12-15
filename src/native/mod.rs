//! Search core of the built-in engine: its own copy-make board (`board`), legal move
//! generator (`movegen`), NNUE evaluation (`nnue`) and alpha-beta search (`search`).
//!
//! The code is adapted from wustite (GPL-3.0-only, <https://github.com/>, see `NOTICE`).
//! shakmaty stays the rules engine of the user interface; positions cross into this module
//! once per search, as a FEN string.
#![allow(
    unsafe_code,
    clippy::pedantic,
    clippy::nursery,
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::undocumented_unsafe_blocks,
    clippy::missing_docs_in_private_items,
    clippy::wrong_self_convention,
    clippy::needless_range_loop,
    dead_code,
    reason = "ported search core: hot loops index fixed-size tables and use intrinsics on purpose"
)]

pub mod attacks;
pub mod backend;
pub mod bitboard;
pub mod board;
pub mod eval;
pub mod giga;
pub mod magic_numbers;
pub mod movegen;
pub mod nnue;
pub mod search;
pub mod see;
pub mod tt;
pub mod types;
pub mod zobrist;
