use std::fmt;
use std::sync::{Arc, OnceLock, RwLock};

use crate::native::backend::SearchBoard;
use crate::native::types::{Color, Move, Piece, PieceType, Square, flag};

pub const INPUTS: usize = 768;
pub const HIDDEN: usize = 128;
pub const QA: i32 = 255;
pub const QB: i32 = 64;
pub const SCALE: i32 = 400;
pub const OUTPUT_LIMIT: i16 = 127;
pub const MAGIC: [u8; 4] = *b"WNNU";
pub const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 16;
pub const FILE_BYTES: usize = HEADER_BYTES + 2 * (INPUTS * HIDDEN + HIDDEN + 2 * HIDDEN) + 4;

static DEFAULT_NET: &[u8] = include_bytes!("../../nets/wustite.nnue");

#[derive(Debug)]
pub enum LoadError {
    Size { expected: usize, found: usize },
    Magic,
    Version(u32),
    Shape { inputs: u32, hidden: u32 },
    OutputRange,
    Io(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Size { expected, found } => {
                write!(f, "network file has {found} bytes, expected {expected}")
            }
            LoadError::Magic => write!(f, "not a Wustite network file"),
            LoadError::Version(v) => write!(f, "unsupported network version {v}"),
            LoadError::Shape { inputs, hidden } => write!(
                f,
                "network shape {inputs}x{hidden} does not match this build ({INPUTS}x{HIDDEN})"
            ),
            LoadError::OutputRange => write!(f, "output weight outside the supported range"),
            LoadError::Io(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for LoadError {}

pub struct Network {
    ft_weights: Box<[i16]>,
    ft_bias: [i16; HIDDEN],
    out_weights: [i16; 2 * HIDDEN],
    out_bias: i32,
}

#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Accumulator {
    pub v: [[i16; HIDDEN]; 2],
}

impl Default for Accumulator {
    fn default() -> Accumulator {
        Accumulator { v: [[0; HIDDEN]; 2] }
    }
}

fn read_i16(bytes: &[u8], offset: usize) -> i16 {
    i16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]])
}

pub fn serialize(
    ft_weights: &[i16],
    ft_bias: &[i16],
    out_weights: &[i16],
    out_bias: i32,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(FILE_BYTES);
    bytes.extend_from_slice(&MAGIC);
    bytes.extend_from_slice(&VERSION.to_le_bytes());
    bytes.extend_from_slice(&(INPUTS as u32).to_le_bytes());
    bytes.extend_from_slice(&(HIDDEN as u32).to_le_bytes());
    for &w in ft_weights.iter().chain(ft_bias).chain(out_weights) {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes.extend_from_slice(&out_bias.to_le_bytes());
    bytes
}

impl Network {
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, LoadError> {
        if bytes.len() < HEADER_BYTES {
            return Err(LoadError::Size { expected: FILE_BYTES, found: bytes.len() });
        }
        if bytes[0..4] != MAGIC {
            return Err(LoadError::Magic);
        }
        let version = read_u32(bytes, 4);
        if version != VERSION {
            return Err(LoadError::Version(version));
        }
        let inputs = read_u32(bytes, 8);
        let hidden = read_u32(bytes, 12);
        if inputs as usize != INPUTS || hidden as usize != HIDDEN {
            return Err(LoadError::Shape { inputs, hidden });
        }
        if bytes.len() != FILE_BYTES {
            return Err(LoadError::Size { expected: FILE_BYTES, found: bytes.len() });
        }

        let mut offset = HEADER_BYTES;
        let mut ft_weights = vec![0i16; INPUTS * HIDDEN].into_boxed_slice();
        for w in ft_weights.iter_mut() {
            *w = read_i16(bytes, offset);
            offset += 2;
        }
        let mut ft_bias = [0i16; HIDDEN];
        for b in ft_bias.iter_mut() {
            *b = read_i16(bytes, offset);
            offset += 2;
        }
        let mut out_weights = [0i16; 2 * HIDDEN];
        for w in out_weights.iter_mut() {
            *w = read_i16(bytes, offset);
            offset += 2;
            if w.abs() > OUTPUT_LIMIT {
                return Err(LoadError::OutputRange);
            }
        }
        let out_bias = read_u32(bytes, offset) as i32;

        Ok(Network { ft_weights, ft_bias, out_weights, out_bias })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        serialize(&self.ft_weights, &self.ft_bias, &self.out_weights, self.out_bias)
    }

    #[inline(always)]
    fn column(&self, feature: usize) -> &[i16] {
        &self.ft_weights[feature * HIDDEN..(feature + 1) * HIDDEN]
    }
}

#[inline(always)]
pub fn feature_index(perspective: Color, piece: Piece, sq: Square) -> usize {
    let enemy = usize::from(piece.color() != perspective);
    let square = sq.idx() ^ (56 * perspective.idx());
    (enemy * 6 + piece.piece_type().idx()) * 64 + square
}

pub fn refresh<P: SearchBoard>(net: &Network, acc: &mut Accumulator, pos: &P) {
    for perspective in Color::ALL {
        let v = &mut acc.v[perspective.idx()];
        *v = net.ft_bias;
        for index in 0..64u8 {
            let sq = Square(index);
            if let Some(piece) = pos.piece_on(sq) {
                simd::add_assign(v, net.column(feature_index(perspective, piece, sq)));
            }
        }
    }
}

pub fn scalar_refresh<P: SearchBoard>(net: &Network, acc: &mut Accumulator, pos: &P) {
    for perspective in Color::ALL {
        let v = &mut acc.v[perspective.idx()];
        *v = net.ft_bias;
        for index in 0..64u8 {
            let sq = Square(index);
            if let Some(piece) = pos.piece_on(sq) {
                simd::scalar::add_assign(v, net.column(feature_index(perspective, piece, sq)));
            }
        }
    }
}

pub fn update<P: SearchBoard>(
    net: &Network,
    src: &Accumulator,
    dst: &mut Accumulator,
    pos: &P,
    mv: Move,
) {
    let us = pos.side_to_move();
    let from = mv.from_sq();
    let to = mv.to_sq();
    let Some(piece) = pos.piece_on(from) else {
        *dst = *src;
        return;
    };

    let mut removed = [(piece, from); 3];
    let mut removed_count = 1;
    let mut added = [(piece, to); 2];
    let mut added_count = 1;

    if let Some(promoted) = mv.promotion_piece() {
        added[0] = (Piece::new(us, promoted), to);
    }
    if mv.is_capture() {
        let captured_sq = if mv.is_en_passant() {
            to.offset(if us == Color::White { -8 } else { 8 })
        } else {
            to
        };
        if let Some(captured) = pos.piece_on(captured_sq) {
            removed[removed_count] = (captured, captured_sq);
            removed_count += 1;
        }
    }
    if mv.flags() == flag::KING_CASTLE {
        let rook = Piece::new(us, PieceType::Rook);
        removed[removed_count] = (rook, to.offset(1));
        removed_count += 1;
        added[added_count] = (rook, to.offset(-1));
        added_count += 1;
    } else if mv.flags() == flag::QUEEN_CASTLE {
        let rook = Piece::new(us, PieceType::Rook);
        removed[removed_count] = (rook, to.offset(-2));
        removed_count += 1;
        added[added_count] = (rook, to.offset(1));
        added_count += 1;
    }

    for perspective in Color::ALL {
        let index = perspective.idx();
        let col =
            |&(piece, sq): &(Piece, Square)| net.column(feature_index(perspective, piece, sq));
        let adds = [col(&added[0]), col(&added[added_count - 1])];
        let subs = [
            col(&removed[0]),
            col(&removed[1.min(removed_count - 1)]),
            col(&removed[removed_count - 1]),
        ];
        // One pass over the accumulator: copy, add and subtract without storing in between.
        simd::apply(&mut dst.v[index], &src.v[index], &adds[..added_count], &subs[..removed_count]);
    }
}

#[inline(always)]
fn finish(net: &Network, sum: i64) -> i32 {
    let hidden = sum / QA as i64 + net.out_bias as i64;
    (hidden * SCALE as i64 / (QA * QB) as i64) as i32
}

pub fn evaluate(net: &Network, acc: &Accumulator, stm: Color) -> i32 {
    let us = &acc.v[stm.idx()];
    let them = &acc.v[stm.flip().idx()];
    let sum = simd::screlu_dot(us, &net.out_weights[..HIDDEN]) as i64
        + simd::screlu_dot(them, &net.out_weights[HIDDEN..]) as i64;
    finish(net, sum)
}

pub fn scalar_evaluate(net: &Network, acc: &Accumulator, stm: Color) -> i32 {
    let us = &acc.v[stm.idx()];
    let them = &acc.v[stm.flip().idx()];
    let sum = simd::scalar::screlu_dot(us, &net.out_weights[..HIDDEN]) as i64
        + simd::scalar::screlu_dot(them, &net.out_weights[HIDDEN..]) as i64;
    finish(net, sum)
}

fn slot() -> &'static RwLock<Option<Arc<Network>>> {
    static SLOT: OnceLock<RwLock<Option<Arc<Network>>>> = OnceLock::new();
    SLOT.get_or_init(|| RwLock::new(Network::from_bytes(DEFAULT_NET).ok().map(Arc::new)))
}

pub fn current() -> Option<Arc<Network>> {
    slot().read().ok().and_then(|guard| guard.clone())
}

pub fn set_current(net: Option<Arc<Network>>) {
    if let Ok(mut guard) = slot().write() {
        *guard = net;
    }
}

pub fn load_embedded() -> Result<(), LoadError> {
    let net = Network::from_bytes(DEFAULT_NET)?;
    set_current(Some(Arc::new(net)));
    Ok(())
}

pub fn load_file(path: &str) -> Result<(), LoadError> {
    let bytes = std::fs::read(path).map_err(|e| LoadError::Io(format!("{path}: {e}")))?;
    let net = Network::from_bytes(&bytes)?;
    set_current(Some(Arc::new(net)));
    Ok(())
}

pub fn simd_description() -> &'static str {
    simd::description()
}

mod simd {
    use super::{HIDDEN, QA};

    pub mod scalar {
        use super::{HIDDEN, QA};

        pub fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            for (d, c) in dst.iter_mut().zip(col) {
                *d = d.wrapping_add(*c);
            }
        }

        pub fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            for (d, c) in dst.iter_mut().zip(col) {
                *d = d.wrapping_sub(*c);
            }
        }

        pub fn apply(
            dst: &mut [i16; HIDDEN],
            src: &[i16; HIDDEN],
            adds: &[&[i16]],
            subs: &[&[i16]],
        ) {
            *dst = *src;
            for col in adds {
                add_assign(dst, col);
            }
            for col in subs {
                sub_assign(dst, col);
            }
        }

        pub fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
            let mut sum = 0i32;
            for (a, w) in acc.iter().zip(weights) {
                let x = (*a).clamp(0, QA as i16) as i32;
                sum += x * *w as i32 * x;
            }
            sum
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    mod avx2 {
        use super::{HIDDEN, QA};
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2")]
        #[inline]
        pub unsafe fn apply(
            dst: &mut [i16; HIDDEN],
            src: &[i16; HIDDEN],
            adds: &[&[i16]],
            subs: &[&[i16]],
        ) {
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let mut v = _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i);
                    for col in adds {
                        let c = _mm256_loadu_si256(col.as_ptr().add(i) as *const __m256i);
                        v = _mm256_add_epi16(v, c);
                    }
                    for col in subs {
                        let c = _mm256_loadu_si256(col.as_ptr().add(i) as *const __m256i);
                        v = _mm256_sub_epi16(v, c);
                    }
                    _mm256_storeu_si256(dst.as_mut_ptr().add(i) as *mut __m256i, v);
                    i += 16;
                }
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub unsafe fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
                    let c = _mm256_loadu_si256(col.as_ptr().add(i) as *const __m256i);
                    _mm256_storeu_si256(
                        dst.as_mut_ptr().add(i) as *mut __m256i,
                        _mm256_add_epi16(d, c),
                    );
                    i += 16;
                }
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub unsafe fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm256_loadu_si256(dst.as_ptr().add(i) as *const __m256i);
                    let c = _mm256_loadu_si256(col.as_ptr().add(i) as *const __m256i);
                    _mm256_storeu_si256(
                        dst.as_mut_ptr().add(i) as *mut __m256i,
                        _mm256_sub_epi16(d, c),
                    );
                    i += 16;
                }
            }
        }

        #[target_feature(enable = "avx2")]
        #[inline]
        pub unsafe fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
            unsafe {
                let zero = _mm256_setzero_si256();
                let limit = _mm256_set1_epi16(QA as i16);
                let mut sum = _mm256_setzero_si256();
                let mut i = 0;
                while i < HIDDEN {
                    let x = _mm256_loadu_si256(acc.as_ptr().add(i) as *const __m256i);
                    let x = _mm256_min_epi16(_mm256_max_epi16(x, zero), limit);
                    let w = _mm256_loadu_si256(weights.as_ptr().add(i) as *const __m256i);
                    let t = _mm256_mullo_epi16(x, w);
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(t, x));
                    i += 16;
                }
                // Horizontal sum in registers (8 lanes -> 1).
                let s =
                    _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
                _mm_cvtsi128_si32(s)
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[allow(clippy::incompatible_msrv)]
    mod avx512 {
        use super::{HIDDEN, QA};
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx512f,avx512bw")]
        pub unsafe fn apply(
            dst: &mut [i16; HIDDEN],
            src: &[i16; HIDDEN],
            adds: &[&[i16]],
            subs: &[&[i16]],
        ) {
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let mut v = _mm512_loadu_si512(src.as_ptr().add(i) as *const _);
                    for col in adds {
                        v = _mm512_add_epi16(
                            v,
                            _mm512_loadu_si512(col.as_ptr().add(i) as *const _),
                        );
                    }
                    for col in subs {
                        v = _mm512_sub_epi16(
                            v,
                            _mm512_loadu_si512(col.as_ptr().add(i) as *const _),
                        );
                    }
                    _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut _, v);
                    i += 32;
                }
            }
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        pub unsafe fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm512_loadu_si512(dst.as_ptr().add(i) as *const _);
                    let c = _mm512_loadu_si512(col.as_ptr().add(i) as *const _);
                    _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut _, _mm512_add_epi16(d, c));
                    i += 32;
                }
            }
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        pub unsafe fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
            unsafe {
                let mut i = 0;
                while i < HIDDEN {
                    let d = _mm512_loadu_si512(dst.as_ptr().add(i) as *const _);
                    let c = _mm512_loadu_si512(col.as_ptr().add(i) as *const _);
                    _mm512_storeu_si512(dst.as_mut_ptr().add(i) as *mut _, _mm512_sub_epi16(d, c));
                    i += 32;
                }
            }
        }

        #[target_feature(enable = "avx512f,avx512bw")]
        pub unsafe fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
            unsafe {
                let zero = _mm512_setzero_si512();
                let limit = _mm512_set1_epi16(QA as i16);
                let mut sum = _mm512_setzero_si512();
                let mut i = 0;
                while i < HIDDEN {
                    let x = _mm512_loadu_si512(acc.as_ptr().add(i) as *const _);
                    let x = _mm512_min_epi16(_mm512_max_epi16(x, zero), limit);
                    let w = _mm512_loadu_si512(weights.as_ptr().add(i) as *const _);
                    let t = _mm512_mullo_epi16(x, w);
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(t, x));
                    i += 32;
                }
                _mm512_reduce_add_epi32(sum)
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    pub fn description() -> &'static str {
        "avx512"
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    pub fn description() -> &'static str {
        if std::arch::is_x86_feature_detected!("avx2") { "avx2" } else { "scalar" }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn description() -> &'static str {
        "scalar"
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn apply(dst: &mut [i16; HIDDEN], src: &[i16; HIDDEN], adds: &[&[i16]], subs: &[&[i16]]) {
        unsafe { avx512::apply(dst, src, adds, subs) }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        unsafe { avx512::add_assign(dst, col) }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        unsafe { avx512::sub_assign(dst, col) }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
    #[inline(always)]
    pub fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
        unsafe { avx512::screlu_dot(acc, weights) }
    }

    /// AVX2 is on: at compile time when the build targets it (no check per call, the
    /// intrinsics inline), otherwise detected once at run time.
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    fn has_avx2() -> bool {
        cfg!(target_feature = "avx2") || std::arch::is_x86_feature_detected!("avx2")
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    pub fn apply(dst: &mut [i16; HIDDEN], src: &[i16; HIDDEN], adds: &[&[i16]], subs: &[&[i16]]) {
        if has_avx2() {
            unsafe { avx2::apply(dst, src, adds, subs) }
        } else {
            scalar::apply(dst, src, adds, subs)
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    pub fn add_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        if has_avx2() {
            unsafe { avx2::add_assign(dst, col) }
        } else {
            scalar::add_assign(dst, col)
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    pub fn sub_assign(dst: &mut [i16; HIDDEN], col: &[i16]) {
        if has_avx2() {
            unsafe { avx2::sub_assign(dst, col) }
        } else {
            scalar::sub_assign(dst, col)
        }
    }

    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx512bw")))]
    #[inline(always)]
    pub fn screlu_dot(acc: &[i16; HIDDEN], weights: &[i16]) -> i32 {
        if has_avx2() {
            unsafe { avx2::screlu_dot(acc, weights) }
        } else {
            scalar::screlu_dot(acc, weights)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub use self::scalar::{add_assign, apply, screlu_dot, sub_assign};
}
