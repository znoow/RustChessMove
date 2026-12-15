const fn splitmix64(state: u64) -> (u64, u64) {
    let next = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = next;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (next, z ^ (z >> 31))
}

pub struct Zobrist {
    pub piece_square: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
    pub side: u64,
}

impl Zobrist {
    const fn build() -> Zobrist {
        let mut state = 0x5755_5354_4954_4521u64;
        let mut keys =
            Zobrist { piece_square: [[0; 64]; 12], castling: [0; 16], ep_file: [0; 8], side: 0 };

        let mut piece = 0;
        while piece < 12 {
            let mut sq = 0;
            while sq < 64 {
                let (s, v) = splitmix64(state);
                state = s;
                keys.piece_square[piece][sq] = v;
                sq += 1;
            }
            piece += 1;
        }

        let mut i = 0;
        while i < 16 {
            let (s, v) = splitmix64(state);
            state = s;
            keys.castling[i] = v;
            i += 1;
        }

        let mut i = 0;
        while i < 8 {
            let (s, v) = splitmix64(state);
            state = s;
            keys.ep_file[i] = v;
            i += 1;
        }

        let (_, v) = splitmix64(state);
        keys.side = v;
        keys
    }
}

pub static ZOBRIST: Zobrist = Zobrist::build();
