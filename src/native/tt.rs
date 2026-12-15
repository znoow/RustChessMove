use core::sync::atomic::{AtomicU8, AtomicU64, Ordering};

use crate::native::types::Move;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    Upper = 1,
    Lower = 2,
    Exact = 3,
}

impl Bound {
    #[inline(always)]
    fn from_bits(bits: u64) -> Bound {
        match bits & 3 {
            1 => Bound::Upper,
            2 => Bound::Lower,
            3 => Bound::Exact,
            _ => Bound::None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TtEntry {
    pub mv: Move,
    pub score: i32,
    pub eval: i32,
    pub depth: i32,
    pub bound: Bound,
}

struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

#[repr(align(64))]
struct Bucket {
    slots: [Slot; 4],
}

impl Bucket {
    fn new() -> Bucket {
        Bucket {
            slots: [
                Slot { check: AtomicU64::new(0), data: AtomicU64::new(0) },
                Slot { check: AtomicU64::new(0), data: AtomicU64::new(0) },
                Slot { check: AtomicU64::new(0), data: AtomicU64::new(0) },
                Slot { check: AtomicU64::new(0), data: AtomicU64::new(0) },
            ],
        }
    }
}

fn pack(mv: Move, score: i32, eval: i32, depth: i32, bound: Bound, age: u8) -> u64 {
    (mv.raw() as u64)
        | (((score as i16) as u16 as u64) << 16)
        | (((eval as i16) as u16 as u64) << 32)
        | ((depth.clamp(0, 255) as u64) << 48)
        | ((bound as u64) << 56)
        | (((age & 63) as u64) << 58)
}

fn unpack(data: u64) -> (TtEntry, u8) {
    let entry = TtEntry {
        mv: Move::from_raw(data as u16),
        score: ((data >> 16) as u16 as i16) as i32,
        eval: ((data >> 32) as u16 as i16) as i32,
        depth: ((data >> 48) & 0xFF) as i32,
        bound: Bound::from_bits(data >> 56),
    };
    (entry, ((data >> 58) & 63) as u8)
}

/// `count` empty buckets, taken from the allocator already zeroed: the operating system hands
/// out zero pages for free, so a new table costs no time to fill (64 MiB took about 25 ms)
/// and its memory is only committed as the search touches it.
fn zeroed_buckets(count: usize) -> Vec<Bucket> {
    let Ok(layout) = std::alloc::Layout::array::<Bucket>(count) else {
        return (0..count).map(|_| Bucket::new()).collect();
    };
    // SAFETY: the layout has a non-zero size (count >= 1, buckets are 64 bytes). An all-zero
    // `Bucket` is valid (it only holds atomics, zero is `Bucket::new()`), the pointer comes from
    // the global allocator with exactly this layout, and length and capacity are both `count`.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<Bucket>();
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Vec::from_raw_parts(ptr, count, count)
    }
}

pub struct TranspositionTable {
    buckets: Vec<Bucket>,
    age: AtomicU8,
}

impl TranspositionTable {
    pub fn new(megabytes: usize) -> TranspositionTable {
        let count = (megabytes.max(1) * 1024 * 1024 / core::mem::size_of::<Bucket>()).max(1);
        TranspositionTable { buckets: zeroed_buckets(count), age: AtomicU8::new(0) }
    }

    pub fn clear(&self) {
        for bucket in &self.buckets {
            for slot in &bucket.slots {
                slot.check.store(0, Ordering::Relaxed);
                slot.data.store(0, Ordering::Relaxed);
            }
        }
        self.age.store(0, Ordering::Relaxed);
    }

    pub fn new_search(&self) {
        let next = (self.age.load(Ordering::Relaxed) + 1) & 63;
        self.age.store(next, Ordering::Relaxed);
    }

    #[inline(always)]
    fn index(&self, key: u64) -> usize {
        ((key as u128 * self.buckets.len() as u128) >> 64) as usize
    }

    #[inline(always)]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        {
            let bucket = &self.buckets[self.index(key)];
            unsafe {
                core::arch::x86_64::_mm_prefetch(
                    bucket as *const Bucket as *const i8,
                    core::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }

    #[inline(always)]
    pub fn probe(&self, key: u64) -> Option<TtEntry> {
        let bucket = &self.buckets[self.index(key)];
        for slot in &bucket.slots {
            let data = slot.data.load(Ordering::Relaxed);
            let check = slot.check.load(Ordering::Relaxed);
            if data != 0 && check ^ data == key {
                return Some(unpack(data).0);
            }
        }
        None
    }

    pub fn store(&self, key: u64, mv: Move, score: i32, eval: i32, depth: i32, bound: Bound) {
        let bucket = &self.buckets[self.index(key)];
        let age = self.age.load(Ordering::Relaxed);
        let mut victim = 0usize;
        let mut victim_value = i32::MAX;

        for (i, slot) in bucket.slots.iter().enumerate() {
            let data = slot.data.load(Ordering::Relaxed);
            let check = slot.check.load(Ordering::Relaxed);
            if data == 0 {
                victim = i;
                break;
            }
            let (old, old_age) = unpack(data);
            if check ^ data == key {
                let kept = if mv.is_none() { old.mv } else { mv };
                if bound == Bound::Exact || depth + 4 > old.depth || old_age != age {
                    let packed = pack(kept, score, eval, depth, bound, age);
                    slot.data.store(packed, Ordering::Relaxed);
                    slot.check.store(packed ^ key, Ordering::Relaxed);
                }
                return;
            }
            let relative_age = ((64 + age - old_age) & 63) as i32;
            let value = old.depth - 8 * relative_age;
            if value < victim_value {
                victim_value = value;
                victim = i;
            }
        }

        let packed = pack(mv, score, eval, depth, bound, age);
        let slot = &bucket.slots[victim];
        slot.data.store(packed, Ordering::Relaxed);
        slot.check.store(packed ^ key, Ordering::Relaxed);
    }

    pub fn hashfull(&self) -> usize {
        let age = self.age.load(Ordering::Relaxed);
        let sample = self.buckets.len().min(250);
        let mut used = 0usize;
        for bucket in &self.buckets[..sample] {
            for slot in &bucket.slots {
                let data = slot.data.load(Ordering::Relaxed);
                if data != 0 && unpack(data).1 == age {
                    used += 1;
                }
            }
        }
        used * 1000 / (sample * 4)
    }
}
