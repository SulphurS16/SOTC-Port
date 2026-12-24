//! Sorting and chance.

use std::sync::atomic::{AtomicU64, Ordering::*};

pub type Compare = game_fn!(fn(*const u8, *const u8) -> i32);

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, qsort, bsearch, rand, srand);
}

static SEED: AtomicU64 = AtomicU64::new(1);

game! {
/// One of `n` in order that is like `key`; null: none is.
fn bsearch(key: *const u8, from: *const u8, n: usize, size: usize, compare: game_fn!(fn(*const u8, *const u8) -> i32)) -> *const u8 {
    let (mut lo, mut n) = (from, n);
    while n > 0 {
        let at = lo.add(n / 2 * size);
        match compare(key, at) {
            0 => return at,
            c if c > 0 => (lo, n) = (at.add(size), n - n / 2 - 1),
            _ => n /= 2,
        }
    }
    std::ptr::null()
}
/// Thirty bits of a 64-bit row of numbers.
fn rand() -> i32 {
    let next = |x: u64| x.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(1);
    let x = SEED.fetch_update(Relaxed, Relaxed, |x| Some(next(x))).unwrap_or(0);
    (next(x) >> 32) as i32 & 0x3FFF_FFFF
}
fn srand(seed: u32) {
    SEED.store(seed as u64, Relaxed);
}
/// What is equal stands in the order the original leaves it in: lists the game shows or picks from depend on that. So the way is its own: quicksort about the median of nine, what equals the
/// pivot kept together, by a heap where that goes too deep, by insertion from 32 things down.
fn qsort(at: *mut u8, n: usize, size: usize, compare: Option<Compare>) {
    if let Some(f) = compare
        && !at.is_null()
        && size != 0
    {
        Sort { size, f }.sort(at, n, n);
    }
}
}

struct Sort {
    size: usize,
    f: Compare,
}
impl Sort {
    fn cmp(&self, a: *mut u8, b: *mut u8) -> i32 {
        // SAFETY: two things of the list the game gave, for its own function.
        unsafe { (self.f)(a, b) }
    }
    fn swap(&self, a: *mut u8, b: *mut u8) {
        if a != b {
            // SAFETY: two different things of the list.
            unsafe { std::ptr::swap_nonoverlapping(a, b, self.size) };
        }
    }
    fn on(&self, a: *mut u8, n: usize) -> *mut u8 {
        a.wrapping_add(n * self.size)
    }
    fn back(&self, a: *mut u8, n: usize) -> *mut u8 {
        a.wrapping_sub(n * self.size)
    }
    fn count(&self, a: *mut u8, b: *mut u8) -> usize {
        (b as usize - a as usize) / self.size
    }
    /// The middle one of three to the middle.
    fn three(&self, a: *mut u8, b: *mut u8, c: *mut u8) {
        if self.cmp(b, a) < 0 {
            self.swap(a, b);
        }
        if self.cmp(c, b) < 0 {
            self.swap(b, c);
        }
        if self.cmp(b, a) < 0 {
            self.swap(a, b);
        }
    }

    fn sort(&self, mut first: *mut u8, mut n: usize, mut deep: usize) {
        while n > 32 && deep > 0 {
            let (a, b) = self.part(first, n);
            deep = deep / 2 + deep / 4;
            let (left, right) = (self.count(first, a), self.count(b, self.on(first, n)));
            if left > right {
                self.sort(b, right, deep);
                n = left;
            } else {
                self.sort(first, left, deep);
                (first, n) = (b, right);
            }
        }
        if n > 32 { self.heap(first, n) } else { self.insert(first, n) }
    }

    /// Smaller ones to the front, larger ones to the end; what lies between, from and to, equals the pivot.
    fn part(&self, first: *mut u8, n: usize) -> (*mut u8, *mut u8) {
        let (last, mid, top) = (self.on(first, n), self.on(first, n / 2), self.on(first, n - 1));
        if n - 1 > 40 {
            let s = (n - 1) / 8 + 1;
            self.three(first, self.on(first, s), self.on(first, 2 * s));
            self.three(self.back(mid, s), mid, self.on(mid, s));
            self.three(self.back(top, 2 * s), self.back(top, s), top);
            self.three(self.on(first, s), mid, self.back(top, s));
        } else {
            self.three(first, mid, top);
        }
        let (mut a, mut b) = (mid, self.on(mid, 1));
        while first < a && self.cmp(self.back(a, 1), a) == 0 {
            a = self.back(a, 1);
        }
        while b < last && self.cmp(b, a) == 0 {
            b = self.on(b, 1);
        }
        let (mut up, mut down) = (b, a);
        loop {
            while up < last {
                let c = self.cmp(a, up);
                if c > 0 {
                    break;
                }
                if c == 0 {
                    self.swap(b, up);
                    b = self.on(b, 1);
                }
                up = self.on(up, 1);
            }
            while first < down {
                let one = self.back(down, 1);
                let c = self.cmp(one, a);
                if c > 0 {
                    break;
                }
                if c == 0 {
                    a = self.back(a, 1);
                    self.swap(a, one);
                }
                down = one;
            }
            match (down == first, up == last) {
                (true, true) => return (a, b),
                // No room in front: the pivot moves up.
                (true, false) => {
                    self.swap(a, b);
                    if b != up {
                        self.swap(a, up);
                    }
                    (a, b, up) = (self.on(a, 1), self.on(b, 1), self.on(up, 1));
                }
                // None behind: it moves down.
                (false, true) => {
                    (down, a, b) = (self.back(down, 1), self.back(a, 1), self.back(b, 1));
                    self.swap(down, a);
                    self.swap(a, b);
                }
                _ => {
                    down = self.back(down, 1);
                    self.swap(up, down);
                    up = self.on(up, 1);
                }
            }
        }
    }

    /// Lets the thing at `i` of a heap of `n` sink to the bottom, and rise again as far as `top` at most.
    fn sink(&self, a: *mut u8, top: usize, n: usize) {
        let mut i = top;
        let mut j = 2 * i + 2;
        while j <= n {
            if j == n || self.cmp(self.on(a, j), self.on(a, j - 1)) < 0 {
                j -= 1;
            }
            self.swap(self.on(a, i), self.on(a, j));
            i = j;
            j = 2 * i + 2;
        }
        while i > top {
            let p = (i - 1) / 2;
            if self.cmp(self.on(a, i), self.on(a, p)) <= 0 {
                break;
            }
            self.swap(self.on(a, i), self.on(a, p));
            i = p;
        }
    }
    fn heap(&self, a: *mut u8, mut n: usize) {
        for i in (0..n / 2).rev() {
            self.sink(a, i, n);
        }
        while n > 1 {
            n -= 1;
            self.swap(a, self.on(a, n));
            self.sink(a, 0, n);
        }
    }

    fn insert(&self, first: *mut u8, n: usize) {
        for k in 1..n {
            let one = self.on(first, k);
            let mut to = one;
            if self.cmp(one, first) < 0 {
                to = first;
            } else {
                while self.cmp(one, self.back(to, 1)) < 0 {
                    to = self.back(to, 1);
                }
            }
            if to != one {
                // SAFETY: from `to` to the end of `one`, all within the list.
                unsafe { std::slice::from_raw_parts_mut(to, one as usize - to as usize + self.size) }.rotate_right(self.size);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    game! {
    fn by_low_half(a: *const u8, b: *const u8) -> i32 {
        let (a, b) = unsafe { (*(a as *const u32) & 0xFFFF, *(b as *const u32) & 0xFFFF) };
        (a > b) as i32 - (a < b) as i32
    }
    }
    #[test]
    fn sorts() {
        for (n, m) in [(0, 1), (1, 1), (2, 1), (31, 5), (33, 7), (40, 3), (41, 50), (100, 1), (1000, 13), (5000, 70000)] {
            unsafe { srand(n as u32 + 9) };
            let v: Vec<u32> = (0..n).map(|i| (unsafe { rand() } as u32 % m) | (i as u32) << 16).collect();
            let mut s = v.clone();
            unsafe { qsort(s.as_mut_ptr() as *mut u8, s.len(), 4, Some(by_low_half)) };
            assert!(s.windows(2).all(|w| w[0] & 0xFFFF <= w[1] & 0xFFFF), "{n} of {m}");
            let (mut a, mut b) = (v, s);
            a.sort();
            b.sort();
            assert_eq!(a, b);
            // The way for lists that go too deep.
            let mut h = a.clone();
            Sort { size: 4, f: by_low_half }.heap(h.as_mut_ptr() as *mut u8, h.len());
            assert!(h.windows(2).all(|w| w[0] & 0xFFFF <= w[1] & 0xFFFF));
        }
    }
}
