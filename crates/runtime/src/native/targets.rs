//! The game's targets: their memory, which is only names here, and their sizes, changed while the game runs (Render Scale, Resolution, Aspect Ratio, Window Size, Shadow Quality).
//!
//! All pictures of the game's that go by the screen's size are in one object of its display's (+0x80; `ViewportRenderTargets`, 0x4d88 bytes): 144 of them at its beginning, the
//! views and materials made of them behind. 0x9aef0 makes it for a size, 0x9ac10 lets all of them go, and whoever keeps something of the frame before goes by its number at +0x4d80,
//! which goes up when they are others (0xa1cd0; the engine changes between its three sets that way on a PS4 Pro). So for another size the object is made anew where it stands, and
//! what comes out as large as it was stays the old one: the rain's and the particles' depth from above, which aren't drawn every frame. When: where the main thread, at the beginning
//! of its frame, has waited for the last one's drawing to be over (0xbd0a0). Nobody draws then, and it hasn't laid out menus yet, which takes materials made of targets.
//!
//! **Their memory.** On the console all of them share one block (`RTAllocator`: 322 MiB, on a Pro 573), which the object takes when it is made (0x9b778). The card has its own images of
//! them, nothing ever looked into the block, and a larger size needed a larger one. Now the block is a stretch of addresses with nothing behind it, large enough for any size.

use super::patch::{base, own, rd, wr};
use super::{core, frame};
use crate::window::Sizes;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

own! {
    rendered(also): 0xbd0a0, fn(u64), rendered;
}

/// Where the names are: addresses of the game's range nothing else goes to, a stretch each time the targets are made, some of which are there at once.
const NAMES: u64 = 0xC0_0000_0000;
const STRETCH: u64 = 32 << 30;
const STRETCHES: u64 = 8;
/// The object: its size, its 144 targets, which set is drawn with, and its number.
const SIZE: usize = 0x4d88;
const TARGETS: u64 = 144;
const SET: u64 = 0x3b70;
const NUMBER: u64 = 0x4d80;

/// Whether an address is only a name.
pub fn is_name(a: u64) -> bool {
    (NAMES..NAMES + STRETCH * STRETCHES).contains(&a)
}
/// Something looked at a name: it gets a page after all. (Not meant to happen; said by whoever asks.)
pub fn touched(a: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a page of the range the port has reserved for the game's addresses, where nothing else is.
    is_name(a) && !unsafe { VirtualAlloc((a & !0xFFFF) as _, 0x1_0000, MEM_COMMIT, PAGE_READWRITE) }.is_null()
}

/// In place of the block the targets' allocator asks the engine for: +0x58 how large it is, +0x60 where.
extern "sysv64" fn block(_allocator: u64, _bytes: u64, _alignment: u64, _kind: u32) -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // (The allocator lets go what is in its own list, where this isn't: a few hundred bytes for each change.)
    let b = Box::leak(Box::new([0u64; 16]));
    b[0x58 / 8] = STRETCH;
    b[0x60 / 8] = NAMES + NEXT.fetch_add(1, Relaxed) % STRETCHES * STRETCH;
    b.as_ptr() as u64
}

/// The object's call for its block goes to `block`.
pub fn install(p: &mut crate::patch::Patcher) {
    if let Err(e) = super::patch::call(p, 0x9b778, 0x479a0, block as *const () as u64) {
        crate::error!("native: the targets' memory: {e}: they take the console's");
    }
}

fn game1(at: u64) -> extern "sysv64" fn(u64) {
    // SAFETY: a function of the game's that takes one pointer.
    unsafe { std::mem::transmute(base() + at) }
}

/// The main thread waits for the last frame's drawing: behind that is the place for other sizes.
extern "sysv64" fn rendered(thread: u64) {
    if let Some(f) = own::rendered() {
        f(thread);
    }
    if let Some(to) = crate::window::other_sizes() {
        // SAFETY: the engine's display, once it has one; nobody draws until this thread hands the next frame over.
        unsafe {
            match rd::<u64>(base() + DISPLAY) {
                0 => crate::window::sizes_changed(),
                display => change(display, to),
            }
        }
    }
}
/// Where the engine keeps its display object.
const DISPLAY: u64 = 0x2ed_3670;

/// The description the engine makes a display buffer with (0x95c3a): one level, one layer, memory of the card's kind.
#[repr(C)]
struct Info {
    numbers: [u32; 3],
    flags: [u8; 12],
    heap: u64,
    more: [u64; 3],
    last: u64,
}

/// # Safety
/// `display` is the engine's display object, and no other thread draws.
unsafe fn change(display: u64, to: Sizes) {
    type Make = extern "sysv64" fn(u64, *const [u32; 8], u32, u32, u32, u32);
    type Texture = extern "sysv64" fn(u32, u32, u32, u32, u32, u32, u32, u32, *const i8, *const Info) -> u64;
    type Alias = extern "sysv64" fn(u64, u32, u32, u32, u32) -> u64;
    let (t, from) = (std::time::Instant::now(), crate::window::sizes());
    let settled = frame::settled();
    // SAFETY: the engine's own functions on its own objects, in the order its own display setup (0x95a90) and its change of mode (0x95690) have them.
    unsafe {
        let object: u64 = rd(display + 0x80);
        if object == 0 {
            return;
        }
        // Nothing is on its way to the display, the thread that hands pictures to it gone (0x95760 starts another one).
        game1(0x956e0)(display);
        crate::window::set_sizes(to);
        crate::title_patches::resized(base(), display);
        let let_go = |t: u64| {
            if t != 0 {
                let f: extern "sysv64" fn(u64) = std::mem::transmute(rd::<u64>(rd::<u64>(t) + 8));
                f(t);
            }
        };
        if to.output != from.output {
            let (w, h) = to.output;
            let (texture, alias): (Texture, Alias) = (std::mem::transmute(base() + 0x97a50), std::mem::transmute(base() + 0x96f70));
            for (own, view) in [(0x18, 0x8), (0x20, 0x10)] {
                let (old, old_view): (u64, u64) = (rd(display + own), rd(display + view));
                let info = Info {
                    numbers: [0; 3],
                    flags: [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                    heap: base() + super::textures::CARD_HEAP,
                    more: rd(base() + 0x2dd_9fa8),
                    last: 0,
                };
                let t = texture(w, h, 1, 1, 1, 0x19, 3, 0, c"DisplayBuffer".as_ptr(), &info);
                wr(display + own, t);
                wr(display + view, alias(t, 0, w, h, 1));
                let_go(old_view);
                let_go(old);
            }
        }
        // The targets: made anew, those that come out as they were put back, the others let go.
        let mut old = vec![0u64; SIZE / 8];
        std::ptr::copy_nonoverlapping(object as *const u64, old.as_mut_ptr(), SIZE / 8);
        let (set, number): (u32, u32) = (rd(object + SET), rd(object + NUMBER));
        let numbers = [1600, 900, 1920, 1080, to.render.0, to.render.1, to.output.0, to.output.1];
        let make: Make = std::mem::transmute(base() + 0x9aef0);
        make(object, &numbers, to.shadows, 0, 0, 0x400);
        let mut kept = 0;
        for i in 0..TARGETS {
            let (a, b) = (old[i as usize], rd::<u64>(object + 8 * i));
            // (Width, height, depth, layers, levels; and its format, kind, use and samples.)
            if a != 0 && b != 0 && rd::<[u32; 5]>(a + 0x198) == rd::<[u32; 5]>(b + 0x198) && rd::<u32>(a + 0x60) == rd::<u32>(b + 0x60) {
                wr(object + 8 * i, a);
                old[i as usize] = b;
                kept += 1;
            }
        }
        wr(object + SET, set);
        wr(object + NUMBER, number.wrapping_add(1));
        [0x9fba0, 0xa0290, 0xa0a60].into_iter().for_each(|f| game1(f)(object));
        game1(0x9ac10)(old.as_ptr() as u64);
        game1(0x95760)(display);
        super::sizes_told();
        crate::info!(
            "native: sizes: the scene {:?}, the picture {:?}, shadow maps {} instead of {:?}, {:?}, {}: {kept} of {TARGETS} targets as they were, {:.1} ms{}",
            to.render, to.output, to.shadows, from.render, from.output, from.shadows, t.elapsed().as_secs_f64() * 1e3, if settled { "" } else { " (the card wasn't done)" }
        );
    }
}
