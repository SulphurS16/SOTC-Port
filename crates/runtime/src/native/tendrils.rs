//! The black tendrils that come out of a fallen colossus and strike Wander (the remake's `death_tentacle.cpp`: a task for each, one step a frame, 0x843610).
//!
//! Each flies to him on a curve that is laid anew in every step, from where it is to the bone it wants. Near him (state 7) it is let go, and with that its smoke dies away, once the rest
//! of the curve takes less than two steps. At thirty frames a second that is a fifteenth of a second, and it always comes to that. With shorter steps the tendril comes to rest 20 cm before the
//! bone, where every new curve takes 27 thousandths of a second: above 75 frames a second it was only let go when a frame happened to last longer, and until then it hung on him. Players
//! saw the last one stay until the picture went dark (issue 13). Here it is asked with a console's steps, whatever the frame rate.
//!
//! Then it is pulled in (state 8, nothing of it is seen any more): a point of its 201 a step and those a step's way from the bone besides, two a step on a console. With short steps that stood still
//! for the same reason; here they go by the time that has passed.
use super::patch::{base, own, rd, wr};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

own! {
    step(also): 0x843610, fn(u64) -> u64, step;
}
/// The play's step for it, in seconds (0x325de9c).
const STEP: u64 = 0x325de9c;
/// A console's step.
const WHOLE: f32 = 1.0 / 30.0;

/// `native tendrils apart`: as the game does it, to compare.
pub static MENDED: AtomicBool = AtomicBool::new(true);

/// Whether a tendril is let go: what is left of its way takes less than two of a console's steps, or it would be there with the next.
/// `needs`: seconds for the rest; `pace`: how fast its own time goes; `speed`, `far`: metres a second, metres.
fn arrived(needs: f32, pace: f32, speed: f32, far: f32) -> bool {
    needs < 2.0 * WHOLE * pace || speed * WHOLE * pace >= far
}

/// Which point a tendril is to be pulled in to next, so many seconds after the first: two in a console's step.
fn pulled(seconds: f32) -> i32 {
    1 + (seconds.max(0.0) * 2.0 / WHOLE + 0.01) as i32
}

/// Before its step: what is so by a console's steps is so by the game's own question ("had" so many seconds of the way, "needs" so many for all of it), too.
unsafe fn by_time(this: u64) {
    // SAFETY: the game's own record of the tendril.
    unsafe {
        match rd::<i32>(this + 0x70) {
            7 => (),
            8 => {
                let needs: f32 = rd(this + 0x1E0);
                let next = rd::<i32>(this + 0x368) < pulled(rd(this + 0x80));
                return wr(this + 0x1E4, if next { needs + needs.abs() * 0.01 + 1e-4 } else { 0.0 });
            }
            _ => return,
        }
        let (end, to, way): ([f32; 3], [f32; 3], [f32; 3]) = (rd(this + 0x1C0), rd(this + 0x1A0), rd(this + 0x1D0));
        let far = (0..3).map(|k| (end[k] - to[k]).powi(2)).sum::<f32>().sqrt();
        let speed = way.iter().map(|v| v * v).sum::<f32>().sqrt();
        let (needs, had): (f32, f32) = (rd(this + 0x1E0), rd(this + 0x1E4));
        if had <= needs && arrived(needs, rd(this + 0x370), speed, far) {
            wr(this + 0x1E4, needs + needs.abs() * 0.01 + 1e-4);
        }
    }
}

/// `native tendrils tell`: each one's numbers, step by step, into `tendrils.txt` of the run's folder.
pub static TELL: AtomicBool = AtomicBool::new(false);
static OUT: Mutex<Option<std::io::BufWriter<std::fs::File>>> = Mutex::new(None);

extern "sysv64" fn step(this: u64) -> u64 {
    if MENDED.load(Relaxed) {
        // SAFETY: the game calls this with its own record of the tendril.
        unsafe { by_time(this) };
    }
    let r = own::step().map_or(0, |f| f(this));
    if TELL.load(Relaxed) {
        use std::io::Write;
        let mut o = OUT.lock();
        if o.is_none() {
            *o = crate::run_dir().and_then(|d| std::fs::File::create(d.join("tendrils.txt")).ok()).map(std::io::BufWriter::new);
        }
        if let Some(f) = o.as_mut() {
            // SAFETY: the game's own record of the tendril, which its step has just worked on.
            unsafe {
                let at = |o: u64| -> [f32; 3] { rd(this + o) };
                let (i, x): (fn(u64) -> i32, fn(u64) -> f32) = (|a| rd(a), |a| rd(a));
                let (end, to, way) = (at(0x1C0), at(0x1A0), at(0x1D0));
                let far = (0..3).map(|k| (end[k] - to[k]).powi(2)).sum::<f32>().sqrt();
                let fast = way.iter().map(|v| v * v).sum::<f32>().sqrt();
                let _ = writeln!(f, "{this:x} {:.5} state {} {} point {} of {} time {:.3} of {:.3} needs {:.4} had {:.4} rate {:.2} speed {:.2} far {far:.3} fast {fast:.2} end {:.2} {:.2} {:.2} done {} ", x(base() + STEP), i(this + 0x70), i(this + 0x74), i(this + 0x368), i(this + 0xC8), x(this + 0x80), x(this + 0x7C), x(this + 0x1E0), x(this + 0x1E4), x(this + 0x370), x(this + 0x378), end[0], end[1], end[2], rd::<u8>(this + 0x84)).and_then(|_| f.flush());
            }
        }
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn let_go_at_every_rate() {
        // (Run 20270101-185235, 120 frames a second: at rest before the bone for most of a second; at 30 it is let go at once.)
        assert!(arrived(0.0275, 1.0, 0.9, 0.215));
        // (On its way still: run 20270101-185247, 30 frames a second, a step before the last.)
        assert!(!arrived(0.0822, 1.0, 12.55, 0.678));
        assert!(!arrived(0.3826, 1.0, 9.3, 1.041));
        // (There with the next step.)
        assert!(arrived(0.2, 1.0, 15.0, 0.45));
    }

    #[test]
    fn pulled_in_as_fast_at_every_rate() {
        // (As the console has it: 2, 4, 6 ... after each step, of which the second point of each comes by being near.)
        assert_eq!((0..4).map(|n| pulled(n as f32 / 30.0)).collect::<Vec<_>>(), [1, 3, 5, 7]);
        for rate in [60, 120, 240, 500] {
            let mut at = 0;
            let steps = (0..).find(|n| {
                at += (at < pulled(*n as f32 / rate as f32)) as i32;
                at == 201
            });
            assert!((steps.unwrap() as f32 / rate as f32 - 200.0 / 60.0).abs() < 0.05, "{rate}: {steps:?}");
        }
    }
}
