//! Numbers that can be changed while the game runs, for comparing within one session: first values from `SOTC_*` environment variables, then `tune <name> <value>` on the
//! control channel.

use std::sync::atomic::{AtomicI64, Ordering};

/// Semaphore signals hand the count to waiting threads in queue order and
/// wake only those (`SOTC_SEMA_WAKE`, 1); 0 wakes every waiter to race for it
/// (the title's seven job workers wait on one semaphore).
pub const SEMA_WAKE: usize = 0;
/// Pause instructions a contended guest mutex spins before parking
/// (`SOTC_MUTEX_SPINS`, 4000; ~140 cycles each on the laptop's CPU; 400 with 8
/// or fewer logical processors, `thread::apply_cpu_budget`).
pub const MUTEX_SPINS: usize = 1;
/// Pause instructions between clock reads in the helper threads' spin
/// loops (`SOTC_SPIN_PAUSES`, 1): a performance-counter read and its 128-bit
/// division cost more than a pause, also to the core's other hyperthread.
pub const SPIN_PAUSES: usize = 2;
/// The HR-timer thread's last stretch before a deadline (`SOTC_HRT_SPIN`, -1;
/// 0 with 8 or fewer logical processors, `thread::apply_cpu_budget`):
/// 1 spins it (a condvar wait to ~1.5 ms before, then a spin), 0 only
/// sleeps (Windows sleeps wake on a 0.5 ms grid: a 100 us timer fires after
/// ~500 us), -1 spins when the frame rate may exceed the game's 30 fps limit
/// (`equeue::precise_timers`). The title's engine polls with 100 us timers in
/// its waits (~6,000-14,000 per second): late ones held the cave at ~57 fps
/// uncapped on a fast desktop, ~65 with precise ones (LOG: the game's own
/// frame on the desktop); the spin costs ~0.5 core.
pub const HRT_SPIN: usize = 3;
/// The game's own frame-rate mode (`SOTC_FRAME_CAP`; -1 and 0 its unlocked one,
/// as always here; 1 or 60 for tests: 30 as on a PS4, or 60;
/// `videoout::frame_cap`).
pub const FRAME_CAP: usize = 4;
/// Guest threads of SceKernel priority at or above (numerically at most)
/// this run above normal on the host, as the renderer's (`SOTC_GUEST_PRIO`,
/// 256; 0: all normal): the title's sound mixer (`sndx_out_thread`) and
/// render submission ask for 256, its job workers for 552, as the PS4
/// schedules them. Applied when a thread starts and to every thread on
/// `tune guest_prio`; an in-run A/B at the 31% clamp measured no difference
/// in underruns or fps (LOG: Playtest of 0.3.1).
pub const GUEST_PRIO: usize = 5;
/// Measurement only: the wet output of NGS2 reverb racks scaled by this many
/// dB (`SOTC_REV_DB`, 0), for comparing reverb levels with a PS4 recording.
pub const REV_DB: usize = 6;
/// Measurement only: with N > 0 the reverb output gain cycles through 0,
/// +12, +18 and +24 dB (on top of `rev_db`), then 0 dB with voice ports 4-7
/// taking port & 3's volume and matrix (as before they had their own), in
/// windows of N seconds of rendered audio, each window's start logged with
/// its frame in the audio dump (`SOTC_REV_AB`, 0).
pub const REV_AB: usize = 7;
/// Measurement only: NGS2 voice routing as before 0.3.3 (`SOTC_NGS2_COMPAT`,
/// 0; bit mask): 1 = a killed sampler voice keeps its patches, 2 = voice
/// ports 4-7 take port & 3's volume and matrix.
pub const NGS2_COMPAT: usize = 8;
/// The NGS2 mixer computes with flush-to-zero and denormals-are-zero set
/// whatever the calling thread's MXCSR (`SOTC_NGS2_FTZ`, 1; Windows' initial
/// 0x1F80 has neither, `ps4_fpu` sets both): the reverbs' and filters'
/// decaying tails reach subnormal values, which the CPU handles ~100 times
/// slower (values below 1e-38: no audible difference). The thread's MXCSR is
/// restored when the call returns.
pub const NGS2_FTZ: usize = 9;
/// Guest threads start with the PS4's floating-point state: MXCSR 0x9FC0
/// (exceptions masked, flush-to-zero, denormals-are-zero) and x87 control
/// word 0x037F, the default environment of the title's own libc
/// (`__fe_dfl_env` in libc.prx), where Windows starts threads with 0x1F80
/// (denormals kept, and ~100 times slower) and 0x027F (`SOTC_PS4_FPU`, 1).
pub const PS4_FPU: usize = 10;
/// The NGS2 mixer skips what silence passes through unchanged
/// (`SOTC_NGS2_IDLE`, 1): the mixing of silent voice outputs, a submixer's
/// filters on silent input while they have no state left (silence out, bit
/// for bit), and reverbs and delays on silent input once their state has
/// died away under -180 dB (it is then cleared).
pub const NGS2_IDLE: usize = 11;
/// The NGS2 mixer's lanes in vector form (`SOTC_NGS2_VEC`, 1): the matrix
/// and direct mixes over all eight lanes with a mask, a voice's filter
/// bands in one pass (0: the lane loops and band-by-band passes before;
/// the same output bit for bit).
pub const NGS2_VEC: usize = 12;
/// The NGS2 mixer's helper thread (`SOTC_NGS2_THREADS`, 1): with 8 or more
/// sampler voices playing, a second thread renders every other one
/// (decoding, envelope, filters, peak) while the rendering thread does the
/// rest; the routing stays in the voices' order (the same mix bit for bit).
pub const NGS2_THREADS: usize = 13;
/// NGS2 click guards (`SOTC_NGS2_FADES`, 3): bit 0, sampler voices fade in
/// over 64 samples at PLAY and a voice stopped or killed while playing ends
/// with its next 64 samples faded out; bit 1, changes of a port's levels
/// (volume x matrix) ramp across the next grain.
pub const NGS2_FADES: usize = 14;
/// NGS2 reverb racks (`SOTC_NGS2_REV8`, 1): bit 0, a late reverb of its own
/// in every output channel but the LFE (else FL and FR only).
pub const NGS2_REV8: usize = 15;
/// Raw mouse motion goes into the game camera's pending turn as it arrives
/// (`SOTC_MOUSE_DIRECT`, 1; 0: at the game's pad reads, one a frame, as
/// before - for A/Bs; `input::mouse_motion`).
pub const MOUSE_DIRECT: usize = 16;
/// Contended guest mutexes spin this many pause instructions
/// (`SOTC_MUTEX_SPINS`, 4000), then yield the host thread up to
/// `SOTC_MUTEX_YIELDS` times (0), then park. The title's job workers poll
/// one queue lock: on the throttled host their spinning held every core.
pub const MUTEX_YIELDS: usize = 17;
/// Guest fibers run on stacks of their own, reserved like Windows fibers'
/// (the title's size plus 1 MiB, committed as they grow) instead of the
/// title's contexts: our HLE functions and the exception dispatch for page
/// faults run on the fiber's stack, and
/// the title's 16 KiB job fibers overflowed (`SOTC_FIBER_STACKS`, 1; read
/// at a fiber's first run; fiber.rs).
pub const FIBER_STACKS: usize = 18;
/// What a title job worker does after its scheduler found no runnable job
/// (`SOTC_JOB_IDLE`, 4; `title_patches::job_idle_unlock`): 0 nothing (it
/// searches again at once: ~80% of a core per worker), 1 yields its host
/// thread, n >= 2 also waits after n such rounds in a row (`job_wake`). 64
/// vs 0 in one run each, at >= 2 GHz: Valus's fight frame median 74.5 vs
/// 87.1 ms, process CPU 323 vs 646 ms a frame, the clock 2.79 vs 2.56 GHz
/// with fewer busy cores (run 20261024-195753); the Shrine 127-132 vs
/// 146-161 ms (run -194350). 4 vs 64 (run 20261028-010217, Gaius's arena, 4
/// rounds of 75 s at ~785 MHz): frame medians 179.1/182.2/183.3/180.6 vs
/// 180.2/185.3/198.3/200.5 ms, the job workers 343 vs 835 ms of CPU a
/// second, the process 4.69 vs 5.19 cores.
pub const JOB_IDLE: usize = 19;
/// A job worker idle for `job_idle` rounds waits until something may have
/// made a job runnable -- its scheduler's mutex unlocked by another thread
/// (`hle::kernel::sync::job_wake`) -- up to
/// ~0.5 ms (`SOTC_JOB_WAKE`, 1; 0: sleeps ~0.5 ms).
pub const JOB_WAKE: usize = 20;
/// Anisotropic filtering forced on the title's mipmapped, linearly filtered
/// samplers (`picture::texture_filtering`; not shadow compares): the largest
/// anisotropy, 2-16; 0 the title's own; -1 settings.txt `texture_filtering`.
pub const ANISO: usize = 21;
/// The upscalers' jitter (`upscale`: the title's NDC offset in the
/// vendors' pixels): bit 0 negates x, bit 1 negates y, bit 2 passes none
/// (A/B: a wrong sign blurs a still scene); bit 3 keeps the title's own
/// jitter (+-0.25 px, 8 phases) under a vendor upscaler instead of the
/// whole pixel in 8 x (output / render)^2 phases (read when the method
/// changes).
pub const UPSCALE_JITTER: usize = 22;
/// The upscalers' motion vectors (the title's UV-space current minus
/// previous, scaled to the vendors' pixels pointing back): bit 0 negates x,
/// bit 1 negates y.
pub const UPSCALE_MV: usize = 23;
/// The title's sleeps up to this long (us) only yield the processor
/// (`SOTC_USLEEP_YIELD`, 8; 0: all sleep): its spin waits call usleep(1) every
/// 1,000 pauses, a few microseconds on the console, ~0.5-1 ms in a Windows
/// sleep (timers fire on a grid), so what they wait for was seen that late.
pub const USLEEP_YIELD: usize = 24;
/// New small blocks from the thread-caching allocator (`SOTC_FAST_ALLOC`, 1;
/// 0: the system heap; `falloc.rs`).
pub const FAST_ALLOC: usize = 25;
/// SOTC_TRACE_HLE's calls are logged (`SOTC_HLE_TRACE`, 1): 0 at start and 1
/// for a moment traces a few frames of gameplay without a boot's worth of log.
pub const HLE_TRACE: usize = 26;
/// The job workers' idle rounds count as a streak (`job_idle`) by the time
/// from the previous round's end, its yield included (`SOTC_JOB_STREAK`, 1):
/// counted from its start, a yield that lost the processor for 10-15 ms
/// broke every streak, and a crowded set of processors kept the workers
/// yielding instead of waiting (76 idle waits in a slow second against
/// ~3,000; run 20261107-021016). Walking A/B (run 20261107-111046, 3 rounds of
/// 30 s): medians better in 5 of 6 rounds (colossus 14 29.5 against 31.0 ms),
/// the Shrine's frames over 50 ms 0.26% against 1.42%, p99 44.9 against 51.4.
/// Their job workers above normal (`guest_prio` 600) was worse in all 6.
pub const JOB_STREAK: usize = 27;
/// Upscaling's texture LOD bias (`upscale::lod_bias_bits`): this percent
/// of log2(render / output) -- -1 level at 50% -- added to the pixel
/// programs' texture reads, as the vendors' guides ask, so textures keep the
/// output size's detail; 0 none. Read at the start.
pub const UPS_LOD_BIAS: usize = 28;
/// A release of one of the title's pooled handles whose released flag is
/// set already is left out (`handlepool.rs`; `SOTC_HANDLE_ONCE`, 1): pushed
/// onto the release list again, a handle whose memory its owner may reuse
/// corrupted the list -- the crashes at colossus 11 (2026-10-24,
/// 2026-11-11); a material teardown released one twice 2 minutes after a
/// jump there (run 20261111-143908).
pub const HANDLE_ONCE: usize = 29;
/// The frame limit in frames a second (`SOTC_FPS`; 0: settings.txt `frame_limit`): any number, for
/// comparing the game at several rates (`bytime`).
pub const FPS: usize = 30;
/// The game is told that each frame lasts exactly 1/n s, whatever it takes (`SOTC_PRETEND`; 0: as measured): the same
/// scene by the game's own clock at any rate (`bytime::PRETEND`, read at the start).
pub const PRETEND: usize = 31;
/// The physics, the game's countdowns and its automation step by the frame's real length, at most so many milliseconds
/// (`SOTC_PHYSICS_STEP`, 34: about the console's 30 fps mode; 0: by the display's interval, as the game does; `bytime`).
pub const PHYSICS_STEP: usize = 32;
/// The pads sampled so many times a second of the game's time (`SOTC_INPUT_HZ`, 60; 0: once a frame, as the game does; `bytime`).
pub const INPUT_HZ: usize = 33;
/// Waits of the game's tasks for n > 1 frames last n frames at so many a second of the game's time (`SOTC_FRAME_WAITS`, 60; 0: n frames;
/// `bytime`).
pub const FRAME_WAITS: usize = 34;
/// (Trial, off) the temporal anti-aliasing's shares set as if its history lasted as long as at so many frames a second (`SOTC_AA_HZ`, 0: as the game does; `bytime`).
pub const AA_HZ: usize = 35;
/// The exposure's ring of brightness takes one value per 1/n s of the game's time (`SOTC_EXPOSURE_HZ`, 60; 0: one a frame; `bytime`).
pub const EXPOSURE_HZ: usize = 36;
/// The game's job workers (`SOTC_JOB_WORKERS`, read at the start; 0: the game's 4; it has room for 6, but with 6 long runs stuck
/// loading; `bytime::workers`).
pub const JOB_WORKERS: usize = 37;
/// The game's frame step quantized to whole multiples of 1/120 s, the rest carried to later frames, as on the console
/// (`SOTC_STEP_QUANTUM=1`, read at the start; 0, the default: each frame's real step; `bytime::QUANTIZE`).
pub const STEP_QUANTUM: usize = 38;
/// Memory the renderer lets go is deleted at most so many times a second of real time, as at 30 frames a second (`SOTC_FREE_HZ`, 30;
/// 0: at every frame's end, as the game does; `bytime::FLUSH`).
pub const FREE_HZ: usize = 39;
/// The game's loading screen held while compute programs it loaded aren't made yet (`SOTC_HOLD_LOADING`,
/// 1: those earlier runs dispatched, every one where there is no such list; 2: every compute program; 3: the other programs'
/// translations and parts too; 0: never, the world shows when the game has loaded it; `native::hold`).
pub const HOLD_LOADING: usize = 40;
/// A loading screen held so is let go when nothing more was made for so many seconds (`SOTC_HOLD_CAP`, 120).
pub const HOLD_CAP: usize = 41;
/// Measurement only: the NGS2 bus of this number goes nowhere (`SOTC_BUS_MUTE`, 0: none), to hear which way a sound takes (the numbers after `#` in `SOTC_NGS2_TRACE=1`'s list).
pub const BUS_MUTE: usize = 42;

const TABLE: [(&str, &str, i64); 43] = [
    ("sema_wake", "SOTC_SEMA_WAKE", 1),
    ("mutex_spins", "SOTC_MUTEX_SPINS", 4000),
    ("spin_pauses", "SOTC_SPIN_PAUSES", 1),
    ("hrt_spin", "SOTC_HRT_SPIN", -1),
    ("frame_cap", "SOTC_FRAME_CAP", -1),
    ("guest_prio", "SOTC_GUEST_PRIO", 256),
    ("rev_db", "SOTC_REV_DB", 0),
    ("rev_ab", "SOTC_REV_AB", 0),
    ("ngs2_compat", "SOTC_NGS2_COMPAT", 0),
    ("ngs2_ftz", "SOTC_NGS2_FTZ", 1),
    ("ps4_fpu", "SOTC_PS4_FPU", 1),
    ("ngs2_idle", "SOTC_NGS2_IDLE", 1),
    ("ngs2_vec", "SOTC_NGS2_VEC", 1),
    ("ngs2_threads", "SOTC_NGS2_THREADS", 1),
    ("ngs2_fades", "SOTC_NGS2_FADES", 3),
    ("ngs2_rev8", "SOTC_NGS2_REV8", 1),
    ("mouse_direct", "SOTC_MOUSE_DIRECT", 1),
    ("mutex_yields", "SOTC_MUTEX_YIELDS", 0),
    ("fiber_stacks", "SOTC_FIBER_STACKS", 1),
    ("job_idle", "SOTC_JOB_IDLE", 4),
    ("job_wake", "SOTC_JOB_WAKE", 1),
    ("aniso", "SOTC_ANISO", -1),
    ("ups_jitter", "SOTC_UPS_JITTER", 0),
    ("ups_mv", "SOTC_UPS_MV", 0),
    ("usleep_yield", "SOTC_USLEEP_YIELD", 8),
    ("fast_alloc", "SOTC_FAST_ALLOC", 1),
    ("hle_trace", "SOTC_HLE_TRACE", 1),
    ("job_streak", "SOTC_JOB_STREAK", 1),
    ("ups_lod_bias", "SOTC_UPS_LOD_BIAS", 100),
    ("handle_once", "SOTC_HANDLE_ONCE", 1),
    ("fps", "SOTC_FPS", 0),
    ("pretend", "SOTC_PRETEND", 0),
    ("physics_step", "SOTC_PHYSICS_STEP", 34),
    ("input_hz", "SOTC_INPUT_HZ", 60),
    ("frame_waits", "SOTC_FRAME_WAITS", 60),
    ("aa_hz", "SOTC_AA_HZ", 0),
    ("exposure_hz", "SOTC_EXPOSURE_HZ", 60),
    ("job_workers", "SOTC_JOB_WORKERS", 0),
    ("step_quantum", "SOTC_STEP_QUANTUM", 0),
    ("free_hz", "SOTC_FREE_HZ", 30),
    ("hold_loading", "SOTC_HOLD_LOADING", 1),
    ("hold_cap", "SOTC_HOLD_CAP", 120),
    ("bus_mute", "SOTC_BUS_MUTE", 0),
];
const UNSET: i64 = i64::MIN;
static VALUES: [AtomicI64; TABLE.len()] = [const { AtomicI64::new(UNSET) }; TABLE.len()];

/// (Inlined: one relaxed load where it is read.)
#[inline]
pub fn get(i: usize) -> i64 {
    let v = VALUES[i].load(Ordering::Relaxed);
    if v != UNSET {
        return v;
    }
    from_env(i)
}

/// `get`'s first read of a tunable: its environment variable or default.
#[cold]
#[inline(never)]
fn from_env(i: usize) -> i64 {
    let (_, env, default) = TABLE[i];
    let v = std::env::var(env).ok().and_then(|s| s.parse().ok()).unwrap_or(default);
    VALUES[i].store(v, Ordering::Relaxed);
    v
}

/// Sets `i`'s value for this run unless its environment variable gives one
/// (defaults that depend on the machine, decided at start).
pub fn set_default(i: usize, value: i64) {
    let (_, env, _) = TABLE[i];
    if std::env::var(env).ok().and_then(|s| s.parse::<i64>().ok()).is_none() {
        VALUES[i].store(value, Ordering::Relaxed);
    }
}

pub fn set(name: &str, value: &str) -> Result<(), String> {
    let i = TABLE.iter().position(|t| t.0 == name).ok_or_else(|| format!("unknown tunable '{name}' (known: {})", TABLE.map(|t| t.0).join(", ")))?;
    let v: i64 = value.parse().map_err(|_| format!("tune {name}: '{value}' is not an integer"))?;
    VALUES[i].store(v, Ordering::Relaxed);
    if i == FAST_ALLOC {
        crate::falloc::ON.store(v != 0, Ordering::Relaxed);
    }
    Ok(())
}
