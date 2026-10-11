//! libSceNgs2: the system audio graph -- systems of racks of voices. Sampler
//! voices play waveform data (ATRAC9 through LibAtrac9, or PCM), submixers and
//! the reverb / custom racks mix it, and mastering voices write the render
//! buffers the title then passes to AudioOut.
//!
//! Each `sceNgs2SystemRender` renders one grain: sampler voices decode and
//! resample (pitch, waveform rate) their waveform blocks, then every voice --
//! in patch order, sources before destinations -- sends its output through its
//! ports (volume, matrix levels) into the destination voices' inputs. A
//! submixer's user FX (the title's own DSP routine) runs on its mixed input,
//! on the render thread, without the state lock held. Mastering voices apply
//! their gains and limiter and write render buffer `outputId`.
//!
//! Envelopes run per output sample (durations in samples; every curve type is
//! linear here); STOP enters the release points. Stand-ins (each logged once):
//! filters, compressors, distortion, port delays and the mastering matrix/LFE
//! settings are not applied; the reverb rack (0x2001) is a small comb/allpass
//! reverb driven by the I3DL2 decay time and levels; custom racks (0x4002)
//! pass their input through.

use super::atrac9;
use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::collections::{HashMap, HashSet, VecDeque};

const ERR_INVALID_HANDLE: i32 = 0x804A_0230u32 as i32; // SCE_NGS2_ERROR_INVALID_SYSTEM/RACK/VOICE_HANDLE class
const ERR_INVALID_OPTION: i32 = 0x804A_0081u32 as i32;
const ERR_INVALID_OUT_ADDRESS: i32 = 0x804A_0052u32 as i32;
const ERR_INVALID_VOICE_INDEX: i32 = 0x804A_0261u32 as i32;
const ERR_INVALID_BUFFER: i32 = 0x804A_0050u32 as i32;

// Voice state flags.
const STATE_IN_USE: u32 = 0x1;
const STATE_PLAYING: u32 = 0x2;
const STATE_PAUSED: u32 = 0x4;
const STATE_STOPPED: u32 = 0x8;
const STATE_EMPTY: u32 = 0x20;

// Rack ids.
const RACK_SAMPLER: u32 = 0x1000;
const RACK_SUBMIXER: u32 = 0x2000;
const RACK_REVERB: u32 = 0x2001;
const RACK_MASTERING: u32 = 0x3000;

// Common voice parameter ids.
const PARAM_MATRIX_LEVELS: u32 = 1;
const PARAM_PORT_VOLUME: u32 = 2;
const PARAM_PORT_MATRIX: u32 = 3;
const PARAM_PORT_DELAY: u32 = 4;
const PARAM_PATCH: u32 = 5;
const PARAM_EVENT: u32 = 6;
const PARAM_CALLBACK: u32 = 7;
// Sampler voice parameter ids (as the title sends them).
const SAMPLER_SETUP: u32 = 0x1000_0000;
const SAMPLER_ADD_BLOCKS: u32 = 0x1000_0001;
const SAMPLER_REPLACE_ADDRESS: u32 = 0x1000_0002;
const SAMPLER_FRAME_OFFSET: u32 = 0x1000_0003;
const SAMPLER_EXIT_LOOP: u32 = 0x1000_0004;
const SAMPLER_PITCH: u32 = 0x1000_0005;
const SAMPLER_ENVELOPE: u32 = 0x1000_0006;
// Submixer, reverb, mastering and custom submixer voice parameter ids.
const SUBMIXER_SETUP: u32 = 0x2000_0000;
const SUBMIXER_USER_FX: u32 = 0x2000_0004;
const REVERB_SETUP: u32 = 0x2001_0000;
const REVERB_I3DL2: u32 = 0x2001_0001;
const MASTERING_SETUP: u32 = 0x3000_0000;
const MASTERING_LIMITER: u32 = 0x3000_0003;
const MASTERING_GAINS: u32 = 0x3000_0004;
const MASTERING_OUTPUT: u32 = 0x3000_0005;
const CUSTOM_SUBMIXER_SETUP: u32 = 0x4002_0000;

// Voice events.
const EVENT_PLAY: u32 = 0;
const EVENT_STOP: u32 = 1;
const EVENT_STOP_IMMEDIATELY: u32 = 2;
const EVENT_KILL: u32 = 3;
const EVENT_PAUSE: u32 = 4;
const EVENT_RESUME: u32 = 5;

// Waveform types.
const WAVE_PCM_I8: u32 = 0x10;
const WAVE_PCM_U8: u32 = 0x11;
const WAVE_PCM_I16LE: u32 = 0x12;
const WAVE_PCM_F32LE: u32 = 0x18;
const WAVE_VAG: u32 = 0x1C;
const WAVE_ATRAC9: u32 = 0x40;

const MAX_PORTS: usize = 4;
const MAX_CH: usize = 8;

/// Logs `$($arg)*` the first `$n` times this call site runs.
macro_rules! log_first {
    ($n:expr, $($arg:tt)*) => {{
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < $n {
            crate::info!($($arg)*);
        }
    }};
}

#[derive(Clone, Copy, Default)]
struct BufferInfo {
    buffer: u64,
    size: u64,
    user_data: u64,
    free_handler: u64,
}

struct System {
    buf: BufferInfo,
    sample_rate: u32,
    grain: u32,
    renders: u64,
    /// Peak output level per render buffer since the last report.
    peak: [f32; 4],
    active_peak: usize,
}

struct Rack {
    system: u64,
    buf: BufferInfo,
    voices: Vec<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
enum Kind {
    Sampler,
    Submixer,
    Reverb,
    Mastering,
    Custom,
    #[default]
    Other,
}

fn kind_of(rack_id: u32) -> Kind {
    match rack_id {
        RACK_SAMPLER => Kind::Sampler,
        RACK_SUBMIXER => Kind::Submixer,
        RACK_REVERB => Kind::Reverb,
        RACK_MASTERING => Kind::Mastering,
        0x4000..=0x4FFF => Kind::Custom,
        _ => Kind::Other,
    }
}

#[derive(Clone, Copy)]
struct Port {
    dest: u64,
    /// Destination input bus (destInputId): submixers keep their inputs
    /// apart -- input 0 is mixed, input 1 is the user FX's sidechain.
    input: u32,
    volume: f32,
    matrix: i32,
}

impl Default for Port {
    fn default() -> Self {
        Port { dest: 0, input: 0, volume: 1.0, matrix: -1 }
    }
}

/// Input buses of a voice (`input` holds buses x MAX_CH x grain samples).
fn bus_count(v: &Voice) -> usize {
    if v.kind == Kind::Submixer && v.user_fx[0] != 0 { v.buses.max(2) } else { v.buses.max(1) }
}

/// One waveform block (SceNgs2WaveformBlock, 32 bytes) with the data pointer
/// of the parameter that added it.
#[derive(Clone, Copy, Default, Debug)]
struct Block {
    base: u64,
    offset: u32,
    size: u32,
    repeats: u32,
    skip: u32,
    samples: u32,
    user_data: u64,
}

/// A voice envelope: forward points ramp to their heights over their
/// durations (samples), the last height holds until STOP, then the release
/// points run and the voice ends. Every curve type is linear here.
#[derive(Default)]
struct Envelope {
    points: Vec<(u32, u32, f32)>,
    fwd: usize,
    idx: usize,
    t: u32,
    from: f32,
    height: f32,
    releasing: bool,
    finished: bool,
}

impl Envelope {
    fn restart(&mut self) {
        self.idx = 0;
        self.t = 0;
        self.from = 0.0;
        self.height = if self.points.is_empty() { 1.0 } else { 0.0 };
        self.releasing = false;
        self.finished = false;
    }

    /// Enters the release points; false when there are none.
    fn release(&mut self) -> bool {
        if self.points.len() <= self.fwd || self.releasing {
            return false;
        }
        self.releasing = true;
        self.idx = self.fwd;
        self.t = 0;
        self.from = self.height;
        true
    }

    fn done(&self) -> bool {
        self.finished
    }

    /// The height for the next output sample.
    fn step(&mut self) -> f32 {
        if self.points.is_empty() {
            return 1.0;
        }
        let end = if self.releasing { self.points.len() } else { self.fwd.min(self.points.len()) };
        while self.idx < end {
            let (_curve, dur, target) = self.points[self.idx];
            if self.t < dur {
                self.height = self.from + (target - self.from) * (self.t as f32 / dur as f32);
                self.t += 1;
                return self.height;
            }
            self.height = target;
            self.from = target;
            self.idx += 1;
            self.t = 0;
        }
        if self.releasing {
            self.finished = true;
            return 0.0;
        }
        self.height
    }
}

#[derive(Default)]
struct Voice {
    rack: u64,
    kind: Kind,
    flags: u32,
    ports: [Port; MAX_PORTS],
    matrices: HashMap<i32, Vec<f32>>,
    /// Input channels (sampler: waveform channels; mixers: input bus width).
    in_ch: usize,
    /// Output channels (reverb / custom racks; others output in_ch).
    out_ch: usize,
    // Sampler.
    wtype: u32,
    rate: u32,
    config: u32,
    blocks: VecDeque<Block>,
    repeat: u32,
    blk_bytes: u64,
    blk_dec: u64,
    blk_out: u64,
    dec: Option<atrac9::Decoder>,
    dec_config: u32,
    dec_failed: bool,
    /// Decoded frames (interleaved, in_ch per frame) from `pcm_pos` on.
    pcm: Vec<f32>,
    pcm_pos: f64,
    ended: bool,
    pitch: f32,
    env: Envelope,
    /// VAG (ADPCM) predictor history.
    vag: [i32; 2],
    decoded_samples: u64,
    decoded_bytes: u64,
    user_data: u64,
    data: u64,
    // Mixers.
    /// Input buses (planar: bus, channel (MAX_CH per bus), sample).
    input: Vec<f32>,
    buses: usize,
    user_fx: [u64; 4],
    // Mastering.
    output_id: u32,
    fbw: f32,
    lfe: f32,
    limit: f32,
    // Reverb.
    reverb: Option<Reverb>,
    i3dl2: [f32; 4],
}

#[derive(Default)]
struct State {
    systems: HashMap<u64, System>,
    racks: HashMap<u64, Rack>,
    voices: HashMap<u64, Voice>,
    seen_params: HashSet<(u32, u16)>,
}

static NGS2: Mutex<Option<State>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut State) -> R) -> R {
    let mut g = NGS2.lock();
    f(g.get_or_insert_with(State::default))
}

/// Buffer sizes this implementation requests (its own state lives on the host;
/// the buffers back the handles and keep the title's memory accounting realistic).
const SYSTEM_BUFFER: u64 = 0x4000;
fn rack_buffer(max_voices: u32) -> u64 {
    0x4000 + max_voices as u64 * 0x100
}

unsafe fn rack_option_voices(option: *const u8) -> u32 {
    // SceNgs2RackOption: {size_t size; char name[16]; u32 flags, maxGrainSamples, maxVoices, ...}
    if option.is_null() { 1 } else { unsafe { *(option.add(32) as *const u32) }.max(1) }
}

/// Calls the title's buffer allocator: {allocHandler, freeHandler, userData}.
unsafe fn allocate(allocator: *const u64, size: u64) -> Result<BufferInfo, i32> {
    if allocator.is_null() {
        return Err(ERR_INVALID_OPTION);
    }
    let (alloc, free, user) = unsafe { (*allocator, *allocator.add(1), *allocator.add(2)) };
    // SceNgs2ContextBufferInfo: {hostBuffer, hostBufferSize, reserved[5], userData}
    let info = crate::mem::arena_alloc(64, 8) as *mut u64;
    unsafe {
        std::ptr::write_bytes(info, 0, 8);
        *info.add(1) = size;
        *info.add(7) = user;
        let r = crate::hle::call_guest(alloc, &[info as u64]) as i32;
        if r < 0 || *info == 0 {
            crate::error!("NGS2: title allocator failed ({r:#x}) for {size:#x} bytes");
            return Err(if r < 0 { r } else { ERR_INVALID_BUFFER });
        }
        Ok(BufferInfo { buffer: *info, size, user_data: user, free_handler: free })
    }
}

unsafe fn release(b: &BufferInfo) {
    if b.free_handler == 0 {
        return;
    }
    let info = crate::mem::arena_alloc(64, 8) as *mut u64;
    unsafe {
        std::ptr::write_bytes(info, 0, 8);
        *info = b.buffer;
        *info.add(1) = b.size;
        *info.add(7) = b.user_data;
        crate::hle::call_guest(b.free_handler, &[info as u64]);
    }
}

unsafe fn create_rack(system: u64, rack_id: u32, option: *const u8, buf: BufferInfo) -> u64 {
    let max_voices = unsafe { rack_option_voices(option) };
    let handle = buf.buffer;
    let kind = kind_of(rack_id);
    with(|s| {
        let voices: Vec<u64> = (0..max_voices).map(|i| handle + 0x100 + i as u64 * 0x10).collect();
        for &v in &voices {
            s.voices.insert(v, Voice { rack: handle, kind, pitch: 1.0, fbw: 1.0, lfe: 1.0, ..Default::default() });
        }
        s.racks.insert(handle, Rack { system, buf, voices });
    });
    crate::info!("NGS2 rack {rack_id:#x} on system {system:#x}: {max_voices} voices -> handle {handle:#x}");
    handle
}

/// A patch destination: a voice handle, or a rack handle meaning its voice 0
/// (the title patches its root submixer to the mastering rack's handle).
fn resolve(s: &State, h: u64) -> Option<u64> {
    if s.voices.contains_key(&h) {
        return Some(h);
    }
    s.racks.get(&h).and_then(|r| r.voices.first().copied())
}

fn f32_at(p: *const u8, off: usize) -> f32 {
    unsafe { std::ptr::read_unaligned(p.add(off) as *const f32) }
}
fn u32_at(p: *const u8, off: usize) -> u32 {
    unsafe { std::ptr::read_unaligned(p.add(off) as *const u32) }
}
fn u64_at(p: *const u8, off: usize) -> u64 {
    unsafe { std::ptr::read_unaligned(p.add(off) as *const u64) }
}

/// Resets a sampler voice's playback (new setup, kill).
fn reset_playback(v: &mut Voice) {
    v.blocks.clear();
    v.repeat = 0;
    v.blk_bytes = 0;
    v.blk_dec = 0;
    v.blk_out = 0;
    v.pcm.clear();
    v.pcm_pos = 0.0;
    v.ended = false;
    v.decoded_samples = 0;
    v.decoded_bytes = 0;
    v.vag = [0; 2];
    v.env.restart();
}

/// Applies one voice parameter chain ({u16 size; s16 next; u32 id} headers).
unsafe fn control(s: &mut State, vh: u64, mut p: *const u8) -> i32 {
    let mut n = 0;
    while !p.is_null() && n < 256 {
        n += 1;
        let (size, next, id) = (u32_at(p, 0) as u16, (u32_at(p, 0) >> 16) as i16, u32_at(p, 4));
        if s.seen_params.insert((id, size)) {
            let words: Vec<String> = (0..((size as usize).saturating_sub(8) / 4).min(12)).map(|i| format!("{:08x}", u32_at(p, 8 + i * 4))).collect();
            crate::info!("NGS2 voice param id {id:#x} size {size}: {}", words.join(" "));
        }
        let patch_dest = if id == PARAM_PATCH { resolve(s, u64_at(p, 16)) } else { None };
        let mut grow_bus: Option<(u64, usize)> = None;
        let Some(v) = s.voices.get_mut(&vh) else { return ERR_INVALID_HANDLE };
        match id {
            PARAM_EVENT => match u32_at(p, 8) {
                EVENT_PLAY => {
                    if v.flags & STATE_PLAYING == 0 {
                        v.ended = false;
                        v.env.restart();
                    }
                    v.flags = (v.flags | STATE_IN_USE | STATE_PLAYING) & !(STATE_STOPPED | STATE_PAUSED | STATE_EMPTY);
                }
                e @ (EVENT_STOP | EVENT_STOP_IMMEDIATELY | EVENT_KILL) => {
                    if e == EVENT_STOP && v.kind == Kind::Sampler && v.flags & STATE_PLAYING != 0 && v.env.release() {
                        // (Plays on through the release points.)
                    } else {
                        v.flags = (v.flags & !(STATE_PLAYING | STATE_PAUSED | STATE_IN_USE)) | STATE_STOPPED;
                        if v.kind == Kind::Sampler {
                            reset_playback(v);
                        }
                    }
                }
                EVENT_PAUSE => v.flags |= STATE_PAUSED,
                EVENT_RESUME => v.flags &= !STATE_PAUSED,
                e => crate::warn!("NGS2: unknown voice event {e}"),
            },
            PARAM_PATCH => {
                // {port, destInputId, destHandle}
                let port = u32_at(p, 8) as usize;
                let input = u32_at(p, 12).min(3);
                let raw = u64_at(p, 16);
                if port < MAX_PORTS {
                    v.ports[port].dest = if raw == 0 { 0 } else { patch_dest.unwrap_or(0) };
                    v.ports[port].input = input;
                    if raw != 0 && patch_dest.is_none() {
                        log_first!(8, "NGS2: patch to unknown handle {raw:#x}");
                    }
                    if input != 0 {
                        log_first!(8, "NGS2: patch to input {input} of {raw:#x}");
                    }
                    grow_bus = patch_dest.map(|h| (h, input as usize + 1));
                }
            }
            PARAM_PORT_VOLUME => {
                let port = u32_at(p, 8) as usize;
                if port < MAX_PORTS {
                    v.ports[port].volume = f32_at(p, 12);
                }
            }
            PARAM_PORT_MATRIX => {
                let port = u32_at(p, 8) as usize;
                if port < MAX_PORTS {
                    v.ports[port].matrix = u32_at(p, 12) as i32;
                }
            }
            PARAM_MATRIX_LEVELS => {
                // {matrixId, numLevels, aLevel*}
                let (mid, num, levels) = (u32_at(p, 8) as i32, u32_at(p, 12).min(64) as usize, u64_at(p, 16));
                if levels != 0 && crate::mem::readable(levels, num as u64 * 4) {
                    let l: Vec<f32> = (0..num).map(|i| f32_at(levels as *const u8, i * 4)).collect();
                    log_first!(12, "NGS2 matrix {mid} ({num} levels): {:?}", l.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>());
                    v.matrices.insert(mid, l);
                }
            }
            PARAM_PORT_DELAY => log_first!(1, "NGS2: port delays are not applied"),
            PARAM_CALLBACK => log_first!(4, "NGS2: voice callbacks are not called (handler {:#x})", u64_at(p, 8)),
            SAMPLER_SETUP if v.kind == Kind::Sampler => {
                // format {type, channels, sampleRate, configData, frameOffset, frameMargin}, flags
                v.wtype = u32_at(p, 8);
                v.in_ch = (u32_at(p, 12) as usize).clamp(1, MAX_CH);
                v.rate = u32_at(p, 16);
                v.config = u32_at(p, 20);
                reset_playback(v);
                v.flags = (v.flags | STATE_IN_USE) & !STATE_EMPTY;
                if v.wtype == WAVE_ATRAC9 && (v.dec.is_none() || v.dec_config != v.config) {
                    v.dec = None;
                    v.dec_failed = false;
                    match atrac9::Decoder::new(v.config.to_be_bytes()) {
                        Ok(d) => {
                            let i = d.info;
                            log_first!(8, "NGS2 ATRAC9 decoder: config {:#010x}: {} ch, {} Hz, superframe {} bytes = {} x {} samples", v.config, i.channels, i.sampling_rate, i.superframe_size, i.frames_in_superframe, i.frame_samples);
                            v.dec = Some(d);
                            v.dec_config = v.config;
                        }
                        Err(e) => {
                            crate::warn!("NGS2: ATRAC9 config {:#010x} rejected ({e}): the voice plays silence", v.config);
                            v.dec_failed = true;
                        }
                    }
                } else if !matches!(v.wtype, WAVE_ATRAC9 | WAVE_VAG | WAVE_PCM_I8 | WAVE_PCM_U8 | WAVE_PCM_I16LE | WAVE_PCM_F32LE) {
                    log_first!(4, "NGS2: waveform type {:#x} not decoded (plays silence)", v.wtype);
                }
            }
            SAMPLER_ADD_BLOCKS if v.kind == Kind::Sampler => {
                // {data*, flags, numBlocks, aBlock*} with 32-byte blocks
                // {offset, size, repeats, skip, samples, -, userData}
                let data = u64_at(p, 8);
                let count = u32_at(p, 20).min(64) as u64;
                let blocks = u64_at(p, 24);
                v.data = data;
                if blocks != 0 && crate::mem::readable(blocks, count * 32) {
                    for i in 0..count as usize {
                        let b = (blocks as *const u8).wrapping_add(i * 32);
                        let blk = Block { base: data, offset: u32_at(b, 0), size: u32_at(b, 4), repeats: u32_at(b, 8), skip: u32_at(b, 12), samples: u32_at(b, 16), user_data: u64_at(b, 24) };
                        log_first!(16, "NGS2 block: type {:#x} {} ch, flags {:#x}: {:?}", v.wtype, v.in_ch, u32_at(p, 16), blk);
                        v.blocks.push_back(blk);
                    }
                    v.ended = false;
                } else if blocks != 0 {
                    log_first!(4, "NGS2: waveform blocks at {blocks:#x} are not readable");
                }
            }
            SAMPLER_REPLACE_ADDRESS if v.kind == Kind::Sampler => {
                let (from, to) = (u64_at(p, 8), u64_at(p, 16));
                for b in v.blocks.iter_mut().filter(|b| b.base == from) {
                    b.base = to;
                }
                if v.data == from {
                    v.data = to;
                }
            }
            SAMPLER_FRAME_OFFSET if v.kind == Kind::Sampler => log_first!(2, "NGS2: frame offsets are not applied ({})", u32_at(p, 8)),
            SAMPLER_EXIT_LOOP if v.kind == Kind::Sampler => {
                for b in &mut v.blocks {
                    b.repeats = 0;
                }
                v.repeat = 0;
            }
            SAMPLER_PITCH if v.kind == Kind::Sampler => v.pitch = f32_at(p, 8),
            SAMPLER_ENVELOPE if v.kind == Kind::Sampler => {
                // {numForwardPoints, numReleasePoints, aPoint*} with points {curve, duration, height}
                let (fwd, rel, pts) = (u32_at(p, 8), u32_at(p, 12), u64_at(p, 16));
                let n = (fwd + rel).min(16) as u64;
                if pts != 0 && crate::mem::readable(pts, n * 12) {
                    let l: Vec<(u32, u32, f32)> = (0..n as usize).map(|i| { let q = (pts as *const u8).wrapping_add(i * 12); (u32_at(q, 0), u32_at(q, 4), f32_at(q, 8)) }).collect();
                    log_first!(6, "NGS2 envelope: {fwd} forward + {rel} release points {l:?}");
                    v.env = Envelope { points: l, fwd: fwd.min(16) as usize, ..Default::default() };
                    v.env.restart();
                } else {
                    v.env = Envelope::default();
                }
            }
            SUBMIXER_SETUP if v.kind == Kind::Submixer => {
                v.in_ch = (u32_at(p, 8) as usize).clamp(1, MAX_CH);
                v.out_ch = v.in_ch;
                v.flags |= STATE_IN_USE;
            }
            SUBMIXER_USER_FX if v.kind == Kind::Submixer => {
                v.user_fx = [u64_at(p, 8), u64_at(p, 16), u64_at(p, 24), u64_at(p, 32)];
                log_first!(8, "NGS2 submixer user FX: handler {:#x} data {:#x}", v.user_fx[0], v.user_fx[1]);
            }
            REVERB_SETUP if v.kind == Kind::Reverb => {
                v.in_ch = (u32_at(p, 8) as usize).clamp(1, MAX_CH);
                v.out_ch = (u32_at(p, 12) as usize).clamp(1, MAX_CH);
                v.flags |= STATE_IN_USE;
            }
            REVERB_I3DL2 if v.kind == Kind::Reverb => {
                // {wet, dry, room, roomHF, reflectionPattern, decayTime, decayHFRatio,
                //  reflections, reflectionsDelay, reverb, reverbDelay, ...}
                let mb = |off: usize| 10f32.powf(u32_at(p, off) as i32 as f32 / 2000.0);
                v.i3dl2 = [f32_at(p, 8), f32_at(p, 12), mb(16) * mb(44), f32_at(p, 28)];
                v.reverb = None;
                log_first!(1, "NGS2: the reverb rack is a stand-in (comb/allpass reverb from the I3DL2 decay time and levels)");
            }
            CUSTOM_SUBMIXER_SETUP if v.kind == Kind::Custom => {
                v.in_ch = (u32_at(p, 8) as usize).clamp(1, MAX_CH);
                v.out_ch = (u32_at(p, 12) as usize).clamp(1, MAX_CH);
                v.flags |= STATE_IN_USE;
                log_first!(1, "NGS2: custom racks pass their input through (their modules are not applied)");
            }
            MASTERING_SETUP if v.kind == Kind::Mastering => {
                v.in_ch = (u32_at(p, 8) as usize).clamp(1, MAX_CH);
                v.out_ch = v.in_ch;
                v.flags |= STATE_IN_USE;
            }
            MASTERING_LIMITER if v.kind == Kind::Mastering => v.limit = if u32_at(p, 8) != 0 { f32_at(p, 12) } else { 0.0 },
            MASTERING_GAINS if v.kind == Kind::Mastering => {
                v.fbw = f32_at(p, 8);
                v.lfe = f32_at(p, 12);
            }
            MASTERING_OUTPUT if v.kind == Kind::Mastering => v.output_id = u32_at(p, 8),
            _ => {}
        }
        if let Some((h, n)) = grow_bus {
            if let Some(d) = s.voices.get_mut(&h) {
                d.buses = d.buses.max(n);
            }
        }
        if next == 0 {
            break;
        }
        p = unsafe { p.offset(next as isize) };
    }
    0
}

// ---------------------------------------------------------------------------
// Sampler decoding

/// Appends decoded frames of the current block, honouring its skip and sample
/// counts.
fn push_frames(v: &mut Voice, frames: &[f32]) {
    let ch = v.in_ch.max(1);
    let Some(b) = v.blocks.front().copied() else { return };
    let mut f = frames;
    let n = (f.len() / ch) as u64;
    if v.blk_dec < b.skip as u64 {
        let k = (b.skip as u64 - v.blk_dec).min(n);
        f = &f[k as usize * ch..];
    }
    v.blk_dec += n;
    let mut take = (f.len() / ch) as u64;
    if b.samples != 0 {
        take = take.min((b.samples as u64).saturating_sub(v.blk_out));
    }
    v.blk_out += take;
    v.decoded_samples += take;
    v.pcm.extend_from_slice(&f[..take as usize * ch]);
}

/// Moves to the next pass of the current block, or the next block.
fn next_block(v: &mut Voice) {
    let repeats = v.blocks.front().map(|b| b.repeats).unwrap_or(0);
    if v.repeat < repeats {
        v.repeat += 1;
    } else {
        v.blocks.pop_front();
        v.repeat = 0;
    }
    v.blk_bytes = 0;
    v.blk_dec = 0;
    v.blk_out = 0;
    v.vag = [0; 2];
}

/// Decodes the next piece of waveform data into `pcm` (or ends the voice).
fn decode_more(v: &mut Voice) {
    let ch = v.in_ch.max(1);
    for _ in 0..64 {
        let Some(b) = v.blocks.front().copied() else {
            v.ended = true;
            return;
        };
        let done_samples = b.samples != 0 && v.blk_out >= b.samples as u64;
        if done_samples || v.blk_bytes >= b.size as u64 {
            if !done_samples && b.samples != 0 && v.blk_out < b.samples as u64 && v.blk_bytes > 0 {
                // Data ran out before the sample count: pad with silence.
                let missing = (b.samples as u64 - v.blk_out).min(4096) as usize;
                let z = vec![0f32; missing * ch];
                push_frames(v, &z);
                return;
            }
            next_block(v);
            continue;
        }
        let src = b.base + b.offset as u64 + v.blk_bytes;
        let remaining = b.size as u64 - v.blk_bytes;
        match v.wtype {
            WAVE_ATRAC9 if v.dec.is_some() => {
                let info = v.dec.as_ref().unwrap().info;
                let sf = (info.superframe_size.max(1)) as u64;
                let n = sf.min(remaining);
                if !crate::mem::readable(src, n) {
                    log_first!(4, "NGS2: ATRAC9 data at {src:#x} not readable");
                    v.blk_bytes = b.size as u64;
                    continue;
                }
                let mut buf = vec![0u8; sf as usize + 64];
                unsafe { std::ptr::copy_nonoverlapping(src as *const u8, buf.as_mut_ptr(), n as usize) };
                let dch = info.channels.max(1) as usize;
                let fs = info.frame_samples.max(1) as usize;
                let mut pcm16 = vec![0i16; fs * dch];
                let mut out = Vec::with_capacity(fs * info.frames_in_superframe.max(1) as usize * ch);
                let mut off = 0usize;
                for _ in 0..info.frames_in_superframe.max(1) {
                    match v.dec.as_mut().unwrap().decode_frame(&buf[off..], &mut pcm16) {
                        Ok(used) => {
                            off += used;
                            for fr in pcm16.chunks_exact(dch) {
                                for c in 0..ch {
                                    out.push(fr.get(c).copied().unwrap_or(0) as f32 / 32768.0);
                                }
                            }
                        }
                        Err(e) => {
                            log_first!(8, "NGS2: ATRAC9 frame decode failed ({e}) at {src:#x}+{off:#x}");
                            out.resize(out.len() + fs * ch, 0.0);
                        }
                    }
                    if off >= buf.len() {
                        break;
                    }
                }
                v.blk_bytes += sf;
                v.decoded_bytes += n;
                push_frames(v, &out);
                return;
            }
            WAVE_VAG => {
                // Sony ADPCM: 16-byte frames {shift | filter << 4, flags,
                // 14 bytes of 4-bit samples (low nibble first)} = 28 samples.
                const POS: [i32; 5] = [0, 60, 115, 98, 122];
                const NEG: [i32; 5] = [0, 0, -52, -55, -60];
                let frames = (remaining / 16).min(64);
                if frames == 0 {
                    v.blk_bytes = b.size as u64;
                    continue;
                }
                if !crate::mem::readable(src, frames * 16) {
                    log_first!(4, "NGS2: VAG data at {src:#x} not readable");
                    v.blk_bytes = b.size as u64;
                    continue;
                }
                let d = unsafe { std::slice::from_raw_parts(src as *const u8, frames as usize * 16) };
                let mut out = Vec::with_capacity(frames as usize * 28 * ch);
                for f in d.chunks_exact(16) {
                    let shift = match f[0] & 0xF { s if s > 12 => 9, s => s as i32 };
                    let filter = ((f[0] >> 4) as usize).min(4);
                    for i in 0..28 {
                        let byte = f[2 + i / 2];
                        let nib = if i & 1 == 0 { byte & 0xF } else { byte >> 4 };
                        let x = (((nib as i16) << 12) >> shift) as i32;
                        let y = (x + ((v.vag[0] * POS[filter] + v.vag[1] * NEG[filter] + 32) >> 6)).clamp(-32768, 32767);
                        v.vag[1] = v.vag[0];
                        v.vag[0] = y;
                        let sample = y as f32 / 32768.0;
                        for _ in 0..ch {
                            out.push(sample);
                        }
                    }
                }
                v.blk_bytes += frames * 16;
                v.decoded_bytes += frames * 16;
                push_frames(v, &out);
                return;
            }
            WAVE_PCM_I8 | WAVE_PCM_U8 | WAVE_PCM_I16LE | WAVE_PCM_F32LE => {
                let bps = match v.wtype { WAVE_PCM_I16LE => 2, WAVE_PCM_F32LE => 4, _ => 1 } as u64;
                let frame = bps * ch as u64;
                let frames = (remaining / frame).min(1024);
                if frames == 0 {
                    v.blk_bytes = b.size as u64;
                    continue;
                }
                let bytes = frames * frame;
                if !crate::mem::readable(src, bytes) {
                    log_first!(4, "NGS2: PCM data at {src:#x} not readable");
                    v.blk_bytes = b.size as u64;
                    continue;
                }
                let p = src as *const u8;
                let out: Vec<f32> = (0..(frames as usize * ch))
                    .map(|i| unsafe {
                        match v.wtype {
                            WAVE_PCM_I16LE => std::ptr::read_unaligned((p as *const i16).add(i)) as f32 / 32768.0,
                            WAVE_PCM_F32LE => std::ptr::read_unaligned((p as *const f32).add(i)),
                            WAVE_PCM_U8 => (*p.add(i) as f32 - 128.0) / 128.0,
                            _ => *p.add(i) as i8 as f32 / 128.0,
                        }
                    })
                    .collect();
                v.blk_bytes += bytes;
                v.decoded_bytes += bytes;
                push_frames(v, &out);
                return;
            }
            _ => {
                // Undecodable (type, failed decoder): silence that lasts the block.
                let left = if b.samples != 0 { (b.samples as u64).saturating_sub(v.blk_out) } else { 0 };
                if left == 0 {
                    v.blk_bytes = b.size as u64;
                    continue;
                }
                let k = left.min(1024) as usize;
                let z = vec![0f32; k * ch];
                v.blk_bytes = v.blk_bytes.max(1);
                push_frames(v, &z);
                return;
            }
        }
    }
}

/// Renders one grain of a playing sampler voice into `out` (planar, in_ch x
/// grain). Returns false when it produced nothing.
fn sampler_grain(v: &mut Voice, grain: usize, sys_rate: u32, out: &mut Vec<f32>) -> bool {
    if v.flags & STATE_PLAYING == 0 || v.flags & STATE_PAUSED != 0 {
        return false;
    }
    let ch = v.in_ch.max(1);
    out.clear();
    out.resize(ch * grain, 0.0);
    let step = v.pitch.max(0.0) as f64 * v.rate.max(1) as f64 / sys_rate.max(1) as f64;
    let mut produced = false;
    let mut calls = 0;
    for i in 0..grain {
        let i0 = v.pcm_pos.floor() as usize;
        while v.pcm.len() / ch < i0 + 2 && !v.ended {
            decode_more(v);
            calls += 1;
            if calls > 256 {
                // (Blocks that decode to nothing, e.g. empty and looping.)
                log_first!(4, "NGS2: a voice's blocks produce no samples: ending it ({:?})", v.blocks.front());
                v.ended = true;
            }
        }
        let avail = v.pcm.len() / ch;
        if i0 >= avail {
            break;
        }
        let frac = (v.pcm_pos - i0 as f64) as f32;
        let h = v.env.step();
        for c in 0..ch {
            let a = v.pcm[i0 * ch + c];
            let b = if i0 + 1 < avail { v.pcm[(i0 + 1) * ch + c] } else { a };
            out[c * grain + i] = (a + (b - a) * frac) * h;
        }
        produced = true;
        v.pcm_pos += step;
        if v.env.done() {
            v.ended = true;
            v.pcm.clear();
            v.pcm_pos = 0.0;
            break;
        }
    }
    let consumed = (v.pcm_pos.floor() as usize).min(v.pcm.len() / ch);
    if consumed > 0 {
        v.pcm.drain(..consumed * ch);
        v.pcm_pos -= consumed as f64;
    }
    if v.ended && v.pcm.len() / ch <= v.pcm_pos as usize + 1 {
        v.flags = (v.flags & !(STATE_PLAYING | STATE_IN_USE)) | STATE_STOPPED | STATE_EMPTY;
        v.pcm.clear();
        v.pcm_pos = 0.0;
    }
    if let Some(b) = v.blocks.front() {
        v.user_data = b.user_data;
    }
    produced
}

// ---------------------------------------------------------------------------
// Reverb stand-in

struct Comb {
    buf: Vec<f32>,
    pos: usize,
    fb: f32,
    lp: f32,
}

struct Allpass {
    buf: Vec<f32>,
    pos: usize,
}

struct Reverb {
    combs: Vec<Comb>,
    ap: [Vec<Allpass>; 2],
}

impl Reverb {
    fn new(decay: f32, rate: u32) -> Reverb {
        let scale = rate as f32 / 48000.0;
        let combs = [1557, 1617, 1491, 1422, 1277, 1356]
            .iter()
            .map(|&d| {
                let len = ((d as f32 * scale) as usize).max(1);
                let t = len as f32 / rate as f32;
                Comb { buf: vec![0.0; len], pos: 0, fb: 10f32.powf(-3.0 * t / decay.max(0.1)), lp: 0.0 }
            })
            .collect();
        let ap = |ds: &[usize]| ds.iter().map(|&d| Allpass { buf: vec![0.0; ((d as f32 * scale) as usize).max(1)], pos: 0 }).collect::<Vec<_>>();
        Reverb { combs, ap: [ap(&[556, 441]), ap(&[579, 464])] }
    }

    /// Mono in, decorrelated stereo out.
    fn process(&mut self, x: f32) -> [f32; 2] {
        let mut sum = 0.0;
        for c in &mut self.combs {
            let y = c.buf[c.pos];
            c.lp = y * 0.6 + c.lp * 0.4;
            c.buf[c.pos] = x + c.lp * c.fb;
            c.pos = (c.pos + 1) % c.buf.len();
            sum += y;
        }
        let mut out = [0.0; 2];
        for (k, aps) in self.ap.iter_mut().enumerate() {
            let mut s = sum * 0.25;
            for a in aps.iter_mut() {
                let b = a.buf[a.pos];
                a.buf[a.pos] = s + b * 0.5;
                a.pos = (a.pos + 1) % a.buf.len();
                s = b - s * 0.5;
            }
            out[k] = s;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Graph rendering

/// Processing order of a system's voices: samplers, then the others with
/// every voice after the voices patched into it.
fn order(s: &State, voices: &[u64]) -> Vec<u64> {
    let mut out: Vec<u64> = voices.iter().copied().filter(|v| s.voices[v].kind == Kind::Sampler && s.voices[v].flags & STATE_PLAYING != 0).collect();
    let mixers: Vec<u64> = voices.iter().copied().filter(|v| s.voices[v].kind != Kind::Sampler && s.voices[v].in_ch > 0).collect();
    let set: HashSet<u64> = mixers.iter().copied().collect();
    let mut indeg: HashMap<u64, usize> = mixers.iter().map(|&v| (v, 0)).collect();
    let mut edges: HashMap<u64, Vec<u64>> = HashMap::new();
    for &m in &mixers {
        for p in &s.voices[&m].ports {
            if p.dest != 0 && p.dest != m && set.contains(&p.dest) {
                edges.entry(m).or_default().push(p.dest);
                *indeg.get_mut(&p.dest).unwrap() += 1;
            }
        }
    }
    let mut ready: VecDeque<u64> = mixers.iter().copied().filter(|v| indeg[v] == 0).collect();
    let mut done = HashSet::new();
    while let Some(v) = ready.pop_front() {
        out.push(v);
        done.insert(v);
        for d in edges.get(&v).into_iter().flatten() {
            let e = indeg.get_mut(d).unwrap();
            *e -= 1;
            if *e == 0 {
                ready.push_back(*d);
            }
        }
    }
    // (Cycles: whatever is left, in creation order.)
    out.extend(mixers.into_iter().filter(|v| !done.contains(v)));
    out
}

/// Sends `out` (planar, ch x grain) through voice `vh`'s ports.
fn route(s: &mut State, vh: u64, out: &[f32], ch: usize, grain: usize) {
    let Some(v) = s.voices.get(&vh) else { return };
    let ports = v.ports;
    let mats: Vec<Option<Vec<f32>>> = ports.iter().map(|p| if p.matrix >= 0 { v.matrices.get(&p.matrix).cloned() } else { None }).collect();
    for (k, p) in ports.iter().enumerate() {
        if p.dest == 0 || p.volume == 0.0 {
            continue;
        }
        let Some(d) = s.voices.get_mut(&p.dest) else { continue };
        let dch = d.in_ch;
        let bus = if d.kind == Kind::Submixer { (p.input as usize).min(bus_count(d) - 1) } else { 0 };
        let base = bus * MAX_CH * grain;
        if dch == 0 || d.input.len() < base + dch * grain {
            continue;
        }
        for sc in 0..ch {
            for dc in 0..dch {
                // (Levels are destination-major: level[dst * srcChannels + src].)
                let g = match &mats[k] {
                    Some(l) => l.get(dc * ch + sc).copied().unwrap_or(0.0),
                    None if ch == 1 => if dc < 2 { 1.0 } else { 0.0 },
                    None => if sc == dc { 1.0 } else { 0.0 },
                } * p.volume;
                if g == 0.0 {
                    continue;
                }
                let src = &out[sc * grain..(sc + 1) * grain];
                let dst = &mut d.input[base + dc * grain..base + (dc + 1) * grain];
                for (o, i) in dst.iter_mut().zip(src) {
                    *o += g * i;
                }
            }
        }
    }
}

struct Output {
    buf: *mut u8,
    size: usize,
    wtype: u32,
    ch: usize,
}

/// Writes a mastering voice's planar output into render buffer `o` (adding).
fn write_output(o: &Output, x: &[f32], ch: usize, grain: usize) -> f32 {
    let oc = o.ch.max(1);
    let float = match o.wtype {
        WAVE_PCM_F32LE => true,
        WAVE_PCM_I16LE => false,
        _ => o.size >= grain * oc * 4,
    };
    let bytes = if float { 4 } else { 2 };
    let frames = grain.min(o.size / (oc * bytes));
    let mut peak = 0f32;
    for i in 0..frames {
        let s = |c: usize| if c < ch { x[c * grain + i] } else { 0.0 };
        for c in 0..oc {
            let v = if oc == ch || oc > 2 {
                s(c)
            } else if oc == 2 {
                const K: f32 = 0.7071;
                if c == 0 { s(0) + K * s(2) + K * s(4) + K * s(6) } else { s(1) + K * s(2) + K * s(5) + K * s(7) }
            } else {
                (0..ch).filter(|&c| c != 3).map(s).sum::<f32>() / (ch.max(1) as f32).sqrt()
            };
            peak = peak.max(v.abs());
            unsafe {
                if float {
                    let p = (o.buf as *mut f32).add(i * oc + c);
                    *p += v;
                } else {
                    let p = (o.buf as *mut i16).add(i * oc + c);
                    *p = (*p as f32 + v * 32767.0).clamp(-32768.0, 32767.0) as i16;
                }
            }
        }
    }
    peak
}

/// A submixer's user FX call, made without the state lock.
struct FxCall {
    handler: u64,
    data: [u64; 3],
    buf: Vec<f32>,
    ch: usize,
}

/// Processes voice `vh` for this grain: renders it and routes its output, or
/// returns its pending user FX call (finished by `finish_fx`).
fn process(s: &mut State, vh: u64, grain: usize, rate: u32, outputs: &[Output], peaks: &mut [f32; 4]) -> Option<FxCall> {
    let v = s.voices.get_mut(&vh)?;
    match v.kind {
        Kind::Sampler => {
            let mut out = Vec::new();
            if sampler_grain(v, grain, rate, &mut out) {
                let ch = v.in_ch.max(1);
                route(s, vh, &out, ch, grain);
            }
            None
        }
        Kind::Submixer => {
            if v.flags & STATE_PAUSED != 0 {
                return None;
            }
            if v.user_fx[0] != 0 {
                let buf = std::mem::take(&mut v.input);
                return Some(FxCall { handler: v.user_fx[0], data: [v.user_fx[1], v.user_fx[2], v.user_fx[3]], buf, ch: v.in_ch });
            }
            // (Bus 0 is the output; other buses only feed user FX.)
            let out = std::mem::take(&mut v.input);
            let ch = v.in_ch;
            route(s, vh, &out, ch, grain);
            if let Some(v) = s.voices.get_mut(&vh) {
                v.input = out;
            }
            None
        }
        Kind::Reverb => {
            let (ich, och) = (v.in_ch, v.out_ch.max(1));
            let [wet, dry, level, decay] = v.i3dl2;
            let r = v.reverb.get_or_insert_with(|| Reverb::new(if decay > 0.0 { decay } else { 1.5 }, rate));
            let mut out = vec![0f32; och * grain];
            for i in 0..grain {
                let mono = (0..ich).map(|c| v.input[c * grain + i]).sum::<f32>() / ich.max(1) as f32;
                let [l, rr] = r.process(mono);
                for c in 0..och {
                    let w = if c % 2 == 0 { l } else { rr };
                    let d = if c < ich { v.input[c * grain + i] } else { 0.0 };
                    out[c * grain + i] = w * wet * level + d * dry;
                }
            }
            route(s, vh, &out, och, grain);
            None
        }
        Kind::Custom | Kind::Other => {
            let (ich, och) = (v.in_ch, v.out_ch.max(1));
            let mut out = vec![0f32; och * grain];
            for c in 0..och.min(ich) {
                out[c * grain..(c + 1) * grain].copy_from_slice(&v.input[c * grain..(c + 1) * grain]);
            }
            route(s, vh, &out, och, grain);
            None
        }
        Kind::Mastering => {
            if v.flags & STATE_PLAYING == 0 {
                return None;
            }
            let ch = v.in_ch;
            let mut x = std::mem::take(&mut v.input);
            for c in 0..ch {
                let g = if c == 3 { v.lfe } else { v.fbw };
                for s in &mut x[c * grain..(c + 1) * grain] {
                    *s *= g;
                    if v.limit > 0.0 {
                        *s = s.clamp(-v.limit, v.limit);
                    }
                }
            }
            let id = v.output_id as usize;
            if let Some(o) = outputs.get(id) {
                let pk = write_output(o, &x, ch, grain);
                if id < 4 {
                    peaks[id] = peaks[id].max(pk);
                }
            }
            v.input = x;
            None
        }
    }
}

/// Finishes a submixer after its user FX: routes the processed input.
fn finish_fx(s: &mut State, vh: u64, call: FxCall, grain: usize) {
    route(s, vh, &call.buf, call.ch, grain);
    if let Some(v) = s.voices.get_mut(&vh) {
        v.input = call.buf;
    }
}

/// Renders one grain of `system` into the title's render buffers.
fn render(system: u64, outputs: &[Output]) -> i32 {
    let mut peaks = [0f32; 4];
    let Some((grain, rate, seq)) = with(|s| {
        let sys = s.systems.get_mut(&system)?;
        sys.renders += 1;
        let (grain, rate) = (sys.grain as usize, sys.sample_rate);
        let voices: Vec<u64> = s.racks.values().filter(|r| r.system == system).flat_map(|r| r.voices.iter().copied()).collect();
        for vh in &voices {
            let v = s.voices.get_mut(vh).unwrap();
            if v.kind != Kind::Sampler && v.in_ch > 0 {
                let n = bus_count(v) * MAX_CH * grain;
                v.input.clear();
                v.input.resize(n, 0.0);
            }
        }
        let o = order(s, &voices);
        Some((grain, rate, o))
    }) else {
        return ERR_INVALID_HANDLE;
    };
    for vh in seq {
        let call = with(|s| process(s, vh, grain, rate, outputs, &mut peaks));
        if let Some(mut c) = call {
            // The title's DSP: {aChannelData, userData0..2, flags, numChannels,
            // numGrainSamples, sampleRate}, called without the lock (it may
            // call back into Ngs2).
            // (MAX_CH channel pointers per input bus: the title's sidechain
            // compressor reads bus 1 at aChannelData[8..16].)
            let ptrs: Vec<u64> = (0..c.buf.len() / grain).map(|k| c.buf[k * grain..].as_mut_ptr() as u64).collect();
            let ctx: [u64; 6] = [ptrs.as_ptr() as u64, c.data[0], c.data[1], c.data[2], (c.ch as u64) << 32, grain as u64 | (rate as u64) << 32];
            unsafe { crate::hle::call_guest(c.handler, &[ctx.as_ptr() as u64]) };
            with(|s| finish_fx(s, vh, c, grain));
        }
    }
    with(|s| {
        let Some(sys) = s.systems.get_mut(&system) else { return };
        for (k, p) in peaks.iter().enumerate() {
            sys.peak[k] = sys.peak[k].max(*p);
        }
        let active = s.voices.values().filter(|v| v.kind == Kind::Sampler && v.flags & STATE_PLAYING != 0).count();
        let sys = s.systems.get_mut(&system).unwrap();
        sys.active_peak = sys.active_peak.max(active);
        // Every ~10 s of audio: what was audible.
        if sys.renders % (10 * sys.sample_rate as u64 / sys.grain.max(1) as u64) == 0 {
            crate::info!(
                "NGS2 render: {} grains, up to {} playing sampler voices, output peaks {:?}",
                sys.renders,
                sys.active_peak,
                sys.peak.iter().map(|p| (p * 1000.0).round() / 1000.0).collect::<Vec<_>>()
            );
            sys.peak = [0.0; 4];
            sys.active_peak = 0;
        }
    });
    0
}

sysv! {
    fn sceNgs2SystemQueryBufferSize(option: *const u8, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        *out.add(1) = SYSTEM_BUFFER;
        0
    }
    /// SceNgs2SystemOption: {size_t size; char name[16]; u32 flags, maxGrainSamples, numGrainSamples, sampleRate}
    fn sceNgs2SystemCreateWithAllocator(option: *const u8, allocator: *const u64, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        let (grain, rate) = if option.is_null() { (256, 48000) } else { (*(option.add(32) as *const u32), *(option.add(36) as *const u32)) };
        let buf = match allocate(allocator, SYSTEM_BUFFER) { Ok(b) => b, Err(e) => return e };
        with(|s| s.systems.insert(buf.buffer, System { buf, sample_rate: if rate == 0 { 48000 } else { rate }, grain: if grain == 0 { 256 } else { grain }, renders: 0, peak: [0.0; 4], active_peak: 0 }));
        *out = buf.buffer;
        crate::info!("NGS2 system: grain {grain} rate {rate} -> handle {:#x}", buf.buffer);
        0
    }
    fn sceNgs2SystemCreate(option: *const u8, info: *const u64, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if info.is_null() || *info == 0 { return ERR_INVALID_BUFFER; }
        let (grain, rate) = if option.is_null() { (256, 48000) } else { (*(option.add(32) as *const u32), *(option.add(36) as *const u32)) };
        let buf = BufferInfo { buffer: *info, size: *info.add(1), user_data: *info.add(7), free_handler: 0 };
        with(|s| s.systems.insert(buf.buffer, System { buf, sample_rate: if rate == 0 { 48000 } else { rate }, grain: if grain == 0 { 256 } else { grain }, renders: 0, peak: [0.0; 4], active_peak: 0 }));
        *out = buf.buffer;
        0
    }
    fn sceNgs2SystemDestroy(h: u64, out: *mut u64) -> i32 {
        let Some(sys) = with(|s| s.systems.remove(&h)) else { return ERR_INVALID_HANDLE };
        if !out.is_null() { *out = sys.buf.buffer; *out.add(1) = sys.buf.size; *out.add(7) = sys.buf.user_data; }
        release(&sys.buf);
        0
    }
    fn sceNgs2RackQueryBufferSize(rack_id: u32, option: *const u8, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        *out.add(1) = rack_buffer(rack_option_voices(option));
        0
    }
    fn sceNgs2RackCreateWithAllocator(system: u64, rack_id: u32, option: *const u8, allocator: *const u64, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !with(|s| s.systems.contains_key(&system)) { return ERR_INVALID_HANDLE; }
        let buf = match allocate(allocator, rack_buffer(rack_option_voices(option))) { Ok(b) => b, Err(e) => return e };
        *out = create_rack(system, rack_id, option, buf);
        0
    }
    fn sceNgs2RackCreate(system: u64, rack_id: u32, option: *const u8, info: *const u64, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !with(|s| s.systems.contains_key(&system)) { return ERR_INVALID_HANDLE; }
        if info.is_null() || *info == 0 || *info.add(1) < rack_buffer(rack_option_voices(option)) { return ERR_INVALID_BUFFER; }
        let buf = BufferInfo { buffer: *info, size: *info.add(1), user_data: *info.add(7), free_handler: 0 };
        *out = create_rack(system, rack_id, option, buf);
        0
    }
    fn sceNgs2RackDestroy(h: u64, out: *mut u64) -> i32 {
        let Some(rack) = with(|s| {
            let r = s.racks.remove(&h)?;
            for v in &r.voices { s.voices.remove(v); }
            Some(r)
        }) else { return ERR_INVALID_HANDLE };
        if !out.is_null() { *out = rack.buf.buffer; *out.add(1) = rack.buf.size; *out.add(7) = rack.buf.user_data; }
        release(&rack.buf);
        0
    }
    fn sceNgs2RackGetVoiceHandle(rack: u64, index: u32, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        match with(|s| s.racks.get(&rack).map(|r| r.voices.get(index as usize).copied())) {
            None => ERR_INVALID_HANDLE,
            Some(None) => ERR_INVALID_VOICE_INDEX,
            Some(Some(v)) => { *out = v; 0 }
        }
    }
    fn sceNgs2VoiceControl(voice: u64, params: *const u8) -> i32 {
        let mut g = NGS2.lock();
        let s = g.get_or_insert_with(State::default);
        if !s.voices.contains_key(&voice) { return ERR_INVALID_HANDLE; }
        control(s, voice, params)
    }
    fn sceNgs2VoiceGetStateFlags(voice: u64, out: *mut u32) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        match with(|s| s.voices.get(&voice).map(|v| v.flags)) { Some(f) => { *out = f; 0 } None => ERR_INVALID_HANDLE }
    }
    /// SceNgs2VoiceState {u32 stateFlags; ...}; sampler voices: {flags, envelopeHeight,
    /// peakHeight, -, numDecodedSamples, decodedDataSize, userData, waveformData*}.
    fn sceNgs2VoiceGetState(voice: u64, out: *mut u8, size: u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        let Some((flags, kind, samples, bytes, user, data)) = with(|s| s.voices.get(&voice).map(|v| (v.flags, v.kind, v.decoded_samples, v.decoded_bytes, v.user_data, v.data))) else { return ERR_INVALID_HANDLE };
        std::ptr::write_bytes(out, 0, size as usize);
        if size >= 4 { *(out as *mut u32) = flags; }
        if kind == Kind::Sampler {
            if size >= 8 { *(out.add(4) as *mut f32) = 1.0; }
            if size >= 24 { *(out.add(16) as *mut u64) = samples; }
            if size >= 32 { *(out.add(24) as *mut u64) = bytes; }
            if size >= 40 { *(out.add(32) as *mut u64) = user; }
            if size >= 48 { *(out.add(40) as *mut u64) = data; }
        }
        0
    }
    /// Renders one grain into each buffer ({buffer*, size, waveformType, numChannels}).
    fn sceNgs2SystemRender(system: u64, infos: *const u8, count: u32) -> i32 {
        let mut outputs = Vec::new();
        for i in 0..count as usize {
            let e = infos.add(i * 24);
            let buf = *(e as *const u64) as *mut u8;
            let size = *(e.add(8) as *const u64) as usize;
            if !buf.is_null() { std::ptr::write_bytes(buf, 0, size); }
            outputs.push(Output { buf, size, wtype: *(e.add(16) as *const u32), ch: *(e.add(20) as *const u32) as usize });
        }
        log_first!(1, "NGS2 render buffers: {:?}", outputs.iter().map(|o| (o.size, o.wtype, o.ch)).collect::<Vec<_>>());
        render(system, &outputs)
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceNgs2", [
        sceNgs2SystemQueryBufferSize, sceNgs2SystemCreateWithAllocator, sceNgs2SystemCreate, sceNgs2SystemDestroy,
        sceNgs2RackQueryBufferSize, sceNgs2RackCreateWithAllocator, sceNgs2RackCreate, sceNgs2RackDestroy,
        sceNgs2RackGetVoiceHandle, sceNgs2VoiceControl, sceNgs2VoiceGetStateFlags, sceNgs2VoiceGetState,
        sceNgs2SystemRender,
    ]);
}
