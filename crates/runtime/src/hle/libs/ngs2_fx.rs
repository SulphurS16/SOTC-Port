//! NGS2 voice processing beyond mixing: sampler envelopes, the I3DL2 reverb
//! rack, the multi-tap delay module of custom racks and the submixers'
//! equalizer bands (`Biquad`).
//!
//! The envelope's forward points
//! ramp linearly to their heights over their durations (in samples), the
//! last height holds until STOP, then the release points run and the voice
//! ends. The reverb and the delay are written here for the parameters another port
//! sends (docs/LOG.md: Audio):
//! - Reverb racks (0x2001) are effect returns: I3DL2 wet 1.0, dry 0.0, so
//!   they output the reverberation only. A Schroeder/Moorer network (six
//!   or eight damped combs, two allpasses per side) whose tail always begins
//!   equally loud (`TAIL`), its decay from DecayTime, high-frequency damping from
//!   DecayHFRatio and RoomHF, pre-delay from ReverbDelay, scaled by Room x
//!   Reverb (millibels) and wet; early reflections as one tap at
//!   ReflectionsDelay scaled by Room x Reflections.
//! - Custom racks (0x4002) whose module 0x1d is set are a multi-tap delay
//!   (early reflections, echoes): how much of the input itself comes out, how
//!   much of the echoes, what goes in, what comes back, a low-pass, and up to
//!   eight (level, milliseconds) taps.

/// How far a point's curve has come (0 to 1) at `t` (0 to 1) of its time. The game's sound engine fades by the same kinds itself, out of tables (0x95bb00, 257 values each from 0x12b6b80 on), and these are what the
/// tables hold: 0 straight, 1 slow first ((10^t - 1) / 9), 2 quick first (log10(1 + 9 t)), 3 slow at both ends (half a cosine), 4 its reverse, 5 a quarter of a sine, the other way round when it falls.
fn shape(kind: u32, t: f32, falls: bool) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    match kind {
        1 => (10f32.powf(t) - 1.0) / 9.0,
        2 => (1.0 + 9.0 * t).log10(),
        3 => (1.0 - (PI * t).cos()) / 2.0,
        4 => (1.0 - 2.0 * t).clamp(-1.0, 1.0).acos() / PI,
        5 if falls => 1.0 - (FRAC_PI_2 * t).cos(),
        5 => (FRAC_PI_2 * t).sin(),
        _ => t,
    }
}

/// `shape` out of tables: an envelope asks for every sample.
fn curve(kind: u32, t: f32, falls: bool) -> f32 {
    const N: usize = 512;
    static TABLES: std::sync::OnceLock<Vec<[f32; N + 2]>> = std::sync::OnceLock::new();
    let i = match kind {
        1..=4 => kind as usize - 1,
        5 => 4 + falls as usize,
        _ => return t,
    };
    let all = TABLES.get_or_init(|| (0..6).map(|i| std::array::from_fn(|k| shape((i as u32 + 1).min(5), (k as f32 / N as f32).min(1.0), i == 5))).collect());
    let x = t.clamp(0.0, 1.0) * N as f32;
    let k = x as usize;
    let (a, b) = (all[i][k], all[i][k + 1]);
    a + (b - a) * (x - k as f32)
}

/// Samples a release takes at least.
const SHORTEST_RELEASE: u32 = 64;

/// A voice envelope: forward points, then release points
/// from STOP on.
#[derive(Default, Clone, Debug)]
pub struct Envelope {
    pub points: Vec<(u32, u32, f32)>,
    pub fwd: usize,
    idx: usize,
    t: u32,
    from: f32,
    pub height: f32,
    releasing: bool,
    finished: bool,
}

impl Envelope {
    pub fn new(points: Vec<(u32, u32, f32)>, fwd: usize) -> Envelope {
        let mut e = Envelope { points, fwd, ..Default::default() };
        e.restart();
        e
    }

    /// Other points: from their start, or, for a voice that plays (`playing`), from where it is.
    pub fn set(&mut self, points: Vec<(u32, u32, f32)>, fwd: usize, playing: bool) {
        if playing && !self.points.is_empty() && self.points.len() == points.len() && self.fwd == fwd {
            self.points = points;
            return;
        }
        let (at, had) = (self.height, !self.points.is_empty());
        *self = Envelope::new(points, fwd);
        if playing {
            // (No envelope so far: at full height. It goes on from there.)
            self.from = if had { at } else { 1.0 };
            self.height = self.from;
        }
    }

    pub fn releasing(&self) -> bool {
        self.releasing
    }

    pub fn restart(&mut self) {
        self.idx = 0;
        self.t = 0;
        self.from = 0.0;
        self.height = if self.points.is_empty() { 1.0 } else { 0.0 };
        self.releasing = false;
        self.finished = false;
    }

    /// Enters the release points; false when there are none.
    pub fn release(&mut self) -> bool {
        if self.points.len() <= self.fwd || self.releasing {
            return false;
        }
        // (Many sounds have a release of no length. They end over a millisecond, for a wave cut in the middle clicks.)
        if self.points[self.fwd..].iter().map(|p| p.1 as u64).sum::<u64>() < SHORTEST_RELEASE as u64 {
            self.points.truncate(self.fwd);
            self.points.push((0, SHORTEST_RELEASE, 0.0));
        }
        self.releasing = true;
        self.idx = self.fwd;
        self.t = 0;
        self.from = self.height;
        true
    }

    pub fn done(&self) -> bool {
        self.finished
    }

    /// The height for the next output sample.
    pub fn step(&mut self) -> f32 {
        if self.points.is_empty() {
            return 1.0;
        }
        let end = if self.releasing { self.points.len() } else { self.fwd.min(self.points.len()) };
        while self.idx < end {
            let (kind, dur, target) = self.points[self.idx];
            if self.t < dur {
                // (Most points only hold what is there.)
                if target != self.from {
                    self.height = self.from + (target - self.from) * curve(kind, self.t as f32 / dur as f32, target < self.from);
                }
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
            self.height = 0.0;
            return 0.0;
        }
        self.height
    }
}

/// SceNgs2ReverbI3DL2Param as another port fills it: {wet, dry, room (mB), roomHF
/// (mB), reflectionPattern, decayTime (s), decayHFRatio, reflections (mB),
/// reflectionsDelay (s), reverb (mB), reverbDelay (s), diffusion (%),
/// density (%), hfReference (Hz)}.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct I3dl2 {
    pub wet: f32,
    pub dry: f32,
    pub room: i32,
    pub room_hf: i32,
    pub decay: f32,
    pub decay_hf: f32,
    pub reflections: i32,
    pub reflections_delay: f32,
    pub reverb: i32,
    pub reverb_delay: f32,
    /// The pitch `room_hf` and `decay_hf` are meant at (Hz).
    pub hf_reference: f32,
}

impl Default for I3dl2 {
    fn default() -> Self {
        // (Until the title sets it: wet only, a medium room.)
        I3dl2 { wet: 1.0, dry: 0.0, room: -1000, room_hf: -100, decay: 1.5, decay_hf: 0.8, reflections: -2600, reflections_delay: 0.007, reverb: 200, reverb_delay: 0.011, hf_reference: 5000.0 }
    }
}

/// The feedback of a one-pole low-pass (1 at the bottom) that lets `gain` (an amplitude) through at `hz`.
fn one_pole_at(gain: f32, hz: f32, rate: u32) -> f32 {
    let g = (gain as f64 * gain as f64).clamp(1e-6, 1.0);
    if g > 0.9999 {
        return 0.0;
    }
    let c = (std::f64::consts::TAU * hz.clamp(20.0, rate as f32 * 0.45) as f64 / rate as f64).cos();
    let (h, r) = (1.0 - g * c, 1.0 - g);
    (((h - (h * h - r * r).max(0.0).sqrt()) / r).clamp(0.0, 0.995)) as f32
}

/// Millibels to an amplitude factor.
pub fn mb(v: i32) -> f32 {
    10f32.powf(v.clamp(-10000, 2000) as f32 / 2000.0)
}

struct Comb {
    buf: Vec<f32>,
    pos: usize,
    /// What comes back of the low tones (through the low-pass in its loop, `damp`, whose state is `lp`) and of everything: high tones die away faster with the first alone, slower with the second and less than nothing of the first.
    fb: f32,
    all: f32,
    damp: f32,
    lp: f32,
}

struct Allpass {
    buf: Vec<f32>,
    pos: usize,
}

impl Allpass {
    /// `process` frame by frame over a block no longer than the delay, in
    /// place: every value read was written before the block, so the ring's
    /// contiguous runs go in vector form (the same results).
    fn process_block(&mut self, x: &mut [f32]) {
        let n = self.buf.len();
        debug_assert!(x.len() <= n);
        let mut i = 0;
        while i < x.len() {
            let run = (n - self.pos).min(x.len() - i);
            for (b, v) in self.buf[self.pos..self.pos + run].iter_mut().zip(&mut x[i..i + run]) {
                let old = *b;
                *b = *v + old * 0.5;
                *v = old - *b * 0.5;
            }
            self.pos += run;
            if self.pos == n {
                self.pos = 0;
            }
            i += run;
        }
    }
}

/// The Walsh-Hadamard transform of eight values: h[k] = sum over j of
/// (-1)^popcount(k & j) x[j] (Sylvester's rows; row 0 the plain sum).
fn fwht8(mut h: [f32; 8]) -> [f32; 8] {
    for len in [1, 2, 4] {
        for i in (0..8).step_by(2 * len) {
            for j in i..i + len {
                let (a, b) = (h[j], h[j + len]);
                h[j] = a + b;
                h[j + len] = a - b;
            }
        }
    }
    h
}

/// `(i + 1) % n` without a division (`i < n`).
fn wrap_inc(i: usize, n: usize) -> usize {
    if i + 1 == n { 0 } else { i + 1 }
}

/// The largest |x| of `v` (NaNs passed over), eight lanes at a time.
fn max_abs(v: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let chunks = v.chunks_exact(8);
    let rest = chunks.remainder();
    for c in chunks {
        for k in 0..8 {
            let a = c[k].abs();
            if a > lanes[k] {
                lanes[k] = a;
            }
        }
    }
    let mut m = 0f32;
    for &x in rest.iter().chain(&lanes) {
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// `max_abs` over frames of eight channels.
fn max_abs_frames(v: &[[f32; 8]]) -> f32 {
    let mut lanes = [0f32; 8];
    for f in v {
        for k in 0..8 {
            let a = f[k].abs();
            if a > lanes[k] {
                lanes[k] = a;
            }
        }
    }
    max_abs(&lanes)
}

/// The reverb of one reverb rack voice.
pub struct Reverb {
    p: I3dl2,
    rate: u32,
    /// Output channels with their own late reverb (`multi`): every channel
    /// but the LFE, each a different sign mix of the combs (Sylvester-Hadamard
    /// rows 1-7: mutually uncorrelated, each at the plain sum's energy) through
    /// its own allpass pair. Otherwise FL and FR only, both the plain sum.
    multi: bool,
    combs: Vec<Comb>,
    /// Allpass pairs per output slot: FL, FR (then C, SL, SR, BL, BR).
    ap: Vec<[Allpass; 2]>,
    /// Pre-delay line (mono) and its read offsets for the reflections tap and
    /// the late reverb.
    pre: Vec<f32>,
    pre_pos: usize,
    refl_delay: usize,
    late_delay: usize,
    /// Where they were at the last block: a new delay is faded over to within one.
    was_refl: usize,
    was_late: usize,
    /// The input's RoomHF low-pass.
    in_coef: f32,
    in_lp: f32,
    /// The input's DC-blocking high-pass (`REVERB_HP_HZ`): previous input
    /// and output, pole.
    hp_x: f32,
    hp_y: f32,
    hp_r: f32,
    /// Output scale: `TAIL` x Room x Reverb x wet.
    late_gain: f32,
    refl_gain: f32,
    /// The same at the last block's end.
    was_late_gain: f32,
    was_refl_gain: f32,
    /// Scratch of `process_block`: per frame the combs' mix (the plain sum,
    /// or the Hadamard rows) and the reflections; one slot's samples.
    mix: Vec<[f32; 8]>,
    refl: Vec<f32>,
    slot: Vec<f32>,
}

/// The output channels of a multichannel reverb's slots (the LFE, channel 3,
/// has none).
const REVERB_SLOTS: [usize; 7] = [0, 1, 2, 4, 5, 6, 7];

impl Reverb {
    pub fn new(p: I3dl2, rate: u32, multi: bool) -> Reverb {
        let rate = rate.max(8000);
        let scale = rate as f32 / 48000.0;
        // (Freeverb's comb lengths; the two-channel form keeps its six.)
        let lens: &[usize] = if multi { &[1557, 1617, 1491, 1422, 1277, 1356, 1188, 1116] } else { &[1557, 1617, 1491, 1422, 1277, 1356] };
        let combs: Vec<Comb> = lens
            .iter()
            .map(|&d| {
                Comb { buf: vec![0.0; ((d as f32 * scale) as usize).max(1)], pos: 0, fb: 0.0, all: 0.0, damp: 0.0, lp: 0.0 }
            })
            .collect();
        let ap = |d: usize| Allpass { buf: vec![0.0; ((d as f32 * scale) as usize).max(1)], pos: 0 };
        let slots = if multi { REVERB_SLOTS.len() } else { 2 };
        let aps = (0..slots).map(|k| [ap(556 + 23 * k), ap(441 + 23 * k)]).collect();
        let mut r = Reverb {
            p,
            rate,
            multi,
            combs,
            ap: aps,
            pre: vec![0.0; (LONGEST_PRE_DELAY * rate as f32) as usize + 2],
            pre_pos: 0,
            refl_delay: 0,
            late_delay: 0,
            was_refl: 0,
            was_late: 0,
            in_coef: 0.0,
            in_lp: 0.0,
            hp_x: 0.0,
            hp_y: 0.0,
            hp_r: one_pole_r(REVERB_HP_HZ, rate),
            late_gain: 0.0,
            refl_gain: 0.0,
            was_late_gain: 0.0,
            was_refl_gain: 0.0,
            mix: Vec::new(),
            refl: Vec::new(),
            slot: Vec::new(),
        };
        r.set(p);
        (r.was_refl, r.was_late, r.was_late_gain, r.was_refl_gain) = (r.refl_delay, r.late_delay, r.late_gain, r.refl_gain);
        r
    }

    /// Other parameters, with all that rings in it kept: the game lets them glide from one place's to the next's, a step every few milliseconds. (Until 2026-12-31 each step made a new one, and the tail was cut off.)
    pub fn set(&mut self, p: I3dl2) {
        self.p = p;
        let decay = p.decay.clamp(0.1, 20.0);
        // High tones last DecayHFRatio times as long as the low ones: at HFReference a loop loses what makes its decay that much shorter, or keeps what makes it longer (the Shrine: 1.45).
        let (ratio, mut passes) = (p.decay_hf.clamp(0.1, 2.0), 0.0);
        for c in &mut self.combs {
            let t = c.buf.len() as f32 / self.rate as f32;
            passes += 1.0 / t;
            let (low, high) = (10f32.powf(-3.0 * t / decay), 10f32.powf(-3.0 * t / (decay * ratio)));
            (c.all, c.fb, c.damp) = if ratio <= 1.0 { (0.0, low, one_pole_at(high / low, p.hf_reference, self.rate)) } else { (high, low - high, one_pole_r(p.hf_reference * 0.5, self.rate)) };
        }
        // How loud the tail begins: always the same, so a longer one holds more in all (`TAIL`). A sound that goes round all combs gives each of them as much as it is, as often as their lengths say; their outputs are uncorrelated.
        let norm = (TAIL * 3.0 * std::f32::consts::LN_10 * 2.0 / passes).sqrt();
        // RoomHF: what goes in, so much weaker at HFReference.
        self.in_coef = one_pole_at(mb(p.room_hf.min(0)), p.hf_reference, self.rate);
        self.refl_delay = ((p.reflections_delay.clamp(0.0, 0.3)) * self.rate as f32) as usize;
        self.late_delay = (((p.reflections_delay + p.reverb_delay).clamp(0.0, LONGEST_PRE_DELAY)) * self.rate as f32) as usize;
        let room = mb(p.room.min(0));
        self.late_gain = norm * room * mb(p.reverb) * p.wet;
        self.refl_gain = room * mb(p.reflections) * p.wet;
    }

    /// Whether it is one for this rate and form; other parameters come by `set`.
    pub fn fits(&self, rate: u32, multi: bool) -> bool {
        self.rate == rate.max(8000) && self.multi == multi
    }
    pub fn parameters(&self) -> &I3dl2 {
        &self.p
    }

    /// Whether the reverb has died away: every value of its state under
    /// `eps`. The state is then cleared, so that silence in gives silence
    /// out bit for bit (the mixer skips it while its input stays silent).
    pub fn settle(&mut self, eps: f32) -> bool {
        let mut m = max_abs(&[self.in_lp, self.hp_x, self.hp_y]).max(max_abs(&self.pre));
        for c in &self.combs {
            m = m.max(c.lp.abs()).max(max_abs(&c.buf));
        }
        for a in self.ap.iter().flatten() {
            m = m.max(max_abs(&a.buf));
        }
        if !(m < eps) {
            return false;
        }
        (self.in_lp, self.hp_x, self.hp_y) = (0.0, 0.0, 0.0);
        self.pre.fill(0.0);
        for c in &mut self.combs {
            c.lp = 0.0;
            c.buf.fill(0.0);
        }
        for a in self.ap.iter_mut().flatten() {
            a.buf.fill(0.0);
        }
        true
    }

    /// One frame, for the tests: mono input, the output channels out (multichannel: all but
    /// the LFE; otherwise FL and FR).
    #[cfg(test)]
    pub fn process(&mut self, x: f32) -> [f32; 8] {
        let mut out = Vec::with_capacity(1);
        self.process_block(&[x], &mut out);
        out[0]
    }

    /// `process` over a block of frames (into `out`, cleared first): the
    /// input stage and the combs frame by frame (the combs' damping
    /// recursions interleaved), then each output slot's mix and allpasses in
    /// runs no longer than the shortest allpass, in vector form.
    pub fn process_block(&mut self, x: &[f32], out: &mut Vec<[f32; 8]>) {
        out.clear();
        let run = self.ap.iter().flatten().map(|a| a.buf.len()).min().unwrap_or(1).max(1);
        for xs in x.chunks(run) {
            self.run(xs, out);
            (self.was_refl, self.was_late, self.was_late_gain, self.was_refl_gain) = (self.refl_delay, self.late_delay, self.late_gain, self.refl_gain);
        }
    }

    fn run(&mut self, xs: &[f32], out: &mut Vec<[f32; 8]>) {
        let (mut mix, mut refl, mut slot) = (std::mem::take(&mut self.mix), std::mem::take(&mut self.refl), std::mem::take(&mut self.slot));
        mix.clear();
        refl.clear();
        let step = 1.0 / xs.len().max(1) as f32;
        let glides = self.was_refl != self.refl_delay || self.was_late != self.late_delay;
        for (i, &x) in xs.iter().enumerate() {
            let along = (i + 1) as f32 * step;
            // (DC and the lowest rumble kept out: at DC every comb's gain is
            // 1 / (1 - fb), ~13 times the reverb's broadband level for a 3 s
            // decay, so a low thump came back as a DC swell of the decay's
            // length.)
            let hp = x - self.hp_x + self.hp_r * self.hp_y;
            self.hp_x = x;
            self.hp_y = if hp.abs() < 1e-20 { 0.0 } else { hp };
            self.in_lp = hp * (1.0 - self.in_coef) + self.in_lp * self.in_coef;
            let n = self.pre.len();
            self.pre[self.pre_pos] = self.in_lp;
            let at = |d: usize| {
                let d = d.min(n - 1);
                if self.pre_pos >= d { self.pre_pos - d } else { self.pre_pos + n - d }
            };
            let (mut late_in, mut early) = (self.pre[at(self.late_delay)], self.pre[at(self.refl_delay)]);
            if glides {
                late_in = late_in * along + self.pre[at(self.was_late)] * (1.0 - along);
                early = early * along + self.pre[at(self.was_refl)] * (1.0 - along);
            }
            refl.push(early * (self.was_refl_gain + (self.refl_gain - self.was_refl_gain) * along));
            self.pre_pos = wrap_inc(self.pre_pos, n);
            let mut y = [0f32; 8];
            for (c, yo) in self.combs.iter_mut().zip(y.iter_mut()) {
                let v = c.buf[c.pos];
                c.lp = v * (1.0 - c.damp) + c.lp * c.damp;
                c.buf[c.pos] = late_in + v * c.all + c.lp * c.fb;
                c.pos = wrap_inc(c.pos, c.buf.len());
                *yo = v;
            }
            // Multichannel: the Hadamard rows (slot k takes row k + 1);
            // otherwise the plain sum (both slots).
            mix.push(if self.multi {
                fwht8(y)
            } else {
                let mut m = [0f32; 8];
                m[0] = y.iter().sum();
                m
            });
        }
        let base = out.len();
        out.resize(base + xs.len(), [0.0; 8]);
        slot.resize(xs.len(), 0.0);
        for (k, aps) in self.ap.iter_mut().enumerate() {
            let (row, ch) = if self.multi { (k + 1, REVERB_SLOTS[k]) } else { (0, k) };
            for (s, m) in slot.iter_mut().zip(&mix) {
                *s = m[row];
            }
            for a in aps.iter_mut() {
                a.process_block(&mut slot);
            }
            let (g0, g1) = (self.was_late_gain, (self.late_gain - self.was_late_gain) * step);
            for (i, ((o, &s), &r)) in out[base..].iter_mut().zip(&slot).zip(&refl).enumerate() {
                o[ch] = s * (g0 + g1 * (i + 1) as f32) + if ch < 2 { r } else { 0.0 };
            }
        }
        (self.mix, self.refl, self.slot) = (mix, refl, slot);
    }
}

/// How much energy a reverb's tail holds for every second it lasts, in each channel that comes out, against the sound that goes in (the mean of the reverb's channels). So every tail begins equally loud, and a short one is heard less. By the PS4
/// (2027-01-01, `docs/native/ENGINE.md`, "The reverb"): Wander's voice in quiet places of two recordings against the same voice here. Until then a tail held the same however short it was, and that was a guess: on the grassland a call rang on 10 to 12 dB
/// too loud, as in a cave (issues 10 and 13), in the Shrine 7.
const TAIL: f32 = 0.83;
/// The longest way before a reverb's tail begins (s).
const LONGEST_PRE_DELAY: f32 = 0.4;
/// Corner of the reverb input's DC-blocking high-pass (Hz).
const REVERB_HP_HZ: f32 = 40.0;
/// Corner of the mastering output's DC blocker (Hz): below hearing.
const MASTER_DC_HZ: f32 = 10.0;
/// Decay time constant of the mastering limiter's peak envelope (s).
const LIMITER_RELEASE_S: f32 = 0.1;

/// Pole of a one-pole filter with corner `hz` at `rate`.
fn one_pole_r(hz: f32, rate: u32) -> f32 {
    (-std::f32::consts::TAU * hz / rate.max(8000) as f32).exp()
}

/// The mastering voice's output stage: a DC blocker per channel, then the
/// limiter (parameter {enable, threshold}) as gain reduction - a peak
/// envelope that jumps to each new peak of the frame's loudest channel and
/// decays with `LIMITER_RELEASE_S`, the gain threshold / envelope above the
/// threshold - instead of clipping each sample at the threshold (which
/// distorted every loud sound). No sample leaves above the threshold, and
/// only the peaks themselves reach it.
#[derive(Clone, Debug)]
pub struct Limiter {
    env: f32,
    rel: f32,
    dc_r: f32,
    dc_x: [f32; 8],
    dc_y: [f32; 8],
    rate: u32,
}

impl Limiter {
    pub fn new(rate: u32) -> Limiter {
        let fs = rate.max(8000) as f32;
        Limiter { env: 0.0, rel: (-1.0 / (LIMITER_RELEASE_S * fs)).exp(), dc_r: one_pole_r(MASTER_DC_HZ, rate), dc_x: [0.0; 8], dc_y: [0.0; 8], rate }
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// The gain applied at this threshold now.
    pub fn gain(&self, threshold: f32) -> f32 {
        if threshold > 0.0 && self.env > threshold { threshold / self.env } else { 1.0 }
    }

    /// One frame of 8 channels in place; `threshold` 0 = no limiting.
    pub fn process(&mut self, fr: &mut [f32; 8], threshold: f32) {
        let mut peak = 0f32;
        for c in 0..8 {
            let y = fr[c] - self.dc_x[c] + self.dc_r * self.dc_y[c];
            self.dc_x[c] = fr[c];
            self.dc_y[c] = if y.abs() < 1e-20 { 0.0 } else { y };
            fr[c] = y;
            peak = peak.max(y.abs());
        }
        self.env = peak.max(self.env * self.rel);
        if self.env < 1e-20 {
            self.env = 0.0;
        }
        let g = self.gain(threshold);
        if g < 1.0 {
            for x in fr.iter_mut() {
                *x *= g;
            }
        }
    }
}

/// The multi-tap delay of a custom rack (module 0x1d): per channel, the input itself times `dry`, and the taps' sum of the delayed input, low-passed at `cutoff`, times `wet`; into the line goes the input times
/// `input` and that sum times `feedback`. (Until 2026-12-31 the first two words were taken for unknown and only the taps came out. This game chains such racks and puts one before each reverb, most of
/// them all dry with nothing in their taps: whatever went through one was gone, and with it every reverb and the far part of every sound.)
pub struct Taps {
    pub dry: f32,
    pub wet: f32,
    pub input: f32,
    pub feedback: f32,
    pub cutoff: f32,
    /// (gain, delay in samples).
    pub taps: Vec<(f32, usize)>,
    buf: Vec<[f32; 8]>,
    /// The delay line's length these taps need.
    need: usize,
    pos: usize,
    lp: [f32; 8],
    coef: f32,
    /// The feedback applied (`loop_feedback`).
    fb: f32,
}

/// The longest tap delay kept (1.5 s).
const MAX_DELAY_S: f32 = 1.5;

impl Taps {
    /// From module 0x1d's words after the header, as the game's own table of a delay's settings names them (0x2dcf350, sent by 0x951df0): dry, wet, input level, feedback, low-pass (Hz), number of taps, then
    /// eight pairs of level and milliseconds.
    pub fn from_words(w: &[u32], rate: u32) -> Option<Taps> {
        let mut t = Taps::params_from_words(w, rate)?;
        t.buf = vec![[0.0; 8]; t.need];
        Some(t)
    }

    /// The parameters of `from_words` without the delay line (empty), for
    /// `update`: the title sets them often, and a new line was up to half
    /// a megabyte allocated and zeroed each time.
    pub fn params_from_words(w: &[u32], rate: u32) -> Option<Taps> {
        let f = |i: usize| w.get(i).map(|&x| f32::from_bits(x)).unwrap_or(0.0);
        let n = (*w.get(5)? as usize).min(8);
        let rate = rate.max(8000) as f32;
        let mut taps = Vec::new();
        for k in 0..n {
            let (g, ms) = (f(6 + 2 * k), f(7 + 2 * k));
            if g != 0.0 && g.is_finite() && ms.is_finite() && ms >= 0.0 {
                taps.push((g.clamp(-2.0, 2.0), ((ms / 1000.0).min(MAX_DELAY_S) * rate) as usize));
            }
        }
        let level = |i: usize| if f(i).is_finite() { f(i).clamp(0.0, 4.0) } else { 0.0 };
        let feedback = if f(3).is_finite() { f(3).clamp(0.0, 0.9) } else { 0.0 };
        let cutoff = if f(4).is_finite() && f(4) > 0.0 { f(4) } else { rate / 2.0 };
        let len = taps.iter().map(|t| t.1).max().unwrap_or(0) + 2;
        let coef = if cutoff >= rate / 2.0 { 0.0 } else { (-2.0 * std::f32::consts::PI * cutoff / rate).exp() };
        let fb = loop_feedback(&taps, feedback);
        Some(Taps { dry: level(0), wet: level(1), input: level(2), feedback, cutoff, taps, buf: Vec::new(), need: len, pos: 0, lp: [0.0; 8], coef, fb })
    }

    /// New parameters (`params_from_words`), keeping the delay line (the
    /// title glides between environments by small steps); a longer line
    /// keeps the delayed samples in order.
    pub fn update(&mut self, new: Taps) {
        if new.need > self.buf.len() {
            let mut b = vec![[0.0; 8]; new.need];
            let n = self.buf.len();
            for i in 0..n {
                b[i] = self.buf[(self.pos + i) % n];
            }
            self.buf = b;
            self.pos = n % self.buf.len();
        }
        (self.dry, self.wet, self.input) = (new.dry, new.wet, new.input);
        self.feedback = new.feedback;
        self.cutoff = new.cutoff;
        self.taps = new.taps;
        self.coef = new.coef;
        self.fb = new.fb;
    }

    /// Whether the delay has died away (every value of its line and filter
    /// under `eps`; then cleared, as `Reverb::settle`).
    pub fn settle(&mut self, eps: f32) -> bool {
        if !(max_abs(&self.lp).max(max_abs_frames(&self.buf)) < eps) {
            return false;
        }
        self.lp = [0.0; 8];
        self.buf.fill([0.0; 8]);
        true
    }

    /// One frame of `ch` channels.
    pub fn process(&mut self, x: &[f32; 8], ch: usize) -> [f32; 8] {
        let n = self.buf.len();
        let mut out = [0f32; 8];
        for &(g, d) in &self.taps {
            // ((pos + n - d) mod n without a division: pos < n, d < n.)
            let i = self.pos + n - d.min(n - 1);
            let fr = &self.buf[if i >= n { i - n } else { i }];
            for c in 0..ch {
                out[c] += g * fr[c];
            }
        }
        let fb = self.fb;
        let mut w = [0f32; 8];
        for c in 0..ch {
            self.lp[c] = out[c] * (1.0 - self.coef) + self.lp[c] * self.coef;
            out[c] = x[c] * self.dry + self.lp[c] * self.wet;
            w[c] = x[c] * self.input + self.lp[c] * fb;
        }
        self.buf[self.pos] = w;
        self.pos = wrap_inc(self.pos, n);
        out
    }
}

/// The feedback of a multi-tap delay: the loop's gain (the taps' sum times the feedback) kept below 0.95, so that nothing can grow.
fn loop_feedback(taps: &[(f32, usize)], feedback: f32) -> f32 {
    let sum: f32 = taps.iter().map(|t| t.0.abs()).sum();
    if sum > 0.0 { feedback.min(0.95 / sum) } else { 0.0 }
}

/// Filter shapes of the sampler and submixer filter parameters (their type
/// word), as another port's settings read: every submixer carries a four-band
/// equalizer (band 0 type 6 at 80-150 Hz, bands 1-2 type 8 at 280-2000 Hz
/// with gains 0.72-1.19, band 3 type 7 at 1-24 kHz or type 1 at 4.5-7 kHz;
/// gains mostly 1); samplers also use type 2 at 50-100 Hz (gain 1: a rumble
/// high-pass).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FilterKind {
    LowPass,
    HighPass,
    LowShelf,
    HighShelf,
    Peaking,
}

impl FilterKind {
    pub fn from_type(t: u32) -> Option<FilterKind> {
        match t {
            1 => Some(FilterKind::LowPass),
            2 => Some(FilterKind::HighPass),
            6 => Some(FilterKind::LowShelf),
            7 => Some(FilterKind::HighShelf),
            8 => Some(FilterKind::Peaking),
            _ => None,
        }
    }
}

/// The lowest corner a filter goes down to, in parts of the rate: 48 Hz. The game asks for a high-pass at 1 Hz on the bus nearly everything goes through and for one at 0 on most of its sounds, and on a PS4 both cut at 48 Hz:
/// two recordings of the opening, by two people, lie 3 dB under the sounds as they are in the files at 44 Hz, 8 at 29 and 13 at 21, which is that high-pass with that Q at 48 Hz to 0.3 dB; another game recorded the same way has
/// its full bass down to 12 Hz, so it isn't the console's output; and a colossus's steps lack twice as much (2026-12-31).
const LOWEST_FC: f32 = 0.001;

/// One equalizer band: a biquad (RBJ cookbook) with its state per channel.
/// `level` is a linear gain (the shelf's or peak's gain, the pass-band gain
/// of the low- and high-pass).
#[derive(Clone, Debug)]
pub struct Biquad {
    pub kind: FilterKind,
    pub fc: f32,
    pub q: f32,
    pub level: f32,
    b: [f32; 3],
    a: [f32; 2],
    z: [[f32; 2]; 8],
}

impl Biquad {
    pub fn new(kind: FilterKind, fc: f32, q: f32, level: f32, rate: u32) -> Biquad {
        let mut f = Biquad { kind, fc, q, level, b: [1.0, 0.0, 0.0], a: [0.0, 0.0], z: [[0.0; 2]; 8] };
        f.design(rate);
        f
    }

    /// New parameters, keeping the state (no click when they glide).
    pub fn set(&mut self, kind: FilterKind, fc: f32, q: f32, level: f32, rate: u32) {
        (self.kind, self.fc, self.q, self.level) = (kind, fc, q, level);
        self.design(rate);
    }

    /// No effect at these parameters (a shelf or peak at unity gain).
    pub fn is_flat(&self) -> bool {
        !matches!(self.kind, FilterKind::LowPass | FilterKind::HighPass) && (self.level - 1.0).abs() < 1e-3
    }

    /// No state left: silence in gives silence out.
    pub fn at_rest(&self) -> bool {
        self.z.iter().all(|z| z[0] == 0.0 && z[1] == 0.0)
    }

    fn design(&mut self, rate: u32) {
        let fs = rate.max(1) as f32;
        let fc = self.fc.clamp(fs * LOWEST_FC, fs * 0.49);
        let q = self.q.clamp(0.1, 20.0);
        let w0 = std::f32::consts::TAU * fc / fs;
        let (sn, cs) = w0.sin_cos();
        let alpha = sn / (2.0 * q);
        let lvl = self.level.clamp(1e-4, 100.0);
        let a = lvl.sqrt(); // RBJ A = 10^(dB/40)
        let (b, aa) = match self.kind {
            FilterKind::LowPass => {
                let k = (1.0 - cs) / 2.0 * lvl;
                ([k, 2.0 * k, k], [1.0 + alpha, -2.0 * cs, 1.0 - alpha])
            }
            FilterKind::HighPass => {
                let k = (1.0 + cs) / 2.0 * lvl;
                ([k, -2.0 * k, k], [1.0 + alpha, -2.0 * cs, 1.0 - alpha])
            }
            FilterKind::Peaking => ([1.0 + alpha * a, -2.0 * cs, 1.0 - alpha * a], [1.0 + alpha / a, -2.0 * cs, 1.0 - alpha / a]),
            FilterKind::LowShelf => {
                let r = 2.0 * a.sqrt() * alpha;
                (
                    [a * ((a + 1.0) - (a - 1.0) * cs + r), 2.0 * a * ((a - 1.0) - (a + 1.0) * cs), a * ((a + 1.0) - (a - 1.0) * cs - r)],
                    [(a + 1.0) + (a - 1.0) * cs + r, -2.0 * ((a - 1.0) + (a + 1.0) * cs), (a + 1.0) + (a - 1.0) * cs - r],
                )
            }
            FilterKind::HighShelf => {
                let r = 2.0 * a.sqrt() * alpha;
                (
                    [a * ((a + 1.0) + (a - 1.0) * cs + r), -2.0 * a * ((a - 1.0) + (a + 1.0) * cs), a * ((a + 1.0) + (a - 1.0) * cs - r)],
                    [(a + 1.0) - (a - 1.0) * cs + r, 2.0 * ((a - 1.0) - (a + 1.0) * cs), (a + 1.0) - (a - 1.0) * cs - r],
                )
            }
        };
        let a0 = aa[0];
        self.b = [b[0] / a0, b[1] / a0, b[2] / a0];
        self.a = [aa[1] / a0, aa[2] / a0];
    }

    /// Filters channels 0..ch of every frame in place (transposed direct
    /// form II). All eight lanes run together (vector operations: one
    /// recurrence chain per frame instead of one per channel); lanes from
    /// `ch` on keep their samples and their state. (The mixer runs a
    /// voice's bands together: `process_bands`.)
    #[cfg(test)]
    pub fn process(&mut self, frames: &mut [[f32; 8]], ch: usize) {
        Biquad::process_bands(&mut [self], frames, ch);
    }

    /// `process` as before `process_bands` (`tune ngs2_vec` 0): the first
    /// `ch` lanes copied in and out of each frame, one band per pass.
    pub fn process_one(&mut self, frames: &mut [[f32; 8]], ch: usize) {
        let ch = ch.min(8);
        if ch == 0 {
            return;
        }
        let [b0, b1, b2] = self.b;
        let [a1, a2] = self.a;
        let (mut z1, mut z2) = ([0f32; 8], [0f32; 8]);
        for c in 0..ch {
            (z1[c], z2[c]) = (self.z[c][0], self.z[c][1]);
        }
        for fr in frames.iter_mut() {
            let mut x = [0f32; 8];
            x[..ch].copy_from_slice(&fr[..ch]);
            let mut y = [0f32; 8];
            for c in 0..8 {
                y[c] = b0 * x[c] + z1[c];
                z1[c] = b1 * x[c] - a1 * y[c] + z2[c];
                z2[c] = b2 * x[c] - a2 * y[c];
            }
            fr[..ch].copy_from_slice(&y[..ch]);
        }
        for c in 0..ch {
            self.z[c] = [if z1[c].abs() < 1e-20 { 0.0 } else { z1[c] }, if z2[c].abs() < 1e-20 { 0.0 } else { z2[c] }];
        }
    }

    /// Filters channels 0..ch of every frame in place through `bands` in
    /// turn, bit for bit as `process` band after band, in one pass over the
    /// frames for up to four bands: each band's recurrence is a chain of
    /// dependent operations per frame (latency-bound), and the chains of
    /// bands run together overlap.
    pub fn process_bands(bands: &mut [&mut Biquad], frames: &mut [[f32; 8]], ch: usize) {
        let ch = ch.min(8);
        if ch == 0 {
            return;
        }
        for group in bands.chunks_mut(4) {
            match group.len() {
                1 => run_bands::<1>(group, frames, ch),
                2 => run_bands::<2>(group, frames, ch),
                3 => run_bands::<3>(group, frames, ch),
                _ => run_bands::<4>(group, frames, ch),
            }
        }
    }
}

/// Bit masks of the lanes below `n` of an eight-lane frame (all ones there,
/// zero above): lanes picked by masks keep vector form (a copy of the first
/// `n` lanes was a library call per frame, a loop over them ran lane by
/// lane).
pub fn lane_mask(n: usize) -> [u32; 8] {
    let mut m = [0u32; 8];
    for (c, x) in m.iter_mut().enumerate() {
        if c < n {
            *x = !0;
        }
    }
    m
}

/// `N` biquads (`group`, in order) over channels 0..ch of `frames`.
fn run_bands<const N: usize>(group: &mut [&mut Biquad], frames: &mut [[f32; 8]], ch: usize) {
    let mut coef = [([0f32; 3], [0f32; 2]); N];
    // (Per band: z1 and z2 by lane; unused lanes start at zero, as in a
    // band's own pass.)
    let mut z = [[[0f32; 8]; 2]; N];
    for k in 0..N {
        coef[k] = (group[k].b, group[k].a);
        for c in 0..ch {
            (z[k][0][c], z[k][1][c]) = (group[k].z[c][0], group[k].z[c][1]);
        }
    }
    let m = lane_mask(ch);
    for fr in frames.iter_mut() {
        // (Unused lanes as zeros: no denormal or NaN arithmetic there.)
        let mut x = [0f32; 8];
        for c in 0..8 {
            x[c] = f32::from_bits(fr[c].to_bits() & m[c]);
        }
        for k in 0..N {
            let ([b0, b1, b2], [a1, a2]) = coef[k];
            let mut y = [0f32; 8];
            for c in 0..8 {
                y[c] = b0 * x[c] + z[k][0][c];
                z[k][0][c] = b1 * x[c] - a1 * y[c] + z[k][1][c];
                z[k][1][c] = b2 * x[c] - a2 * y[c];
            }
            x = y;
        }
        for c in 0..8 {
            fr[c] = f32::from_bits((x[c].to_bits() & m[c]) | (fr[c].to_bits() & !m[c]));
        }
    }
    for k in 0..N {
        for c in 0..ch {
            // (Denormals after silence.)
            let (z1, z2) = (z[k][0][c], z[k][1][c]);
            group[k].z[c] = [if z1.abs() < 1e-20 { 0.0 } else { z1 }, if z2.abs() < 1e-20 { 0.0 } else { z2 }];
        }
    }
}

/// A submixer compressor (parameter 0x20000002, words {index, threshold,
/// slope, -, attack s, release s, gain, detector window ms}) as another port's values
/// read: above the threshold (linear) the level rises by `slope` dB per dB
/// (0.5 = 2:1, 1 = none); the gain then applies (it matches the reduction
/// at the bus's typical level: e.g. threshold -21 dB, slope 0.87, gain +2 dB).
/// The detector follows the loudest channel (RMS over the window, peak when
/// it is 0) with the attack and release times.
#[derive(Clone, Debug)]
pub struct Compressor {
    thr: f32,
    slope: f32,
    gain: f32,
    att: f32,
    rel: f32,
    ms_coef: f32,
    ms: f32,
    env: f32,
}

impl Compressor {
    pub fn new(words: &[u32], rate: u32) -> Compressor {
        let mut c = Compressor { thr: 1.0, slope: 1.0, gain: 1.0, att: 0.0, rel: 0.0, ms_coef: 0.0, ms: 0.0, env: 0.0 };
        c.set(words, rate);
        c
    }

    /// New parameters, keeping the detector state.
    pub fn set(&mut self, w: &[u32], rate: u32) {
        let f = |i: usize| w.get(i).map_or(0.0, |&x| f32::from_bits(x));
        let fs = rate.max(1) as f32;
        let coef = |secs: f32| if secs > 0.0 { (-1.0 / (secs * fs)).exp() } else { 0.0 };
        self.thr = f(1).clamp(1e-6, 1.0);
        self.slope = f(2).clamp(0.0, 1.0);
        self.att = coef(f(4).clamp(0.0, 5.0));
        self.rel = coef(f(5).clamp(0.0, 10.0));
        self.gain = f(6).clamp(0.0, 16.0);
        let window_ms = w.get(7).copied().unwrap_or(0).min(10_000);
        self.ms_coef = coef(window_ms as f32 / 1000.0);
    }

    /// No effect at these parameters.
    pub fn is_flat(&self) -> bool {
        (self.slope >= 1.0 || self.thr >= 1.0) && (self.gain - 1.0).abs() < 1e-3
    }

    /// No detector state left (on silence its output is silence anyway; the
    /// state decides how it meets the next sound).
    pub fn at_rest(&self) -> bool {
        self.ms == 0.0 && self.env == 0.0
    }

    /// Compresses channels 0..ch of every frame in place.
    pub fn process(&mut self, frames: &mut [[f32; 8]], ch: usize) {
        let ch = ch.min(8);
        for fr in frames.iter_mut() {
            let mut sq = 0f32;
            for &x in &fr[..ch] {
                sq = sq.max(x * x);
            }
            let level = if self.ms_coef > 0.0 {
                self.ms = self.ms_coef * self.ms + (1.0 - self.ms_coef) * sq;
                self.ms.sqrt()
            } else {
                sq.sqrt()
            };
            let k = if level > self.env { self.att } else { self.rel };
            self.env = k * self.env + (1.0 - k) * level;
            if self.env < 1e-20 {
                self.env = 0.0;
            }
            let g = if self.env > self.thr { (self.thr / self.env).powf(1.0 - self.slope) } else { 1.0 } * self.gain;
            for x in &mut fr[..ch] {
                *x *= g;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compressor_slope_and_gain() {
        // Threshold 0.1 (-20 dB), 2:1, fast peak detector, gain 1: a steady
        // 1.0 (+20 dB over) comes out 10 dB over the threshold (0.316).
        let w = [0, 0.1f32.to_bits(), 0.5f32.to_bits(), 0, 0.001f32.to_bits(), 0.001f32.to_bits(), 1.0f32.to_bits(), 0];
        let mut c = Compressor::new(&w, 48000);
        let mut fr = vec![[1.0f32, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; 4800];
        c.process(&mut fr, 2);
        assert!((fr[4799][0] - 0.316).abs() < 0.005, "{}", fr[4799][0]);
        assert!((fr[4799][1] + 0.316).abs() < 0.005);
        // Below the threshold only the gain applies.
        let w = [0, 0.5f32.to_bits(), 0.5f32.to_bits(), 0, 0.001f32.to_bits(), 0.001f32.to_bits(), 2.0f32.to_bits(), 36];
        let mut c = Compressor::new(&w, 48000);
        let mut fr = vec![[0.1f32; 8]; 4800];
        c.process(&mut fr, 1);
        assert!((fr[4799][0] - 0.2).abs() < 1e-4);
        let off = [0, 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 0.12f32.to_bits(), 0.3f32.to_bits(), 1.0f32.to_bits(), 0];
        assert!(Compressor::new(&off, 48000).is_flat());
    }

    /// Steady-state amplitude of a unit sine at `hz` through the filter
    /// (from the RMS of the second half second: whole periods at these
    /// frequencies).
    fn gain_at(f: &mut Biquad, hz: f32) -> f32 {
        let n = 48000;
        let mut fr: Vec<[f32; 8]> = (0..n).map(|i| {
            let mut x = [0f32; 8];
            x[0] = (std::f64::consts::TAU * hz as f64 * i as f64 / 48000.0).sin() as f32;
            x
        }).collect();
        f.process(&mut fr, 1);
        let ms = fr[n / 2..].iter().map(|x| (x[0] as f64).powi(2)).sum::<f64>() / (n / 2) as f64;
        (2.0 * ms).sqrt() as f32
    }

    #[test]
    fn equalizer_bands() {
        let lp = |fc| Biquad::new(FilterKind::LowPass, fc, 0.707, 1.0, 48000);
        assert!((gain_at(&mut lp(1000.0), 100.0) - 1.0).abs() < 0.02);
        assert!(gain_at(&mut lp(1000.0), 10000.0) < 0.02);
        let mut hp = Biquad::new(FilterKind::HighPass, 100.0, 0.5, 1.0, 48000);
        assert!(gain_at(&mut hp, 20.0) < 0.1);
        assert!((gain_at(&mut hp, 4000.0) - 1.0).abs() < 0.02);
        let mut hs = Biquad::new(FilterKind::HighShelf, 1000.0, 0.707, 0.25, 48000);
        assert!((gain_at(&mut hs, 100.0) - 1.0).abs() < 0.03);
        assert!((gain_at(&mut hs, 12000.0) - 0.25).abs() < 0.02);
        let mut ls = Biquad::new(FilterKind::LowShelf, 200.0, 0.707, 2.0, 48000);
        assert!((gain_at(&mut ls, 30.0) - 2.0).abs() < 0.05);
        assert!((gain_at(&mut ls, 8000.0) - 1.0).abs() < 0.02);
        let mut pk = Biquad::new(FilterKind::Peaking, 1000.0, 1.0, 0.5, 48000);
        assert!((gain_at(&mut pk, 1000.0) - 0.5).abs() < 0.02);
        assert!((gain_at(&mut pk, 50.0) - 1.0).abs() < 0.02);
        let flat = Biquad::new(FilterKind::Peaking, 2000.0, 0.5, 1.0, 48000);
        assert!(flat.is_flat());
        assert!(!lp(24000.0).is_flat());
    }

    #[test]
    fn biquad_lanes_match_per_channel() {
        // The all-lanes filter gives the per-channel recurrence's samples
        // bit for bit and leaves the lanes past `ch` alone.
        let mut seed = 0x1234_5678u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        for ch in 1..=8 {
            let mut f = Biquad::new(FilterKind::Peaking, 800.0, 0.9, 1.7, 48000);
            let (b, a) = (f.b, f.a);
            let mut z = [[0f32; 2]; 8];
            for _block in 0..3 {
                let input: Vec<[f32; 8]> = (0..97).map(|_| std::array::from_fn(|_| rnd())).collect();
                let mut want = input.clone();
                for c in 0..ch {
                    let [mut z1, mut z2] = z[c];
                    for fr in want.iter_mut() {
                        let x = fr[c];
                        let y = b[0] * x + z1;
                        z1 = b[1] * x - a[0] * y + z2;
                        z2 = b[2] * x - a[1] * y;
                        fr[c] = y;
                    }
                    z[c] = [z1, z2];
                }
                let mut got = input.clone();
                f.process(&mut got, ch);
                for (g, w) in got.iter().zip(&want) {
                    for c in 0..8 {
                        assert_eq!(g[c].to_bits(), w[c].to_bits(), "ch {ch} lane {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn bands_in_one_pass_match_band_by_band() {
        // Up to eight bands in one pass (groups of four) give the
        // per-channel recurrences band after band bit for bit, keep each
        // band's state across grains and leave the lanes past `ch` alone.
        let mut seed = 0x8765_4321u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let kinds = [FilterKind::HighPass, FilterKind::Peaking, FilterKind::LowShelf, FilterKind::LowPass, FilterKind::HighShelf];
        for n in 1..=8 {
            for ch in 1..=8 {
                let mut bands: Vec<Biquad> = (0..n).map(|k| Biquad::new(kinds[k % kinds.len()], 150.0 + 900.0 * k as f32, 0.8, 1.4, 48000)).collect();
                let mut one_by_one = bands.clone();
                let coef: Vec<([f32; 3], [f32; 2])> = bands.iter().map(|f| (f.b, f.a)).collect();
                let mut z = vec![[[0f32; 2]; 8]; n];
                for _grain in 0..3 {
                    let input: Vec<[f32; 8]> = (0..61).map(|_| std::array::from_fn(|_| rnd())).collect();
                    let mut want = input.clone();
                    for k in 0..n {
                        let (b, a) = coef[k];
                        for c in 0..ch {
                            let [mut z1, mut z2] = z[k][c];
                            for fr in want.iter_mut() {
                                let x = fr[c];
                                let y = b[0] * x + z1;
                                z1 = b[1] * x - a[0] * y + z2;
                                z2 = b[2] * x - a[1] * y;
                                fr[c] = y;
                            }
                            z[k][c] = [z1, z2];
                        }
                    }
                    let mut got = input.clone();
                    let mut refs: Vec<&mut Biquad> = bands.iter_mut().collect();
                    Biquad::process_bands(&mut refs, &mut got, ch);
                    // (And the band-by-band passes `tune ngs2_vec` 0 keeps.)
                    let mut old = input.clone();
                    for f in one_by_one.iter_mut() {
                        f.process_one(&mut old, ch);
                    }
                    for ((g, o), w) in got.iter().zip(&old).zip(&want) {
                        for c in 0..8 {
                            assert_eq!(g[c].to_bits(), w[c].to_bits(), "{n} bands, ch {ch}, lane {c}");
                            assert_eq!(o[c].to_bits(), w[c].to_bits(), "{n} bands one by one, ch {ch}, lane {c}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn envelope_attack_hold_release() {
        // Up to 1.0 over 4 samples, hold; release to 0 over 100.
        let mut e = Envelope::new(vec![(0, 4, 1.0), (0, 100, 0.0)], 1);
        let a: Vec<f32> = (0..6).map(|_| e.step()).collect();
        assert_eq!(a, vec![0.0, 0.25, 0.5, 0.75, 1.0, 1.0]);
        assert!(e.release());
        let r: Vec<f32> = (0..101).map(|_| e.step()).collect();
        assert!(r[0] == 1.0 && (r[50] - 0.5).abs() < 1e-6 && r[100] == 0.0);
        assert!(e.done());
        let mut none = Envelope::new(Vec::new(), 0);
        assert_eq!(none.step(), 1.0);
        assert!(!none.release());
    }

    /// The game's own tables, a value every sixteenth (0x12b6fa0, 0x12b71b0, 0x12b6d90, 0x12b73c0, 0x12b6b80).
    #[test]
    fn envelope_curves_are_the_games() {
        for (kind, want) in [
            (0, [0.25, 0.5, 0.75]),
            (1, [0.086, 0.240, 0.514]),
            (2, [0.512, 0.740, 0.889]),
            (3, [0.146, 0.500, 0.854]),
            (4, [0.333, 0.500, 0.667]),
            (5, [0.383, 0.707, 0.924]),
        ] {
            for (k, w) in want.into_iter().enumerate() {
                let t = (k + 1) as f32 / 4.0;
                assert!((shape(kind, t, false) - w).abs() < 0.001 && (curve(kind, t, false) - w).abs() < 0.001, "{kind} at {t}");
            }
            assert!(curve(kind, 0.0, false).abs() < 1e-6 && (curve(kind, 1.0, false) - 1.0).abs() < 1e-6);
        }
        // A fade out by the sine kind is the fade in backwards.
        assert!((curve(5, 0.25, true) - (1.0 - curve(5, 0.75, false))).abs() < 1e-4);
        // The menus' click: in over 40 ms, slow first, at its full height from then on.
        let mut e = Envelope::new(vec![(1, 1920, 1.0), (0, 480000, 1.0), (0, 480000, 1.0), (0, 0, 0.0)], 3);
        let h: Vec<f32> = (0..4000).map(|_| e.step()).collect();
        assert!((h[960] - 0.240).abs() < 0.002 && h[1920] == 1.0 && h[3999] == 1.0, "{} {}", h[960], h[1920]);
        // Its release has no length: out over a millisecond, without a click.
        assert!(e.release() && e.releasing());
        let h: Vec<f32> = (0..65).map(|_| e.step()).collect();
        assert!(h.windows(2).all(|w| (w[0] - w[1]).abs() < 0.02) && h[64] == 0.0 && e.done());
    }

    /// What a PS4 shows of the high-pass "at 1 Hz" with a Q of 0.769 on the way out: 3 dB at 44 Hz, 6 at 35, 8.5 at 29.
    #[test]
    fn filters_go_no_lower_than_48_hz() {
        for asked in [0.0, 1.0, 48.0] {
            let mut f = Biquad::new(FilterKind::HighPass, asked, 0.769, 1.0, 48000);
            for (hz, want) in [(44.0, -3.1), (35.0, -6.0), (29.0, -8.8), (56.0, -1.2), (100.0, 0.0)] {
                let db = 20.0 * gain_at(&mut f, hz).log10();
                assert!((db - want).abs() < 0.3, "{asked} Hz asked, {hz}: {db}");
            }
        }
    }

    /// The first ear of an impulse through the Shrine's reverb, `glide` telling the parameters before each block of 256.
    const PLACE: I3dl2 = I3dl2 { wet: 1.0, dry: 0.0, room: -674, room_hf: -57, decay: 1.16, decay_hf: 0.69, reflections: -1151, reflections_delay: 0.065, reverb: -183, reverb_delay: 0.0295, hf_reference: 1374.6 };

    fn ring(blocks: usize, glide: impl Fn(usize, &mut Reverb)) -> Vec<f32> {
        ring_in(PLACE, blocks, glide)
    }

    fn ring_in(p: I3dl2, blocks: usize, glide: impl Fn(usize, &mut Reverb)) -> Vec<f32> {
        let mut r = Reverb::new(p, 48000, true);
        let (mut all, mut out) = (Vec::new(), Vec::new());
        for k in 0..blocks {
            glide(k, &mut r);
            let mut x = [0f32; 256];
            if k == 0 {
                x[0] = 1.0;
            }
            r.process_block(&x, &mut out);
            all.extend(out.iter().map(|o| o[0]));
        }
        all
    }

    /// The game lets a reverb's parameters glide as Wander goes from one place to the next, a step nearly every block: what rings goes on, without a jump.
    #[test]
    fn a_reverb_rings_on_while_its_parameters_glide() {
        let energy = |x: &[f32]| x.iter().map(|v| v * v).sum::<f32>();
        let still = ring(200, |_, _| {});
        let glides = ring(200, |k, r| {
            let mut p = *r.parameters();
            (p.room, p.reflections_delay, p.decay) = (-674 + (k % 3) as i32, 0.065 + 0.0001 * (k % 4) as f32, 1.16 + 0.001 * (k % 5) as f32);
            r.set(p);
        });
        let (a, b) = (energy(&still[12000..]), energy(&glides[12000..]));
        assert!(a > 1e-4 && (a / b - 1.0).abs() < 0.25, "{a} {b}");
        // (Another room altogether: what rings changes over a block and not from one sample to the next.)
        let other = ring(200, |k, r| if k == 60 { r.set(I3dl2 { room: -4000, ..*r.parameters() }) });
        assert_eq!(other[..60 * 256], still[..60 * 256]);
        assert!(other[60 * 256..60 * 256 + 8].iter().zip(&still[60 * 256..]).all(|(a, b)| (a - b).abs() <= b.abs() * 0.05 + 1e-6));
    }

    /// How long a tone's range takes to lose 60 dB: its level 0.25 s and 0.65 s in, over a fifth of a second each.
    fn dies(x: &[f32], lo: f32, hi: f32) -> f64 {
        let at = |t: f32| {
            let s = &x[(t * 48000.0) as usize..][..9600];
            let (mut e, mut hz) = (0f64, lo);
            while hz < hi {
                let (mut c, mut d) = (0f64, 0f64);
                for (i, v) in s.iter().enumerate() {
                    let w = 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / s.len() as f64).cos();
                    let (sn, cs) = (std::f64::consts::TAU * hz as f64 * i as f64 / 48000.0).sin_cos();
                    c += *v as f64 * w * cs;
                    d += *v as f64 * w * sn;
                }
                e += c * c + d * d;
                hz += 10.0;
            }
            10.0 * e.log10()
        };
        60.0 * 0.4 / (at(0.25) - at(0.65))
    }

    /// DecayHFRatio and RoomHF hold at HFReference: there this place's reverb dies in 0.8 s and not in 1.16, higher up faster still.
    #[test]
    fn high_tones_die_as_fast_as_asked() {
        let x = ring(260, |_, _| {});
        let (low, there, high) = (dies(&x, 150.0, 350.0), dies(&x, 1250.0, 1500.0), dies(&x, 4000.0, 4300.0));
        assert!((low - 1.14).abs() < 0.2, "{low}");
        assert!((there - 0.8).abs() < 0.15, "{there}");
        assert!(high < 0.45, "{high}");
        // The Shrine asks for more than 1: there they last longer than the low ones, and nothing grows.
        let x = ring_in(I3dl2 { decay: 1.1, decay_hf: 1.45, hf_reference: 1667.0, ..PLACE }, 260, |_, _| {});
        let (low, high) = (dies(&x, 100.0, 250.0), dies(&x, 2500.0, 3500.0));
        assert!((low - 1.15).abs() < 0.2, "{low}");
        assert!((high - 1.6).abs() < 0.3, "{high}");
    }

    /// A tail begins as loud whether it lasts one second or three, as on the PS4: a short one holds less, and is heard less.
    #[test]
    fn a_tail_begins_as_loud_however_long_it_is() {
        let energy = |x: &[f32]| x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>();
        let of = |decay| ring_in(I3dl2 { room: 0, room_hf: 0, decay, decay_hf: 1.0, reflections: -10000, reverb: 0, reverb_delay: 0.01, ..PLACE }, 1000, |_, _| {});
        let (short, long) = (of(0.8), of(2.7));
        let db = 10.0 * (energy(&long[3000..8000]) / energy(&short[3000..8000])).log10();
        assert!((0.0..2.5).contains(&db), "{db}");
        for (x, decay) in [(&short, 0.8), (&long, 2.7)] {
            let db = 10.0 * (energy(x) / (TAIL as f64 * decay)).log10();
            assert!(db.abs() < 1.5, "{decay}: {db}");
        }
    }

    #[test]
    fn reverb_is_wet_only_and_decays() {
        let p = I3dl2 { wet: 1.0, dry: 0.0, room: 0, room_hf: 0, decay: 1.0, decay_hf: 1.0, reflections: -10000, reflections_delay: 0.01, reverb: 0, reverb_delay: 0.0, hf_reference: 5000.0 };
        let mut r = Reverb::new(p, 48000, false);
        // An impulse: no output at once (wet only), the energy a tail of a second has (`TAIL`), and the last 0.5 s far below the first.
        let first = r.process(1.0);
        assert!(first[0].abs() < 1e-6 && first[1].abs() < 1e-6);
        let mut e = [0f64; 2];
        let mut early = 0f64;
        let mut late = 0f64;
        for i in 1..96000 {
            let y = r.process(0.0);
            for k in 0..2 {
                e[k] += (y[k] as f64).powi(2);
            }
            if i < 24000 {
                early += (y[0] as f64).powi(2);
            } else if i >= 72000 {
                late += (y[0] as f64).powi(2);
            }
        }
        assert!(e[0] > 0.7 && e[0] < 1.4, "energy {e:?}");
        assert!(late < early * 1e-3, "early {early} late {late}");
    }

    #[test]
    fn reverb_blocks_match_frame_by_frame() {
        // Grains (and odd lengths, longer than an allpass) give the frame-by-
        // frame results bit for bit, in both forms.
        let p = I3dl2 { wet: 1.0, dry: 0.0, room: -200, room_hf: -300, decay: 2.7, decay_hf: 0.7, reflections: -1200, reflections_delay: 0.02, reverb: 500, reverb_delay: 0.03, hf_reference: 5000.0 };
        let mut x = 0x1357_2468u32;
        let input: Vec<f32> = (0..6000)
            .map(|i| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                if i % 1500 < 400 { (x as i32) as f32 / 2.2e9 } else { 0.0 }
            })
            .collect();
        for multi in [false, true] {
            let mut a = Reverb::new(p, 48000, multi);
            let want: Vec<[f32; 8]> = input.iter().map(|&v| a.process(v)).collect();
            let mut b = Reverb::new(p, 48000, multi);
            let mut got = Vec::new();
            let mut out = Vec::new();
            for chunk in input.chunks(700).flat_map(|c| c.chunks(256)) {
                b.process_block(chunk, &mut out);
                got.extend_from_slice(&out);
            }
            assert_eq!(got.len(), want.len());
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert!(g.iter().zip(w).all(|(p, q)| p.to_bits() == q.to_bits()), "multi {multi} frame {i}");
            }
        }
    }

    #[test]
    fn multichannel_reverb_fills_every_channel_but_the_lfe() {
        // Noise in: each output channel but the LFE carries the late reverb
        // at about the two-channel form's energy, the channels mutually
        // uncorrelated (|r| < 0.1), the LFE silent.
        let p = I3dl2 { wet: 1.0, dry: 0.0, room: 0, room_hf: 0, decay: 2.0, decay_hf: 0.8, reflections: -10000, reflections_delay: 0.01, reverb: 0, reverb_delay: 0.02, hf_reference: 5000.0 };
        let (mut multi, mut two) = (Reverb::new(p, 48000, true), Reverb::new(p, 48000, false));
        let mut x = 0x2468_ace1u32;
        let (mut e, mut e2, mut cross) = ([0f64; 8], 0f64, [[0f64; 8]; 8]);
        for i in 0..48000 * 4 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let s = (x as i32) as f32 / 2.2e9;
            let (y, y2) = (multi.process(s), two.process(s));
            if i < 48000 {
                continue;
            }
            e2 += (y2[0] as f64).powi(2);
            for a in 0..8 {
                e[a] += (y[a] as f64).powi(2);
                for b in 0..8 {
                    cross[a][b] += y[a] as f64 * y[b] as f64;
                }
            }
        }
        assert_eq!(e[3], 0.0);
        for a in REVERB_SLOTS {
            let db = 10.0 * (e[a] / e2).log10();
            assert!(db.abs() < 1.5, "channel {a}: {db:.2} dB against the two-channel form");
            for b in REVERB_SLOTS.into_iter().filter(|&b| b > a) {
                let r = cross[a][b] / (e[a] * e[b]).sqrt();
                assert!(r.abs() < 0.1, "channels {a} and {b}: correlation {r:.3}");
            }
        }
    }

    #[test]
    fn reverb_passes_no_dc() {
        // A constant input (DC) leaves no lasting output: the combs used to
        // hold ~13 times the broadband gain at DC.
        let mut r = Reverb::new(I3dl2 { wet: 1.0, dry: 0.0, room: 0, room_hf: 0, decay: 3.0, decay_hf: 0.8, reflections: 0, reflections_delay: 0.02, reverb: 0, reverb_delay: 0.04, hf_reference: 5000.0 }, 48000, false);
        let mut last = 0f32;
        for i in 0..48000 * 3 {
            let l = r.process(1.0)[0];
            if i >= 48000 * 5 / 2 {
                last = last.max(l.abs());
            }
        }
        assert!(last < 0.01, "lasting output {last}");
        // (Speech-band content still reverberates.)
        let mut r = Reverb::new(I3dl2 { wet: 1.0, dry: 0.0, room: 0, room_hf: 0, decay: 3.0, decay_hf: 0.8, reflections: 0, reflections_delay: 0.02, reverb: 0, reverb_delay: 0.04, hf_reference: 5000.0 }, 48000, false);
        let mut e = 0f32;
        for i in 0..48000 {
            let x = if i < 4800 { (i as f32 * std::f32::consts::TAU * 440.0 / 48000.0).sin() } else { 0.0 };
            let l = r.process(x)[0];
            if i >= 9600 {
                e += l * l;
            }
        }
        assert!(e > 1.0, "tail energy {e}");
    }

    #[test]
    fn limiter_reduces_gain_instead_of_clipping() {
        let mut l = Limiter::new(48000);
        // A 1 kHz tone at twice the threshold: no sample over it, and the
        // waveform's shape kept - no flat tops (runs of 3 or more equal
        // samples; clipping at the threshold makes most of each cycle one).
        let (mut flat, mut run) = (0, 0);
        let mut prev = 0f32;
        let mut over = 0f32;
        for i in 0..4800 {
            let x = 2.0 * (i as f32 * std::f32::consts::TAU * 1000.0 / 48000.0).sin();
            let mut fr = [x, -x, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            l.process(&mut fr, 0.5);
            over = over.max(fr[0].abs() - 0.5);
            run = if i > 480 && (fr[0] - prev).abs() < 1e-7 && fr[0].abs() > 0.4 { run + 1 } else { 0 };
            if run == 2 {
                flat += 1;
            }
            prev = fr[0];
        }
        assert!(over <= 1e-6, "over the threshold by {over}");
        assert!(flat == 0, "{flat} flat tops");
        // Below the threshold the gain recovers toward 1.
        for _ in 0..48000 {
            let mut fr = [0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
            l.process(&mut fr, 0.5);
        }
        assert!(l.gain(0.5) > 0.99, "gain {}", l.gain(0.5));
        // DC is removed.
        let mut fr = [0.0; 8];
        for _ in 0..48000 {
            fr = [0.3; 8];
            l.process(&mut fr, 0.0);
        }
        assert!(fr[0].abs() < 0.01, "dc {}", fr[0]);
    }

    #[test]
    fn taps_delay_dry_and_wet() {
        // Dry 0, wet 1, input 1, feedback 0, low-pass 24 kHz, 2 taps: (0.5 @ 1 ms), (0.25 @ 2 ms).
        let w = [0, 1.0f32.to_bits(), 1.0f32.to_bits(), 0, 24000.0f32.to_bits(), 2, 0.5f32.to_bits(), 1.0f32.to_bits(), 0.25f32.to_bits(), 2.0f32.to_bits()];
        let mut t = Taps::from_words(&w, 48000).unwrap();
        assert_eq!(t.taps, vec![(0.5, 48), (0.25, 96)]);
        let mut x = [0f32; 8];
        x[0] = 1.0;
        let y0 = t.process(&x, 2);
        assert_eq!(y0[0], 0.0, "no dry signal");
        let z = [0f32; 8];
        let ys: Vec<f32> = (1..200).map(|_| t.process(&z, 2)[0]).collect();
        assert!((ys[47] - 0.5).abs() < 1e-6, "{}", ys[47]);
        assert!((ys[95] - 0.25).abs() < 1e-6, "{}", ys[95]);
        assert!(ys.iter().enumerate().all(|(i, &v)| i == 47 || i == 95 || v == 0.0));
        // As the game sets those before its reverbs: all dry, one tap without a level: what goes in comes out, at once and unchanged.
        let w = [1.0f32.to_bits(), 0, 1.0f32.to_bits(), 0.067f32.to_bits(), 24000.0f32.to_bits(), 1, 0, 1000.0f32.to_bits()];
        let mut t = Taps::from_words(&w, 48000).unwrap();
        for k in 0..300 {
            let mut x = [0f32; 8];
            for (c, v) in x.iter_mut().enumerate() {
                *v = (k * (c + 1)) as f32 * 0.001;
            }
            assert_eq!(t.process(&x, 8), x);
        }
        // Dry and wet together, half of the input into the line, the echo coming back.
        let w = [0.5f32.to_bits(), 0.8f32.to_bits(), 0.5f32.to_bits(), 0.25f32.to_bits(), 24000.0f32.to_bits(), 1, 1.0f32.to_bits(), 1.0f32.to_bits()];
        let mut t = Taps::from_words(&w, 48000).unwrap();
        let mut x = [0f32; 8];
        x[1] = 1.0;
        let mut ys = vec![t.process(&x, 2)[1]];
        ys.extend((1..150).map(|_| t.process(&[0.0; 8], 2)[1]));
        for (i, want) in [(0, 0.5), (48, 0.4), (96, 0.1), (144, 0.025)] {
            assert!((ys[i] - want).abs() < 1e-6, "{i}: {}", ys[i]);
        }
    }

    #[test]
    fn taps_match_the_modulo_form() {
        // Feedback, a low-pass and three taps (one at the longest delay):
        // bit for bit what the per-frame modulo and feedback sum gave.
        let w = [0.4f32.to_bits(), 0.8f32.to_bits(), 0.9f32.to_bits(), 0.6f32.to_bits(), 3000.0f32.to_bits(), 3, 0.5f32.to_bits(), 1.0f32.to_bits(), (-0.3f32).to_bits(), 2.5f32.to_bits(), 0.25f32.to_bits(), 4.0f32.to_bits()];
        let mut t = Taps::from_words(&w, 48000).unwrap();
        let (n, coef) = (t.buf.len(), t.coef);
        let (mut buf, mut pos, mut lp) = (vec![[0f32; 8]; n], 0usize, [0f32; 8]);
        let mut x = 0x2545_f491u32;
        for _ in 0..2000 {
            let fr: [f32; 8] = std::array::from_fn(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (x as i32) as f32 / 2e9
            });
            let mut want = [0f32; 8];
            for &(g, d) in &t.taps {
                let f = &buf[(pos + n - d.min(n - 1)) % n];
                for c in 0..3 {
                    want[c] += g * f[c];
                }
            }
            let sum: f32 = t.taps.iter().map(|t| t.0.abs()).sum();
            let fb = if sum > 0.0 { t.feedback.min(0.95 / sum) } else { 0.0 };
            let mut wr = [0f32; 8];
            for c in 0..3 {
                lp[c] = want[c] * (1.0 - coef) + lp[c] * coef;
                want[c] = fr[c] * t.dry + lp[c] * t.wet;
                wr[c] = fr[c] * t.input + lp[c] * fb;
            }
            buf[pos] = wr;
            pos = (pos + 1) % n;
            let got = t.process(&fr, 3);
            assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn effects_settle_after_silence() {
        // A reverb and a delay after an impulse: not settled while their
        // tails ring, settled within seconds of silence and then cleared:
        // silence in, silence out.
        let mut r = Reverb::new(I3dl2::default(), 48000, false);
        r.process(1.0);
        for _ in 0..4800 {
            r.process(0.0);
        }
        assert!(!r.settle(1e-9));
        let mut n = 4800;
        while !r.settle(1e-9) {
            for _ in 0..4800 {
                r.process(0.0);
            }
            n += 4800;
            assert!(n < 48000 * 30, "the reverb never settled");
        }
        for _ in 0..48000 {
            assert_eq!(r.process(0.0), [0.0; 8]);
        }
        let words = [0, 0.5f32.to_bits(), 1.0f32.to_bits(), 0.3f32.to_bits(), 8000f32.to_bits(), 2, 0.6f32.to_bits(), 120f32.to_bits(), 0.4f32.to_bits(), 250f32.to_bits()];
        let mut t = Taps::from_words(&words, 48000).unwrap();
        t.process(&[1.0; 8], 2);
        for _ in 0..4800 {
            t.process(&[0.0; 8], 2);
        }
        assert!(!t.settle(1e-9));
        let mut n = 4800;
        while !t.settle(1e-9) {
            for _ in 0..4800 {
                t.process(&[0.0; 8], 2);
            }
            n += 4800;
            assert!(n < 48000 * 30, "the delay never settled");
        }
        for _ in 0..48000 {
            assert_eq!(t.process(&[0.0; 8], 2), [0.0; 8]);
        }
    }
}
