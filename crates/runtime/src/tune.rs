//! Run-time tunables for A/B measurements within one session: initial values
//! come from `BB_*` environment variables, `tune <name> <value>` on the
//! control channel changes them while the title runs.

use std::sync::atomic::{AtomicI64, Ordering};

/// Memory waits met by the CP's own queued end-of-pipe writes become barriers
/// in the current batch (`SOTC_INBATCH_WAITS`, 1).
pub const INBATCH_WAITS: usize = 0;
/// Commands after which a batch is submitted (`SOTC_BATCH_MAX`, 128). Old
/// Yharnam, in-session A/B: 32/16 27.0 fps, 64/32 28.3; once CP copies of
/// GPU-written data no longer drained the GPU, 64/32 29.35, 128/64 29.9 (the
/// title's cap), 128/32 29.65. Deeper batches let the GPU thread run ahead
/// through GPU-heavy passes (6 batch slots in flight).
pub const BATCH_MAX: usize = 1;
/// Commands after which a batch is submitted while the GPU has no submitted
/// work left (`SOTC_BATCH_IDLE`, 64; 4 submitted ~2,400 small batches/s, each
/// vkQueueSubmit costing tens of microseconds; 2026-11-05 at full clocks 16
/// against 64 the Shrine -3.5% in 3 of 3 rounds, colossus 5 -1.6%, 8 and 32
/// level with 16. 2026-11-08, as a local display runs it (no
/// `batch_idle_starved`): frame replays 64/16 the graphics thread's CPU
/// 0.83-0.93 in 5 of 6; standing rounds the Shrine -2.7% (4 of 4), a riding
/// view -2.5% (3 of 4), colossus 5 -2.7%, the clock 1-6% higher in 14 of 16
/// rounds: fewer batches spare the other threads' CPU too. Each batch
/// boundary also costs the next draw its bind memo (`BindKey::batch`):
/// ~14 us; a Shrine frame 206 -> 129 batches, under the driver's 256 a
/// present with more room. LOG 2026-11-08 midday.)
pub const BATCH_IDLE: usize = 2;

/// Draws fetch read-only vertex/index data from VRAM copies (`SOTC_VCACHE`, 1).
pub const VCACHE: usize = 3;
/// Textures read from guest memory are detiled on the GPU where possible
/// (`SOTC_GPU_TEXTURES`, 1).
pub const GPU_TEXTURES: usize = 4;

/// Engine fill/copy kernels done in guest memory in place on the GPU
/// instead of running them (bit mask, `SOTC_ELIDE_EXT`, 11): 1 = fills of a
/// render target that are not clears (unorm8), 2 = fills of other memory,
/// 4 = copies that are not whole-surface image copies (off: in Trico's cave
/// they wait for in-flight write-backs, CP sync waits 59 vs 11 ms per frame);
/// 8 = array layer 0 fills as layer clears.
pub const ELIDE_EXT: usize = 5;

/// Images unused for a while are evicted from VRAM (`SOTC_EVICT`, 1; 0 keeps
/// everything, as before eviction existed).
pub const EVICT: usize = 6;

/// Vertex shaders' extra position exports become clip/cull distances per
/// PA_CL_VS_OUT_CNTL (`SOTC_CLIP_DIST`, 1; 0 drops them as before).
pub const CLIP_DIST: usize = 7;

/// Occlusion query results (PIXEL_PIPE_STAT_DUMP) from Vulkan occlusion
/// queries (`SOTC_OCCL`, 1; 0 leaves the result memory unwritten as before).
pub const OCCL: usize = 8;

/// FP32 denormals flushed as the shaders' FLOAT_MODE asks (`SOTC_FTZ`, 1;
/// 0 leaves the driver's default).
pub const FTZ: usize = 9;

/// Tessellated draws emulated (`SOTC_TESS`, 1; 0 skips them as before).
pub const TESS: usize = 10;

/// Guest-memory textures overlapping this batch's GPU writes are validated
/// before descriptors are allocated instead of flushing (`SOTC_EARLY_TEX`, 1).
pub const EARLY_TEX: usize = 11;

/// CP memory-to-memory DMA of data this batch's shaders wrote is copied on
/// the GPU in queue order instead of draining the GPU (`SOTC_DMA_GPU`, 1).
pub const DMA_GPU: usize = 12;

/// Per-draw SGPR data (user data, scalar-load results) is written to a
/// device-local ring through the BAR window instead of host memory the GPU
/// reads over PCIe (`SOTC_BAR_SGPR`, 0: in Old Yharnam GPU busy -15 ms/s but
/// 29.1 vs 29.3 fps, in-session A/B).
pub const BAR_SGPR: usize = 13;

/// When more title submissions are already queued, a submission's
/// end-of-pipe actions stay pending in the command processor and its batch
/// continues into the next submission instead of being submitted at its end
/// (`SOTC_COALESCE`, 1; flips always submit, memory waits commit as before;
/// 0: every submission's end commits). These commits were a third of the
/// CP's (run 20261027-084816, Gaius). In-run A/B, run 20261027-085705, 4
/// rounds of 60 s at matched clocks: the Shrine 96-98 vs 99-102 ms frame
/// median in all four rounds, p90 126-140 vs 139-146, batches 118 vs 127 a
/// frame; Gaius p90 lower in all four, the median lower in the two rounds
/// whose clocks matched, batches 76 vs 81.
pub const COALESCE: usize = 14;

/// Write-watch queries for texture and VRAM-mirror validation cover whole
/// 64 KiB blocks, each queried at most once per CPU epoch; later checks in
/// a block read the page stamps (`SOTC_WW_BLOCKS`, 1; 0 queries each range).
pub const WW_BLOCKS: usize = 15;

/// DISPATCH_INDIRECT reads its GPU-written arguments on the GPU (validated
/// by a kernel) instead of the CP waiting for the work that wrote them
/// (`SOTC_GPU_INDIRECT`, 1).
pub const GPU_INDIRECT: usize = 16;

/// Fast-clear metadata (HTILE/CMASK) written by GPU work not yet complete is
/// sampled on the GPU and gates the clears through conditional rendering,
/// instead of draining the GPU to read it (`SOTC_META_GPU`, 1).
pub const META_GPU: usize = 17;

/// Diagnostic, unsafe: 0 skips the full barrier at render-pass changes
/// (dependencies through sampled render targets break) to measure what those
/// barriers cost on the GPU (`SOTC_PASS_BARRIER`, 1).
pub const PASS_BARRIER: usize = 18;

/// Diagnostic: VRAM mirror pages count registered GPU writes (which the
/// mirror itself holds) as changes and copy them in again from guest memory
/// once written back (`SOTC_MIRROR_GPU_STAMPS`, 0; 1 = the behaviour before
/// the tracker separated CPU writes).
pub const MIRROR_GPU_STAMPS: usize = 19;

/// Shaders whose scalar loads use addresses computed at run time (vector
/// pointer arithmetic + v_readfirstlane) run, reading through a window at
/// the pointer (`SOTC_DYN_LOADS`, 1; 0 skips them as before).
pub const DYN_LOADS: usize = 20;

/// Read-only buffer bindings of at least this many KiB come from the VRAM
/// mirror (copied in when the CPU changes them) rather than a copy into the
/// host-memory upload ring per binding (`SOTC_VCACHE_READ_MIN_KIB`, 16).
/// Below 64 only in mirror windows that exist. (16, not 64: rotated rounds
/// in one boot, fps / 99th-percentile frame vs 64 - the Trico battle +7% /
/// -10% (its ~700 culling dispatches a frame each bound 27 and 43 KiB
/// tables), Falling Bridge +4% / -6%, First Antenna +3% / -5%; 8 KiB as
/// fast with worse tails.)
pub const VCACHE_READ_MIN_KIB: usize = 21;

/// Depth targets read through a smaller T# only by integer texel coordinates
/// are bound directly instead of copied cropped (`SOTC_DEPTH_LOAD_VIEW`, 1).
pub const DEPTH_LOAD_VIEW: usize = 22;

/// The engine's copy/fill kernels run as buffer or image operations
/// (`SOTC_ELIDE_UTILITY`, 1; 0 runs them as shaders).
pub const ELIDE_UTILITY: usize = 23;

/// Written buffer bindings of at least this many KiB work in the VRAM mirror
/// (else a device-ring copy set up per binding and written back)
/// (`SOTC_VCACHE_WRITE_MIN_KIB`, 16). Below 64 only in mirror windows that exist.
/// (16, not 64: rotated in one boot each, uncapped, fps vs 64 - the Trico
/// battle +6.5% (4 KiB +3.1%), Second Flight +2.5% (32 KiB +1.7%), First
/// Antenna +1.4% (8 KiB +2.5%, sd ~3). The copy each smaller one costs - an
/// upload with forwards, a GPU copy and a write-back the next write-watch
/// round finds written again - ~1.6 us against ~1.0 in the mirror.) SotC at
/// 2.0 GHz: ~12,500 such small written bindings a second in the Shrine at ~6.2
/// us against ~4.9 us a mirror-written one (run 20261029-101229); 4 vs 16
/// in-run (run -134654, pairs at equal clocks only -- the host swung between
/// ~788 MHz and ~1,988 MHz): the Shrine 92.5 vs 93.3 ms, Gaius 162.1 vs 162.1
/// and 163.7 vs 161.0 -- 16 stays.
pub const VCACHE_WRITE_MIN_KIB: usize = 24;

/// Read-only bindings smaller than `vcache_read_min_kib` whose range has GPU
/// writes not yet in guest memory bind the VRAM mirror (which holds or gets
/// them) instead of an upload with forwards (`SOTC_VCACHE_GPU_READS`, 0).
pub const VCACHE_GPU_READS: usize = 25;

/// Lazy write-back of mirror-resident GPU writes (gpu/lazywb.rs)
/// (`SOTC_LAZY_WB`, 1; 0 writes everything back after each batch).
pub const LAZY_WB: usize = 26;

/// CP waits (WAIT_REG_MEM, MEM_SEMAPHORE) sleep until submissions,
/// completions or CP writes change memory (`SOTC_CP_WAIT_NOTIFY`, 1; 0 polls
/// with 100 us sleeps).
pub const CP_WAIT_NOTIFY: usize = 27;

/// Depth targets sampled through a smaller T# are copied to their color
/// shadow by one compute pass reading the depth view (`SOTC_DEPTH_COPY_CS`, 1;
/// 0: depth -> buffer -> color transfers).
pub const DEPTH_COPY_CS: usize = 28;

/// A read-only binding of a guest range this batch already copied into the
/// upload ring in the current CPU epoch, untouched by registered writes
/// since, reuses that copy (`SOTC_UPLOAD_REUSE`, 1; 0: a copy per binding).
pub const UPLOAD_REUSE: usize = 29;

/// Read-only bindings of up to `BAR_UPLOAD_MAX` bytes that need no GPU
/// forwards are copied into the device-local BAR ring (when its segment has
/// room) instead of host memory the GPU reads over PCIe (`SOTC_BAR_UPLOADS`,
/// 0: host ring. Cave A/B with upload reuse, run 20261013-030209: GPU busy
/// 129 vs 110 ms per frame with it, same fps; no BAR fallbacks).
pub const BAR_UPLOADS: usize = 30;

/// Index data whose guest memory is current is fetched from the VRAM mirror
/// (copied in once, then per CPU-written page) instead of a host-ring copy
/// per draw (`SOTC_INDEX_MIRROR`, 1). Before the write protection of cold
/// blocks (`CPU_WATCH`) the mirror's write-watch checks ate the gain (run
/// 20261013-032442: 0.88 vs 1.00 fps); with it (run 20261013-120421, CPU
/// 31%) 4.70 vs 4.46 fps, GPU-thread CPU per command -5.5%, upload time
/// per command -49%.
pub const INDEX_MIRROR: usize = 31;

/// CP threads check a separately locked summary of the current batch's
/// pending GPU writes and in-place reads before direct memory accesses, and
/// take the renderer lock only on overlap; their writes' mirror/upload-cache
/// invalidations are applied by the renderer before its next command
/// (`SOTC_CP_SYNC_VIEW`, 1; 0: the renderer lock for every access).
pub const CP_SYNC_VIEW: usize = 32;

/// CPU-sourced textures of at most `SMALL_IMAGE_BYTES` unused for 600
/// frames are evicted even with image eviction off (`SOTC_EVICT_SMALL`, 2;
/// 1: only those): the cave's tiny R32F textures sit at a new address in the
/// title's per-frame memory every frame (~30 new images per second, nearly
/// never used again). 2: also, of those with the same creation parameters
/// idle for 30 frames, all but the 16 most recently used at once, into the
/// image pool - with 1 the pool stays empty until the first ones age out and
/// each such texture costs a new image (~1 ms at 31% clock, 3 per frame for
/// the first 600 frames after a load; run 20261016-070734: pooled ~85 frames
/// after a load, ~920 live images instead of ~2,600, re-creations at the same
/// rate).
pub const EVICT_SMALL: usize = 33;

/// Dispatches are ordered against earlier dispatches by the buffer ranges
/// they access (`SOTC_DISPATCH_HAZARDS`, 1): a full barrier only where one
/// writes what another since the last barrier read or wrote, or where other
/// GPU work (copies, fills, render passes, storage images, GDS, indirect
/// arguments) is unordered; 0: a full barrier before every dispatch after
/// any write.
pub const DISPATCH_HAZARDS: usize = 34;

/// Page bitmaps of mirror write-backs come from a device-ring area zeroed
/// once per batch (`SOTC_BITS_ARENA`, 1) instead of a fill and a full
/// barrier per registration (0).
pub const BITS_ARENA: usize = 35;

/// Cold 64 KiB blocks (unwritten in consecutive write-watch queries) are made
/// read-only instead of being queried every CPU epoch; a CPU write faults and
/// makes them writable and queried again (`SOTC_CPU_WATCH`, 1; cpuwatch.rs).
pub const CPU_WATCH: usize = 36;

/// Evicted small images (<= 64 KiB) are kept for reuse by later images with
/// the same creation parameters (`SOTC_IMAGE_POOL`, 1): ~3 small textures per
/// frame at fresh addresses each cost a vkAllocateMemory and later a
/// vkFreeMemory (2.5% of the graphics CP in the cave).
pub const IMAGE_POOL: usize = 37;

/// Memory waits keep their poll timer armed across wake-ups by label changes
/// (`SOTC_WAIT_TIMER_KEEP`, 1) instead of re-arming it per wake-up (0;
/// SetWaitableTimer was 3.2% of the graphics CP in the cave).
pub const WAIT_TIMER_KEEP: usize = 38;

/// The completion thread lets write-watch queries in between a batch's
/// write-back entries (`SOTC_WB_LOCK_BUMP`, 1; each mirror-resident full
/// write-back forgets its pages right after its copy) instead of holding the
/// write-watch lock for all of them (0; the graphics CP's queries waited 1.8%);
/// 2: also between the page runs of an entry and between 256 KiB pieces of
/// whole-range mirror write-backs (each piece forgotten right after its copy).
pub const WB_LOCK_BUMP: usize = 39;

/// The graphics CP hands the renderer lock to a waiting compute CP after each
/// command (`SOTC_LOCK_FAIR` 1) instead of usually taking it again at once
/// (0); 2: the compute CPs hand it to a waiting thread (the graphics CP)
/// instead; 3: as 2, and compute CPs let a waiting graphics CP go first.
pub const LOCK_FAIR: usize = 40;

/// A memory wait met by another queue's queued (not yet committed)
/// end-of-pipe or label write is met in GPU order by a full barrier
/// (`SOTC_CROSS_WAITS`, 0): all queues record into one batch, so work recorded
/// after the barrier runs after the work before that write. 0: such a wait
/// lasts until the writing queue commits (submits) its writes. Measured
/// worse in the cave (run 20261013-133752: -7% fps at full clock, -12% at
/// 31%): the graphics CP's label waits shrink, but the CPs then interleave
/// on the renderer lock (its waits 142 -> ~190 ms/s) and each command costs
/// more. 2: only for waits of the graphics queue and the device compute queue
/// 13 (their one-dispatch hand-offs at frame start), not of the per-frame
/// compute queues 17-19. (A mode for the compute queues' waits alone, with
/// two renderers -- after the graphics renderer submits what it recorded --
/// measured worse, branch `two-renderer-waits-wip`.)
pub const CROSS_WAITS: usize = 41;

/// Indirect draws whose arguments earlier GPU work is still writing read
/// them on the GPU (`SOTC_INDIRECT_DRAW_GPU`, 1; `kernels::indirect_draw_cs`)
/// instead of the CP waiting for that work to complete and land (~3 ms per
/// frame in the cave, with the GPU idle meanwhile).
pub const INDIRECT_DRAW_GPU: usize = 42;

/// VRAM-mirror bindings validated before are served again without walking
/// their blocks and pages while their window has had no pages invalidated
/// and their CPU-write checks still count (`SOTC_VBIND_CACHE`, 1).
pub const VBIND_CACHE: usize = 43;

/// GPU work that only fills device-ring ranges nothing used yet from data
/// fixed at record time - written buffers' setup copies (guest data from the
/// upload ring), page-bitmap clears of mirror write-backs - goes into a
/// prologue command buffer submitted ahead of the batch, under one barrier
/// (`SOTC_PROLOGUE`, 1), instead of each with a full barrier in the batch (0;
/// ~350 setup-copy and ~135 bitmap barriers per frame in the cave).
pub const PROLOGUE: usize = 44;

/// Shader preparation of a draw/dispatch (decoding its descriptors from
/// registers and guest memory) runs before the CP takes the renderer lock
/// (`SOTC_PREPARE_UNLOCKED`, 1); under the lock its guest reads are checked
/// against pending GPU writes as before (prepared again when one is
/// pending). 0: prepared under the lock.
pub const PREPARE_UNLOCKED: usize = 45;

/// A read-only binding whose range one pending GPU write (this batch's or a
/// batch's in flight) covers entirely binds that write's device copy
/// (`SOTC_DEVCOPY_READS`, 0) instead of an upload-ring copy of guest memory
/// with the write forwarded on top (a CPU copy, a GPU copy, two barriers).
/// Cave A/B (run 20261013-145735) on top of `chain_written`: GPU -1.6%,
/// barriers -5%, graphics-CP CPU +1-6%: off on this CPU-bound machine.
pub const DEVCOPY_READS: usize = 46;

/// A dispatch writing exactly the range an earlier command of the batch
/// wrote into a device-ring copy works on that copy in place
/// (`SOTC_CHAIN_WRITTEN`, 1; its write-back lands the newest data, the
/// dispatch hazards order the two) instead of a new copy set up from guest
/// memory with the earlier write forwarded on top and a write-back of its
/// own (another port's cs 0x1130f7bc00 updates one 28 KiB buffer ~325 times a frame).
/// Cave A/B (run 20261013-145735): full barriers -36%, GPU -11% per frame,
/// fps unchanged where the graphics CP is the limit.
pub const CHAIN_WRITTEN: usize = 47;

/// Measurement only (`SOTC_SKIP_CMDS`, 0): 1 records no draws and no
/// dispatches, 2 no draws, 3 no dispatches, 6 no dispatches of the compute
/// queues 17-19 - what the title and the rest of the CP cost without that
/// work (frames then show nothing valid).
pub const SKIP_CMDS: usize = 48;

/// Batches are recorded and submitted by the recorder thread
/// (`SOTC_RECORDER`, 1; `gpu::rec`) instead of by the CP threads under the
/// renderer lock (0). Takes effect at the next batch.
pub const RECORDER: usize = 49;

/// Recorder operations the CPs collect before handing them over
/// (`SOTC_REC_BATCH`, 64; submits hand over at once).
pub const REC_BATCH: usize = 50;

/// After shader preparation and before the renderer lock, the CP prefetches
/// the guest bytes of the stages' small read-only buffers (`SOTC_PREFETCH`, 0):
/// the title's threads wrote them on other cores just before, and the upload
/// copies (~1 us each, ~75,000 per second in the cave) waited for those
/// cache lines under the lock. Measured: copies 1.18 -> 0.78 us, CP time per
/// frame unchanged (issuing the prefetches costs as much).
pub const PREFETCH: usize = 51;

/// Guest-memory copies into the upload ring (read-only and written buffer
/// bindings, mirror copy-in staging) run on the `GPU-copy` thread
/// (`SOTC_ASYNC_COPIES`, 1; `gpu::copier`); a batch's submit waits for its
/// copies (0: the CP copies under the renderer lock).
pub const ASYNC_COPIES: usize = 52;

/// The mirror binding cache (`vbind_cache`) keys validity on the generation of
/// the 4 MiB parts of a window a binding touches (`SOTC_VBIND_PARTS`, 1)
/// instead of the whole window's (0): a GPU write or CPU change elsewhere in a
/// 256 MiB window no longer drops every binding served from it.
pub const VBIND_PARTS: usize = 53;

/// The `GPU-prep` thread prepares the shader stages of graphics-queue draws
/// and dispatches ahead of the graphics CP, which uses a result once it
/// validates (`SOTC_PREP_AHEAD`, 1; `gpu::prepahead`).
pub const PREP_AHEAD: usize = 54;

/// The graphics CP runs each submission as decoded by the `GPU-prep` thread
/// (register writes and packets in execution order) instead of parsing its
/// PM4 itself (`SOTC_DECODED_CP`, 0 since 2026-10-26: in SotC the CP waited
/// for the decoding ~10% of its time -- the prepare thread falls behind on
/// heavy preparations --, more than parsing costs it: the Shrine 325.7 vs
/// 338.5 ms frame median, Valus's arena 213.6 vs 227.5, run 20261026-031254;
/// `gpu::prepahead::Decoded`). (SOTC_POOL_WATCH then counts no graphics
/// indirect buffers.)
pub const DECODED_CP: usize = 55;

/// The `GPU-prep` thread runs at the graphics CP's raised priority
/// (`SOTC_PREP_PRIORITY`, 0; 0: normal).
pub const PREP_PRIORITY: usize = 56;

/// Write-backs whose host writes the write watch then forgets run without
/// holding `mem::WRITE_WATCH_LOCK` (`SOTC_WW_FILTER`, 1): write-watch queries
/// leave out their pages meanwhile (`mem::forget_begin`, in either mode).
/// The mirror's CPU-write checks no longer wait for write-back copies: 10.0
/// -> 5.7 us (cave, ~9,100 per second).
pub const WW_FILTER: usize = 57;

/// VRAM mirror copy-ins of pages no command of the batch used yet go into
/// the batch's prologue instead of the batch, between full barriers
/// (`SOTC_HOIST_COPYINS`, 1): ~75% of copy-ins in the cave, full barriers
/// -15%, GPU time per frame -2.7%.
pub const HOIST_COPYINS: usize = 58;

/// Small guest-to-ring copies are made by the CP itself while the copy thread
/// sleeps instead of waking it (`SOTC_COPY_INLINE`, 0; `gpu::copier`).
pub const COPY_INLINE: usize = 59;

/// Dispatch hazards follow the title's synchronization: a dispatch is
/// ordered behind the conflicting buffer accesses of earlier GPU work only
/// when the title synchronized after them (label waits, cache acquires,
/// events; `cp::TITLE_SYNC`) - PS4 command processors overlap dispatches
/// otherwise (`SOTC_TITLE_SYNC`, 1: any queue's synchronization point; 2: the
/// dispatching queue's own; 0: every conflict). Barriers for our own copies
/// stay. Cave: full barriers -26%, GPU time per frame -21%, +6-9% fps (the
/// compute queues' single-workgroup jobs on shared multi-MiB buffers, which
/// the title issues back to back, no longer run one at a time).
pub const TITLE_SYNC: usize = 60;

/// Descriptor sets of translated shaders are pushed into the command buffer
/// (VK_KHR_push_descriptor) by the recorder thread instead of allocated from
/// the batch's pool and written on the CP threads, for layouts within the
/// device's push limit (`SOTC_PUSH_DESC`, 1). Pipelines are kept per mode: a
/// change applies to pipelines looked up after it (the first use of a mode
/// creates its pipelines; the pipeline cache keeps both). The descriptors go
/// in a buffer published with the recorder's operations. Cave, 31% clock,
/// one boot: -4.6% per frame against template-written sets (rounds after the
/// switch; -1.4% before the buffer, with a heap allocation per push).
pub const PUSH_DESC: usize = 61;

/// Measurement only: busy-waits this many ns per draw / per dispatch of the
/// graphics queue, and per dispatch of the compute queues, under the
/// renderer lock (`SOTC_DELAY_GFX_NS`, `SOTC_DELAY_CS_NS`, 0): how much the
/// frame time follows each queue's per-command cost.
pub const DELAY_GFX_NS: usize = 62;
pub const DELAY_CS_NS: usize = 63;

/// Diagnostics: logs the next this many write-watch validation queries
/// (epochs, range, pages found; `ww:` lines), then 0 again (`SOTC_WW_LOG`, 0).
pub const WW_LOG: usize = 64;

/// Write-watch queries in bulk: when a queue class's required epoch changes
/// (graphics: each submission; compute: each doorbell), the blocks the
/// previous round of its validations asked for and that are due are queried
/// at once, in runs merged across gaps of up to this many 64 KiB blocks (0:
/// each validation queries its own blocks; `SOTC_WW_BULK`, 0). Every query
/// that resets written pages costs a TLB flush on all cores (cave, 31%
/// clock: ~37 us against ~9 us for one that finds none); the graphics CP
/// made ~240 per frame, the same ones each frame. Cave: calls 296 -> 104 per
/// frame, query time -45%, frame -2.5 to -3.4% (64 blocks: more pages, less gain).
/// That was another port (its default 16). SotC's queries cost by page (~30-37
/// ns each) and its rounds re-queried what the previous one asked plus the
/// gaps: in Valus's arena 5.8 million pages a second with rounds, 3.0 without;
/// write-watch time 150 -> 98 ms a second, frame median 109-114 -> 108 ms
/// (A/B in one run, 20261024-173143). Again with cold blocks inside lazily
/// tracked ranges armed (`arm_tracked`; run 20261026-135053, the Shrine at
/// ~2.88 GHz, 4 rounds of 45 s): 0 vs 16, frame median 91.3 vs 94.7 ms,
/// pages 71.5K vs 540.8K and query time 4.25 vs 8.93 ms a flip. Since
/// 2026-10-29 a round goes by the stamp its validations need (the submission
/// clock with `ww_clock`; before, by CPU epochs only, so off by default), it
/// queries only blocks `blocks_to_query` would (not armed, kept inaccessible
/// or unmapped: those were merged into its runs before), and the gap bridges
/// runs into one kernel call without marking what lies between as queried.
pub const WW_BULK: usize = 65;

/// Microseconds the copy thread (`gpu::copier`) keeps polling for the next
/// copy before it sleeps (`SOTC_COPY_SPIN_US`, 150, 50 with 8 or fewer logical
/// processors - `thread::apply_cpu_budget`; was 50): each copy queued
/// while it sleeps wakes it (a kernel call on the CP; ~4% of the graphics CP
/// at 31% clock, where draws come more than 50 us apart). Cave, 31% clock:
/// wakes per frame 890 -> ~4, frame -4 to -6.5% (200 us: -1%). It polls while a CP
/// records and sleeps through the label waits. SotC (run 20261028-202944,
/// Gaius, the laptop's "Silent" scheme at ~610 MHz; with `rec_spin_us`):
/// 1000 against 50 -- the graphics thread 207 against 220 ms of CPU a flip,
/// two clean rounds 5 and 12% shorter frames, one 7% longer; the process
/// ~1,150 against ~1,000 ms of CPU a flip, the clock no higher with less
/// spinning (the scheme caps the frequency). At full clocks (2026-11-06, the
/// Shrine in-run) 150 against 1000: -1.8%, 4 of 5 rounds, and the recorder's
/// likewise -1.4%, 4 of 4: fewer cores busy, a higher clock for the others.
pub const COPY_SPIN_US: usize = 66;

/// A draw reuses the previous draw's render targets when the registers that
/// select them are unchanged, no other draw or dispatch began in between,
/// the previous draw stored nothing but its targets, and the images still
/// exist with no newer guest data (`SOTC_TARGET_CACHE`, 1): consecutive draws
/// of a pass skip the target lookups (~1.2 us per draw at full clock).
pub const TARGET_CACHE: usize = 67;

/// DMA_DATA from memory into a run of registers of one register file is
/// copied at once instead of word by word (`SOTC_DMA_REG_BULK`, 1). Cave:
/// within noise (the reads miss the cache either way).
pub const DMA_REG_BULK: usize = 68;

/// Descriptor sets are written with an update template per set layout (one
/// array of descriptors in the layout's binding order) instead of a write
/// structure per binding (`SOTC_DESC_TEMPLATES`, 1).
pub const DESC_TEMPLATES: usize = 69;

/// A sampled texture whose descriptor took the guest-memory path before
/// skips the search for render targets and shadows at its address while no
/// image there became GPU-written since (`SOTC_TEX_CACHE`, 1). Cave, 31%
/// clock: ~85% of lookups, frame -2.5% (3 rounds).
pub const TEX_CACHE: usize = 70;

/// With SOTC_PERF: the per-command statistics (lock, phase and binding
/// timers) are collected (`SOTC_PERF_HOT`, 1; 0 leaves only the per-second
/// summaries' other sources). Without SOTC_PERF they are never collected.
pub const PERF_HOT: usize = 71;

/// DMA_DATA of several words into one register (no destination increment:
/// the title's L2 prefetches of shader code) makes only the last write
/// (`SOTC_DMA_REG_LAST`, 1; 0 writes every word).
pub const DMA_REG_LAST: usize = 72;

/// The recorder thread polls this many microseconds for more operations
/// before it sleeps (`SOTC_REC_SPIN_US`, 150; 50 with 8 or fewer logical
/// processors, `thread::apply_cpu_budget`): a CP publishes every few
/// commands, and waking the sleeping recorder costs the CP a system call.
pub const REC_SPIN_US: usize = 73;

/// Mirror bindings stay valid in the binding cache while no part of this
/// many KiB they touch was invalidated (`SOTC_VBIND_PART_KIB`, 64; parts of
/// 64 KiB and up, powers of two). Cave, 31% clock: frame -1.6% against 4096
/// (part-invalidated misses -58% on the graphics queue).
pub const VBIND_PART_KIB: usize = 74;

/// Compute queues (bit n: queue n) that let a graphics CP waiting for the
/// renderer lock go first (`SOTC_YIELD_QUEUES`, 0): for queues whose work is
/// not what the graphics CP waits for (`lock_fair 3` makes every compute
/// queue yield).
pub const YIELD_QUEUES: usize = 75;

/// Semaphore signals hand the count to waiting threads in queue order and
/// wake only those (`SOTC_SEMA_WAKE`, 1); 0 wakes every waiter to race for it
/// (the title's seven job workers wait on one semaphore).
pub const SEMA_WAKE: usize = 76;

/// Pause instructions a contended guest mutex spins before parking
/// (`SOTC_MUTEX_SPINS`, 4000; ~140 cycles each on the laptop's CPU; 400 with 8
/// or fewer logical processors, `thread::apply_cpu_budget`).
pub const MUTEX_SPINS: usize = 77;

/// Pause instructions between clock reads in the helper threads' spin
/// loops (`SOTC_SPIN_PAUSES`, 1): a performance-counter read and its 128-bit
/// division cost more than a pause, also to the core's other hyperthread.
pub const SPIN_PAUSES: usize = 78;

/// The HR-timer thread's last stretch before a deadline (`SOTC_HRT_SPIN`, -1;
/// 0 with 8 or fewer logical processors, `thread::apply_cpu_budget`):
/// 1 spins it (a condvar wait to ~1.5 ms before, then a spin), 0 only
/// sleeps (Windows sleeps wake on a 0.5 ms grid: a 100 us timer fires after
/// ~500 us), -1 spins when the frame rate may exceed the game's 30 fps limit
/// (`equeue::precise_timers`). The title's engine polls with 100 us timers in
/// its waits (~6,000-14,000 per second): late ones held the cave at ~57 fps
/// uncapped on a fast desktop, ~65 with precise ones (LOG: the game's own
/// frame on the desktop); the spin costs ~0.5 core.
pub const HRT_SPIN: usize = 79;

/// The graphics CP thread runs on a physical core alone (`SOTC_GFX_CORE`, -2:
/// chosen, see `thread::dedicate_core`; N: core N; -1: Windows schedules
/// it): on one of the core's logical processors while the process's other
/// threads avoid both (CPU sets). It lost ~10% to busy hyperthread
/// siblings: graphics CP -10 to -12% per frame (LOG: the CPU budget).
pub const GFX_CORE: usize = 80;

/// With `gfx_core`: 1 only prefers that core for the graphics CP thread
/// (ideal processor; it may run elsewhere) while the other threads still
/// avoid it; 0 confines it to the core's first logical processor
/// (`SOTC_GFX_CORE_SOFT`, 1). Confined, it waited 0.6-2.2 s at a time for
/// that one processor -- ready to run, another process's thread on it (the
/// kernel's view in stall reports, `SOTC_STALL_DUMP_MS`): Gaius at ~790 MHz,
/// four in-run rounds of 120 s each (run 20261030-075242), 17 frames over
/// 600 ms confined against 1 preferred, frame median 223 vs 206 ms (-8%).
pub const GFX_CORE_SOFT: usize = 81;

/// Experiment (`SOTC_CS_CORE`, -1): with a dedicated graphics core, the
/// compute CPs (`GPU-acb*`) and the completion thread share another
/// physical core of their own (N: core N; -2: the core after the graphics
/// CP's), the rest avoid both.
pub const CS_CORE: usize = 82;

/// A smaller T# over a padded color render target that the shader only reads
/// with integer texel coordinates samples the target itself instead of a
/// shadow copy (`SOTC_SHADOW_LOAD_VIEW`, 0): the same texels.
pub const SHADOW_LOAD_VIEW: usize = 83;

/// Measurement only (`SOTC_ZERO_GROUPS`, 0): dispatches of the CP queues in
/// this bit mask (bit 0 graphics, 13, 17-19 compute) are recorded with zero
/// workgroups - their GPU work bounded while the CP work stays the same
/// (results then missing: frames and the title's GPU-fed state are wrong);
/// bit 30: only single-workgroup dispatches.
pub const ZERO_GROUPS: usize = 84;

/// Consecutive unwritten write-watch queries after which a 64 KiB block is
/// write-protected instead of queried (`SOTC_ARM_AFTER`, 8; `tune cpu_watch`):
/// lower moves the cost of noticing CPU writes from the CPs' queries to
/// write faults on the title's threads.
pub const ARM_AFTER: usize = 85;

/// A command's ring-space estimate for its buffer bindings comes from its
/// preparation (computed on the prepare thread) instead of a walk over the
/// bindings per command (`SOTC_RING_BYTES_AHEAD`, 1; not with zero-copy).
pub const RING_BYTES_AHEAD: usize = 86;

/// A mirror binding cached in an earlier CPU epoch whose window parts are
/// unchanged has its blocks' CPU-write checks redone in place and is served
/// again when they find nothing (`SOTC_VBIND_RECHECK`, 1), instead of going
/// through the whole fill path.
pub const VBIND_RECHECK: usize = 87;

/// Dispatch hazard tracking keeps each buffer access since the last barrier
/// once (`SOTC_HZ_DEDUPE`, 1): the compute queues bind the same written
/// ranges dispatch after dispatch, and every dispatch was tested against
/// all their copies.
pub const HZ_DEDUPE: usize = 88;

/// Flips no closer than the title's flip rate allows (`SOTC_FRAME_CAP`; -1 =
/// settings.txt `frame_cap`, 1 on, 0 off: development measurements above
/// the game's own rate; 60: the 60 fps limit, the game's time step snapped
/// to 1/60 s - `videoout::frame_cap`).
pub const FRAME_CAP: usize = 89;

/// A draw's attachments are marked GPU-written (stale index, generations,
/// last write) once per rendering scope instead of at every draw
/// (`SOTC_ATTACH_ONCE`, 3): within one scope nothing else changes them
/// (commands that would end the scope; the state-only paths reset it).
/// 1: only once the depth target is marked depth-written, colors at every
/// draw under a read-only one. 2: not the depth target for draws that write
/// only stencil, at every draw.
pub const ATTACH_ONCE: usize = 90;

/// Measurement only (`SOTC_EARLY_EOP`, 0): a batch's end-of-pipe actions
/// with a graphics interrupt (the frame-done event the title waits for
/// before its next submission) are performed once it is submitted and every
/// compute queue is idle, instead of when it completes on the GPU. GPU
/// results still in flight are not protected from the title meanwhile.
pub const EARLY_EOP: usize = 91;

/// The per-frame compute queues (17-19) record into their own context
/// (`SOTC_CS_CTX`, 0; set at start for its full-size rings): its own command
/// buffers and rings, submitted with the graphics queue's batch after its
/// work (merged submissions); one context records at a time - starting one
/// submits the other's open batch; queue 13 joins it while it records.
/// Neutral under the one renderer lock (run 20261016-000756: 10.0 vs 10.2
/// fps); the base for recording the compute queues without that lock.
pub const CS_CTX: usize = 92;

/// The compute queues record with a renderer instance of their own
/// (`SOTC_CS_INST`, 0; set at start): its own batches and submissions, the
/// memory model and image state shared with the graphics queue's; 1 under
/// the graphics renderer's lock (`gpu::render::RENDERER_CS`), 2 on its own
/// lock, which also makes `cs_on_gfx` 3, `cs_images` 1 and `shared_fine` 1
/// the defaults (their own variables still decide). Against one renderer
/// running them inline no area of the sweep route gains clearly (Gaius
/// +15%, Malus -5%; STATUS gap 7, 2026-10-31).
pub const CS_INST: usize = 93;

/// Labels released early (`SOTC_EARLY_RELEASE`, 0): a queue about to wait for
/// a value another queue's queued (not yet committed) writes would produce
/// asks that queue to commit them at its next packet instead of at its own
/// next commit point (`gpu::cp::COMMIT_REQ`). (Only the graphics CP's waits
/// asking, with two renderers: no gain, branch `two-renderer-waits-wip`.)
pub const EARLY_RELEASE: usize = 94;

/// With `cs_inst`: the compute queues record with their own renderer
/// (`SOTC_CS_ROUTE`, 1) or with the graphics queue's (0; for A/B windows).
pub const CS_ROUTE: usize = 95;

/// Read-only ring copies reused by later batches of the same CPU epoch and
/// CP queue, up to this many batches back (`SOTC_UPLOAD_XBATCH`, at most 4;
/// 0: within their batch only, as before). Takes effect only when set at
/// start; the upload ring has 4 segments more than there are batch slots,
/// so a copy's segment is written again only after every batch that may
/// reuse it has completed.
pub const UPLOAD_XBATCH: usize = 96;

/// Write-back overlap checks answered from indexes when nothing can overlap
/// (`SOTC_SCAN_INDEX`, 1): the in-flight batches' write-backs counted per
/// 2 MiB granule (no lock), the open batch's in a bloom filter of 64 KiB
/// blocks; 0: every check scans the lists.
pub const SCAN_INDEX: usize = 97;

/// Sampled textures that took the guest-memory path in the current
/// validation epoch return the same view again while no image at their base
/// and none of the image set changed (`SOTC_TEX_MEMO`, 1; with `tex_cache`);
/// the guest-read checks skip such textures. 2: for the CPU epoch instead,
/// while no GPU write registered since overlaps the texture (the validation
/// epoch moves after every command that writes buffers). 3: as 2, answered
/// without the memory model where no chunk of the texture was written. -1,
/// the default since 2026-11-22: 3 with four recording workers or more, else
/// 1 (`render::tex_memo_mode`: frame replays with four workers on the
/// desktop; mixed with two on the laptop).
pub const TEX_MEMO: usize = 98;

/// The `descriptors by shader` report with `SOTC_PERF=1` too (`SOTC_SHADER_STATS`,
/// 0: only with `SOTC_PERF=2`, whose per-copy hashing inflates the copy paths).
pub const SHADER_STATS: usize = 99;

/// Texture memo entries are checked against their base's generation only
/// (`SOTC_MEMO_BASE`, 1; 0: also the whole image set's, which every image
/// creation and eviction anywhere bumps): a lookup only consults the images
/// at its base, and every change there bumps the base's. (Neutral with
/// `tex_memo 1`, whose entries last one validation epoch: run
/// 20261016-070734, memo hits 24,300 vs 24,400 per second.)
pub const MEMO_BASE: usize = 100;

/// How shaders mark the pages of their buffer stores (`SOTC_PAGE_MARKS`, 3: a
/// word per page set by a plain store, which the write-back's page copy
/// turns into the bitmap - no atomic and no branch of its own: shaders with
/// buffer stores compile ~1.2x as long as without marks; 1: bitmap bits kept
/// per invocation and flushed when a store moves on to another bitmap word
/// and at the end, ~2x; 0: one subgroup-coalesced mark per store, ~3.5x; 2: a
/// plain atomic per lane and store, ~1.5x). Part of the translation key:
/// switching translates again.
pub const PAGE_MARKS: usize = 101;

/// Forwards of GPU writes that only batches in flight made (their device
/// copies, not in guest memory yet) are recorded in the batch prologue,
/// which runs behind those batches, instead of in the batch behind a full
/// barrier (`SOTC_HOIST_FWD`, 1): for read-only and written buffer uploads and
/// mirror copy-ins; forwards of the batch's own writes stay in the batch.
pub const HOIST_FWD: usize = 102;

/// Guest threads of SceKernel priority at or above (numerically at most)
/// this run above normal on the host, as our GPU threads (`SOTC_GUEST_PRIO`,
/// 256; 0: all normal): the title's sound mixer (`sndx_out_thread`) and
/// render submission ask for 256, its job workers for 552, as the PS4
/// schedules them. Applied when a thread starts and to every thread on
/// `tune guest_prio`; an in-run A/B at the 31% clamp measured no difference
/// in underruns or fps (LOG: Playtest of 0.3.1).
pub const GUEST_PRIO: usize = 103;

/// Measurement only: the wet output of NGS2 reverb racks scaled by this many
/// dB (`SOTC_REV_DB`, 0), for comparing reverb levels with a PS4 recording.
pub const REV_DB: usize = 104;

/// Measurement only: with N > 0 the reverb output gain cycles through 0,
/// +12, +18 and +24 dB (on top of `rev_db`), then 0 dB with voice ports 4-7
/// taking port & 3's volume and matrix (as before they had their own), in
/// windows of N seconds of rendered audio, each window's start logged with
/// its frame in the audio dump (`SOTC_REV_AB`, 0).
pub const REV_AB: usize = 105;

/// Measurement only: NGS2 voice routing as before 0.3.3 (`SOTC_NGS2_COMPAT`,
/// 0; bit mask): 1 = a killed sampler voice keeps its patches, 2 = voice
/// ports 4-7 take port & 3's volume and matrix.
pub const NGS2_COMPAT: usize = 106;

/// Pipelines are created by this many worker threads while the CP goes on
/// (`SOTC_PIPE_ASYNC`, -1: the logical processors less 4, 2-8; 0: by the CP
/// when it first needs them; `gpu::pcompile`). Cold boot to the cave and 60 s
/// there, no pipeline or driver cache, ~95% clock: 190 s with 41.7 s in
/// hitches (worst frame 4.2 s) on the CP, 171 s with 18.6 s (1.8 s) with 8
/// workers. Workers start when a pipeline is first queued.
pub const PIPE_ASYNC: usize = 107;

/// The prepare thread starts the compiles of the pipelines a submission's
/// draws and dispatches need that the CP has not made yet, before the CP
/// gets there (`SOTC_PIPE_AHEAD`, 1; with `pipe_async` and `prep_ahead`): a
/// submission's new pipelines compile side by side instead of one after the
/// other as the CP reaches them.
pub const PIPE_AHEAD: usize = 108;

/// The NGS2 mixer computes with flush-to-zero and denormals-are-zero set
/// whatever the calling thread's MXCSR (`SOTC_NGS2_FTZ`, 1; Windows' initial
/// 0x1F80 has neither, `ps4_fpu` sets both): the reverbs' and filters'
/// decaying tails reach subnormal values, which the CPU handles ~100 times
/// slower (values below 1e-38: no audible difference). The thread's MXCSR is
/// restored when the call returns.
pub const NGS2_FTZ: usize = 109;

/// Guest threads start with the PS4's floating-point state: MXCSR 0x9FC0
/// (exceptions masked, flush-to-zero, denormals-are-zero) and x87 control
/// word 0x037F, the default environment of the title's own libc
/// (`__fe_dfl_env` in libc.prx), where Windows starts threads with 0x1F80
/// (denormals kept, and ~100 times slower) and 0x027F (`SOTC_PS4_FPU`, 1).
pub const PS4_FPU: usize = 110;

/// The NGS2 mixer skips what silence passes through unchanged
/// (`SOTC_NGS2_IDLE`, 1): the mixing of silent voice outputs, a submixer's
/// filters on silent input while they have no state left (silence out, bit
/// for bit), and reverbs and delays on silent input once their state has
/// died away under -180 dB (it is then cleared).
pub const NGS2_IDLE: usize = 111;

/// The pipeline manifest (`gpu::manifest`, `SOTC_PIPE_MANIFEST`, 1): the
/// session's translations and pipelines are recorded beside the pipeline
/// cache, and earlier sessions' are compiled again at the start, behind the
/// session's own compiles - after an update that changes the translator,
/// places the player has been do not stall on first sight again. Read at
/// start.
pub const PIPE_MANIFEST: usize = 112;

/// Draws whose graphics pipeline is still compiling (`SOTC_NEW_SHADERS`, -1:
/// settings.txt `new_shaders`; 0 wait for it, 1 leave the draw out of the
/// frame - not draws that write buffers or are counted by an occlusion
/// query, whose results the game reads; `render::skip_compiling`).
pub const NEW_SHADERS: usize = 113;

/// The NGS2 mixer's lanes in vector form (`SOTC_NGS2_VEC`, 1): the matrix
/// and direct mixes over all eight lanes with a mask, a voice's filter
/// bands in one pass (0: the lane loops and band-by-band passes before;
/// the same output bit for bit).
pub const NGS2_VEC: usize = 114;

/// The NGS2 mixer's helper thread (`SOTC_NGS2_THREADS`, 1): with 8 or more
/// sampler voices playing, a second thread renders every other one
/// (decoding, envelope, filters, peak) while the rendering thread does the
/// rest; the routing stays in the voices' order (the same mix bit for bit).
pub const NGS2_THREADS: usize = 115;

/// A draw finds its known graphics pipeline with one lookup of its key
/// (`SOTC_PIPE_LOOKUP1`, 1; 0: the checks for a new pipeline first, four
/// hashes of the key per draw).
pub const PIPE_LOOKUP1: usize = 116;

/// Shader preparation's vector pool: each thread keeps a stash and trades
/// with the shared pool a batch at a time (`SOTC_POOL_LOCAL`, 1; 0: the
/// shared pool's lock for every vector).
pub const POOL_LOCAL: usize = 117;

/// Dry preparation logs the words it reads (contiguous reads merged) and
/// the graphics CP compares guest memory with them (`SOTC_DRY_WORDS`, 1; 0:
/// a hash of each read, hashed again to compare).
pub const DRY_WORDS: usize = 118;

/// Vectors of each kind the shared pool of shader preparation keeps
/// (`SOTC_POOL_CAP`, 8192; more are freed).
pub const POOL_CAP: usize = 119;

/// Upload-ring writes (scalar data, guest copies) with non-temporal stores
/// around the caches (`SOTC_STREAM_COPIES`, 0; measured alike at the 31%
/// clamp, full clock not measured yet).
pub const STREAM_COPIES: usize = 120;

/// A draw with the previous draw's context registers (`Regs::ctx_gen`)
/// reuses its render targets' lookup without reading their registers and
/// its dynamic state without computing it (`SOTC_SAME_STATE`, 1).
pub const SAME_STATE: usize = 121;

/// Registered GPU writes stamp the whole 64 KiB blocks they cover once each
/// instead of each page (`SOTC_BLOCK_STAMPS`, 1).
pub const BLOCK_STAMPS: usize = 122;

/// Mirror binding cache hits check the window's generation before its
/// parts' and enter a binding in the batch's mirror-use set once
/// (`SOTC_VBIND_FAST`, 1).
pub const VBIND_FAST: usize = 123;

/// Overlap checks against the batch's write-backs from their merged ranges
/// instead of a bloom filter that fills up (`SOTC_WB_RANGES`, 1).
pub const WB_RANGES: usize = 124;

/// GPU buffer writes over ranges where no image or metadata surface was
/// found skip those lookups while the image indexes are unchanged
/// (`SOTC_SURFACE_MEMO`, 1).
pub const SURFACE_MEMO: usize = 125;

/// The texture upload estimate asks the texture memo first, and the guest-read
/// checks take its entries (`SOTC_TEX_MEMO_FIRST`, 1).
pub const TEX_MEMO_FIRST: usize = 126;

/// NGS2 click guards (`SOTC_NGS2_FADES`, 3): bit 0, sampler voices fade in
/// over 64 samples at PLAY and a voice stopped or killed while playing ends
/// with its next 64 samples faded out; bit 1, changes of a port's levels
/// (volume x matrix) ramp across the next grain.
pub const NGS2_FADES: usize = 127;

/// NGS2 reverb racks (`SOTC_NGS2_REV8`, 3): bit 0, a late reverb of its own
/// in every output channel but the LFE (else FL and FR only); bit 1, the
/// input as the non-LFE channels' sum / sqrt(2 x their number) (else the
/// mean of all channels).
pub const NGS2_REV8: usize = 128;

/// With `gfx_core`: our GPU threads on the other cores of the graphics CP's
/// last-level cache (a CCD of a Ryzen with two), every other thread - the
/// title's - on the other caches' cores (`SOTC_CCD_SPLIT`, -1: when each side
/// has at least 8 logical processors; 1: whenever there are two caches; 0:
/// off; `thread::dedicate_core`). Ryzen 9 5900X, First Antenna walking: +6
/// to +11% uncapped, +13% at the 60 limit, the title's own frame +23%.
pub const CCD_SPLIT: usize = 129;

/// A batch slot is reused once the GPU has finished its batch, without
/// waiting for the completion thread to write that batch back: the batch
/// keeps its fence and timestamps, the slot takes others; the host-ring
/// segment waits for the write-backs of its previous batch
/// (`SOTC_SLOT_FENCE`, 1; 0: the slot waits for the completion thread).
/// First Antenna standing, 5 rounds (run 20261019-200652): 55.7 vs 53.3 fps,
/// the graphics CP 13.1 vs 14.0 ms of CPU per frame (it waited for the
/// completion thread 27-37 ms per second, the renderer lock held).
pub const SLOT_FENCE: usize = 130;

/// A lazy write-back's readback (lazywb.rs) copies the GPU's data in with
/// every other guest thread suspended, from the moment its pages turn
/// accessible: a title thread writing there meanwhile would have its write
/// buried under the copy (`SOTC_LAZY_HOLD`, 1; 0: no hold - the pages turn
/// accessible right before the copy).
pub const LAZY_HOLD: usize = 131;

/// Volume textures in the 1D-thick tile mode are detiled on the GPU from the
/// VRAM mirror, where the compute shaders that write them left their data
/// (`render::gpu_volume_validate`; `SOTC_GPU_VOLUMES`, 1; 0: the CPU reads and
/// detiles them, the GPU's writes read back first).
pub const GPU_VOLUMES: usize = 132;

/// Lazy write-backs (lazywb.rs): ranges of this many KiB or more go lazy
/// after one untouched eager write-back instead of four (`lazywb::lazy_after`;
/// `SOTC_LAZY_BIG_KIB`, 0 = four for every range). Measured with 4096 in First
/// Antenna (LOG: First Antenna's bursts): a streaming event's burst 3 frames
/// of up to 75 ms instead of 5 of up to 83 (one event each), but 60 MiB more
/// lazy readbacks - pieces of the light volumes written later read back the
/// whole range first. Off.
pub const LAZY_BIG_KIB: usize = 133;

/// Images take ranges of 64 MiB device allocations instead of one
/// allocation each (`gpu::suballoc`; `SOTC_IMAGE_BLOCKS`, 1). Drivers cap the
/// allocations alive at once (AMD's on Windows at 4,096).
pub const IMAGE_BLOCKS: usize = 134;

/// Lookups and copies share the guest mappings' lock (`mem::MEM`, a
/// reader/writer lock; `SOTC_MEM_SHARED`, 1); 0 takes it alone as the mutex it
/// was (A/B).
pub const MEM_SHARED: usize = 135;

/// Write-watch queries leave out 64 KiB blocks the lazy write-back keeps
/// inaccessible once they were queried after it began to (`SOTC_LAZY_SKIP`;
/// `writes::WriteTracker::lazy_ok`): no CPU write reaches them unfaulted.
pub const LAZY_SKIP: usize = 136;

/// Ring allocations fetch the next lines for writing (`SOTC_RING_PREFETCH`, 1;
/// `resources::Ring::alloc`).
pub const RING_PREFETCH: usize = 137;

/// Segments of the graphics upload ring, 6..64 (`SOTC_RING_SEGS_TUNE`, 0: as
/// set at start - 10, `SOTC_RING_SEGS`); changed at the next batch, once every
/// batch has been written back. For A/B windows.
pub const RING_SEGS: usize = 138;

/// The engine's copy kernel over at most this many bytes is done in guest
/// memory by the CPU when no GPU work is pending on either range
/// (`SOTC_CPU_COPY_MAX`, 0: always a dispatch; `Renderer::cpu_copy`). Off:
/// in the Trico battle ~5,000 copies a second skipped their dispatch, but
/// the graphics CP took 2-3% more time per frame (10 paired rounds; the
/// copied pages filled into the mirror again for their readers).
pub const CPU_COPY_MAX: usize = 139;

/// Raw mouse motion goes into the game camera's pending turn as it arrives
/// (`SOTC_MOUSE_DIRECT`, 1; 0: at the game's pad reads, one a frame, as
/// before - for A/Bs; `input::mouse_motion`).
pub const MOUSE_DIRECT: usize = 140;

/// MEASUREMENT ONLY, unsafe: while on, cold blocks whose last arming was
/// refused (lazy write-back ranges overlap) are left out of write-watch
/// queries as armed blocks are, but nothing faults on a write there: CPU
/// writes are missed (`SOTC_WW_PRETEND`, 0; the upper bound of arming them,
/// writes.rs `Watch::refused`). 2: every block left out (in replayed frames:
/// what the queries cost).
pub const WW_PRETEND: usize = 141;

/// Segments of the graphics queue's device ring, SLOTS..its size (render.rs
/// `dring_segs`; `SOTC_DRING_SEGS_TUNE`, 0: as set at start -
/// `SOTC_DRING_SEGS`, else 12 with 8 GiB of video memory or more, 6 below);
/// changed at the next batch once every batch is written back.
pub const DRING_SEGS: usize = 142;

/// Slow mirror fills (1 ms or more) still to be logged with their phase
/// times (`shader_stats`; `SOTC_FILL_LOG`, 100; set again for a window).
pub const FILL_LOG: usize = 143;

/// Pending GPU writes of up to 2 pages are kept in a map by page rather
/// than the B-tree of page ranges (`SOTC_PAGE_SEQS_SMALL`, 1; render.rs
/// `PageSeqs`).
pub const PAGE_SEQS_SMALL: usize = 144;

/// Taking a prepared result, the CP prefetches the next one's data and the
/// guest words its validation compares (`SOTC_PREFETCH_NEXT`, 1; prepahead.rs):
/// made on the prepare thread's core, they were cold here. Trico battle, two
/// runs of 12 rotated rounds: fps +3.0% / +1.8%, graphics-CP CPU per frame
/// -2.8% / -4.8%.
pub const PREFETCH_NEXT: usize = 145;

/// The graphics CP runs the compute queues itself (`SOTC_CS_ON_GFX`, 1;
/// gpu/mod.rs `service_compute`): 1 between its packets and while it waits
/// for a label, 2 only while it waits, 0 their own threads; so their work and
/// the graphics CP's take no turns on the renderer lock across threads. A
/// compute queue's own thread steps in when the graphics CP has not looked
/// for `cs_defer_us` (blocked in a GPU wait) and while it is idle. Rotated
/// in one boot each, uncapped, 1 vs 0: First Antenna +7.6%, Second Flight
/// +4.8%, the Trico battle +1.7% (2: +1.6%). 3: a compute service thread of
/// its own runs them all in turn (`GPU-cservice`; with `SOTC_CS_INST=2` and
/// `cs_route`, on the compute queues' renderer while the graphics CP records
/// on its own -- two threads recording).
pub const CS_ON_GFX: usize = 146;

/// How long (us) a compute queue's thread leaves its work to the graphics CP
/// (`cs_on_gfx`; `SOTC_CS_DEFER_US`, 8000 since 2026-10-30, 2000 before).
/// Stepping in sooner mostly made the graphics CP park on the renderer lock
/// behind its dispatches (~6.6% of the graphics thread in a Shrine profile,
/// run 20261026-220608); in-run A/Bs at the same clock (runs 20261026-222146,
/// -225533): 2000 against 300 4-8% shorter frames in every round at Gaius
/// and 7-13% in three of four in the Shrine; 8000 against 2000 0-6% in the
/// Shrine, mixed at Gaius. With the day's followers (runs 20261029-225647,
/// -231319): 8000 against 2000 better in six of eight rounds (the Shrine at
/// ~786 MHz -12.4, -2.5, -11.3, -4.5, +3.1, +1.4%; Gaius at 2.0 GHz -0.9,
/// -0.8%); 32000 against 8000 -1.1, -1.4, -2.9% in the Shrine, -0.5, +3.5% at
/// Gaius.
pub const CS_DEFER_US: usize = 147;

/// Command buffers are snapshotted at the title's submission and executed
/// from the snapshot (1), or read live (`SOTC_PM4_CAPTURE`, 0; gpu/mod.rs
/// `pm4_capture`). The snapshot ran on the title's thread between its
/// submission and the graphics CP taking it up (~2.3 MB, ~0.65 ms a frame in
/// the Trico battle). SOTC_PM4_CHECK runs found another port never changing a
/// submitted buffer before its execution; by its end only labels inside
/// them differ (0 -> 1: the command processor's own writes into data areas,
/// which it never reads as commands). Live, the graphics CP takes up the
/// next frame 0.34 ms after the previous one instead of 1.05: the battle
/// +2.4%, First Antenna +8.2% (in-boot A/Bs, uncapped).
pub const PM4_CAPTURE: usize = 148;

/// Diagnostics: logs the next this many bulk write-watch rounds (`ww round:`
/// lines: runs, the blocks they span, kernel calls, pages queried and found
/// written, microseconds), then 0 again (`SOTC_WW_ROUND_LOG`, 0).
pub const WW_ROUND_LOG: usize = 149;

/// Linear images up to this many KiB that shaders store to are written back
/// to guest memory after the command, for the title's CPU reads
/// (`SOTC_READBACK_KIB`, 256; 0 = never: render.rs `note_readback`).
pub const READBACK_KIB: usize = 150;

/// Pixel shaders get barycentrics (I/J input VGPRs, per-vertex attribute
/// reads) where the device supports them (`SOTC_BARYCENTRIC`, 1; 0 = I/J
/// zero and v_interp_mov_f32 read the interpolated value, as before).
pub const BARYCENTRIC: usize = 151;

/// Pixel shader POS_W_FLOAT inputs hold the clip-space w (`SOTC_POS_W_CLIP`,
/// 1; 0 = FragCoord.w = 1/w, the behaviour before).
pub const POS_W_CLIP: usize = 152;

/// Single-wave compute workgroups that share data between lanes run in wave
/// mode (workgroup-uniform branches, barriers around LDS and lane exchanges;
/// `SOTC_WAVE_MODE`, 0 = off: every lane an independent invocation; 1 = only
/// programs without loops or s_barrier, which cannot stall; 2 = all). Default
/// 1: with all of them three runs lost the device or stalled the GPU for
/// 10 s (20261011-104447, -110038, -112512; the stalled frame ran looping
/// programs in wave mode). The AO pass needs it (all-zero AO otherwise).
pub const WAVE_MODE: usize = 153;

/// Contended guest mutexes spin this many pause instructions
/// (`SOTC_MUTEX_SPINS`, 4000), then yield the host thread up to
/// `SOTC_MUTEX_YIELDS` times (0), then park. The title's job workers poll
/// one queue lock: on the throttled host their spinning held every core.
pub const MUTEX_YIELDS: usize = 154;

/// Debugging: depth tests with compare EQUAL use this GCN compare function
/// instead (`SOTC_DEPTH_EQUAL`, 0 = keep EQUAL; e.g. 6 = GEQUAL for the
/// title's reversed depth), to see what a pass drawn against its depth
/// prepass would render if the depths matched exactly.
pub const DEPTH_EQUAL: usize = 155;

/// Compute workgroups within one host subgroup keep compare masks read as
/// data as subgroup ballots (`SOTC_WAVE_BALLOT`, 1; see
/// `gcn::translate::Spec::wave_ballot`).
pub const WAVE_BALLOT: usize = 156;

/// Debugging: indirect draws whose arguments have indices but 0 instances
/// (GPU-culled) draw one instance (`SOTC_INDIRECT_FORCE`, 0 = off).
pub const INDIRECT_FORCE: usize = 157;

/// Debugging: filtering of depth-compare samplers (`SOTC_CMP_FILTER`, 0 = as
/// the S# says, 1 = nearest, 2 = linear), to A/B shadow-map filtering.
pub const CMP_FILTER: usize = 158;

/// Pending GPU writes forwarded into an upload are copied as the disjoint
/// pieces the newest writes leave, after one barrier (`render::newest_pieces`,
/// 1), instead of each region after its own barrier (`SOTC_FWD_PIECES`, 0;
/// A/B).
pub const FWD_PIECES: usize = 159;

/// Draws that cannot write depth or stencil leave their depth target's
/// sampled copies valid, and stencil-only writes its depth copies
/// (`render::depth_stencil_writes`, `depth_aspect_writes`; 1); 0 counts every
/// draw with a depth target as a write of both (`SOTC_DEPTH_RO`; A/B).
pub const DEPTH_RO: usize = 160;

/// Render targets made stale by buffer stores are all reloaded when their
/// address is sampled, including variants a larger compatible image
/// supersedes (`SOTC_RELOAD_ALL`, 0: only those bindings can use; A/B).
pub const RELOAD_ALL: usize = 161;


/// Compute programs whose only lane-mask instruction is `v_mbcnt` of an
/// all-ones mask (the lane index) may run in wave mode (`SOTC_WAVE_MBCNT`,
/// 1; 0: they stay per-lane, as before -- the temporal resolve's LDS race).
pub const WAVE_MBCNT: usize = 162;

/// Branchy shaders as SPIR-V selections and loops where they can be
/// structured, registers as one variable each in those and straight-line
/// shaders (`SOTC_STRUCTURED`, 1; 0: the loop + switch dispatcher and
/// register-file arrays for every shader, as before; see `Spec::structured`).
pub const STRUCTURED: usize = 163;

/// Lockstep LDS barriers in compute shaders outside wave mode with structured
/// control flow (`SOTC_LDS_LOCKSTEP`, 1; 0: none, as before; see
/// `Spec::lds_lockstep`).
pub const LDS_LOCKSTEP: usize = 164;

/// One-wave compute programs that rely on their wave's lockstep for LDS
/// inside control flow run in wave mode, loops included (`SOTC_WAVE_LOOPS`,
/// 1; see `Spec::wave_loops`; affects shaders translated afterwards).
pub const WAVE_LOOPS: usize = 165;

/// Texture LOD statistics for the title's streaming (`gpu::lod_stats`):
/// GET_LOD_STATS writes the counter banks of the T#s bound since the last
/// report (`SOTC_LOD_STATS`, 1; 0 leaves the title's buffer untouched, as
/// before: streamed textures then stay at their base mips).
pub const LOD_STATS: usize = 166;

/// The finest mip a sampled bank reports (`SOTC_LOD_LEVEL`, 2: 512x512 for
/// the 2048x2048 textures; 0 asks for full resolution everywhere).
pub const LOD_LEVEL: usize = 167;

/// Programs with subgroup operations declare MaximallyReconvergesKHR when
/// the device has maximal reconvergence (`SOTC_RECONVERGE`, 1; see
/// `gcn::translate::Spec::max_reconverge`; affects programs translated
/// afterwards).
pub const RECONVERGE: usize = 168;

/// Pixel shaders with side effects (stores) run after the depth/stencil
/// test when DB_SHADER_CONTROL asks for early Z (`SOTC_EARLY_Z`, 1; see
/// `gcn::translate::Spec::early_tests`; affects shaders translated
/// afterwards).
pub const EARLY_Z: usize = 169;

/// Register reads reuse the value a block last loaded or stored, bitcasts
/// are made once per block (`SOTC_REG_CACHE`, 1; `gcn::translate::Spec::
/// reg_cache`; part of the translation key: switching it retranslates).
pub const REG_CACHE: usize = 170;

/// Draws' and dispatches' ring-space estimates follow the binding policy:
/// read-only bindings the VRAM mirrors serve take none, written mirror
/// bindings their write-back copy (`render::binding_ring_bytes`;
/// `SOTC_RING_EST`, 1; 0 counts every binding whole).
pub const RING_EST: usize = 171;

/// Guest fibers run on stacks of their own, reserved like Windows fibers'
/// (the title's size plus 1 MiB, committed as they grow) instead of the
/// title's contexts: our HLE functions and the exception dispatch for page
/// faults (lazy write-backs, watched blocks) run on the fiber's stack, and
/// the title's 16 KiB job fibers overflowed (`SOTC_FIBER_STACKS`, 1; read
/// at a fiber's first run; fiber.rs).
pub const FIBER_STACKS: usize = 172;

/// CPU-sourced textures (and shadow copies) unused for `EVICT_AGE` frames
/// at the VRAM pressure level are evicted (`SOTC_EVICT_IMAGES`, 1; render.rs
/// `housekeeping`; control `evict [age]` forces a pass). Another port made it
/// opt-in after evicted textures came back black on its title screen (cause
/// not found there); in SotC two forced passes of all 1,068 evictable images
/// and three area changes with eviction on rendered right, and Valus's arena
/// held 5.2 GB of VRAM instead of 7.2 (run 20261024-151625).
pub const EVICT_IMAGES: usize = 173;

/// Shader preparations and the CP's other record-time reads (engine
/// copy/fill parameters, tessellation index data: `guard_bytes`) wait for
/// pending GPU writes only where one overlaps the bytes they read, not the
/// whole 4 KiB page (`SOTC_GUARD_EXACT`, 1; render.rs `guard_read_ranges`;
/// 0: by page; 2: shader preparations only, the other reads by page, as
/// before 2026-10-25 -- for A/B).
pub const GUARD_EXACT: usize = 174;

/// Cold-block arming splits a run the OS refuses whole into the parts it
/// can arm (`SOTC_ARM_SPLIT`, 0; writes.rs `arm_parts`; 0: the run is
/// refused whole and its blocks count from zero again). Off: in Valus's arena
/// the refused blocks were unmapped memory in the bulk rounds' gaps, single
/// blocks refused as well; splitting only multiplied the attempts (runs
/// 20261024-170652, -171822).
pub const ARM_SPLIT: usize = 175;

/// Shaders read their data-only scalar loads themselves (`analysis::
/// analyze_ex`; `SOTC_GPU_SLOADS`, 0): 0 never - the CPU reads them when the
/// command is prepared, waiting for pending GPU writes there -, 1 programs
/// whose preparation waited for such a write (`shaders::note_gpu_loads`), 2
/// every program. Off: in Valus's arena it ended the waits for the view
/// matrix a compute shader writes each frame, but most waits left read
/// texture descriptors that shader writes there too (`s_load_dwordx8` +0xa60
/// as an `image_load_mip` T#), which the CPU must have; frame times the same
/// within noise (A/B in one run, 20261024-175725).
pub const GPU_SLOADS: usize = 176;

/// The prepare thread's dry run prepares indirect draws whose arguments the
/// graphics CP reads itself, from the arguments in memory at that time
/// (`SOTC_PREP_INDIRECT`, 1; `prepahead`): 0 skips them as before
/// 2026-10-24, when they were ~5,000 a second of the graphics CP's own
/// preparations in gameplay.
pub const PREP_INDIRECT: usize = 177;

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
pub const JOB_IDLE: usize = 178;

/// SOTC's pattern copy kernel over at most this many bytes, when it amounts
/// to a plain copy, is done in guest memory by the CPU as `cpu_copy_max`
/// copies are (`SOTC_CPU_PATTERN_MAX`, 4096; 0: off;
/// `Renderer::cpu_pattern_copy`): SetViewParams copies the view parameters
/// (matrices, texture descriptors; 2,816 bytes) that the next commands'
/// shader preparations read, which otherwise wait for the GPU each time.
/// With `cpu_copy_min` 1024 (the small copies stay on the GPU), A/B in the
/// Shrine (run 20261025-145456, >= 1.5 GHz): the CP's waits for GPU writes
/// 13.4 vs 22.7 ms a frame, frame median 164.2 vs 182.2 ms.
pub const CPU_PATTERN_MAX: usize = 179;

/// A draw that is the next command after a draw with the same shaders, set
/// layout, context registers and resources, in the same batch and epochs,
/// takes that draw's resolved bindings: only its SGPR data is written anew
/// (`SOTC_BIND_MEMO`, 1; `Renderer::bind_memo_hit`). Not for draws writing
/// buffers, storage images or binding render targets (sampled or overlapping
/// a bound range); a write to a bound range drops the memo.
pub const BIND_MEMO: usize = 180;
/// `bind_memo`: kept only for draws whose bindings took at least this many
/// nanoseconds to resolve (`SOTC_BIND_MEMO_MIN_NS`, 0): cheap ones gain less
/// than keeping the memo costs.
pub const BIND_MEMO_MIN_NS: usize = 181;

/// `PageSeqs::get` (the read guard's pending-write lookup by page) answers
/// from a direct-mapped cache of earlier lookups, kept current by inserts
/// and reset when batches are numbered or forgotten (`SOTC_PAGE_CACHE`, 1;
/// 2: the maps answer and cached answers are compared, SOTC_PERF counting
/// the differing ones).
pub const PAGE_CACHE: usize = 182;

/// Every shader translation salted (`Spec::salt`, debug): new modules the
/// driver and the pipeline cache have never seen -- compiles as on a first
/// run. At run time (`tune salt <n>`) each new value makes the pipelines in
/// view new again: cold-compile A/Bs within one run (`SOTC_SPIRV_SALT`, 0:
/// none).
pub const SALT: usize = 183;

/// The persistent pipeline cache's size limit in MiB: a larger file is not
/// loaded and a new cache starts (`SOTC_PIPE_CACHE_MAX_MIB`, 384; 0: no
/// limit). The driver's cache only grows -- every translator change and
/// every salted run adds pipelines nobody uses again -- and it is loaded
/// whole and written whole at each save; the pipeline manifest compiles the
/// last session's pipelines into the new one.
pub const PIPE_CACHE_MAX_MIB: usize = 184;

/// Compiles a frame waits for go first: compute pipelines, and graphics
/// pipelines unless their draws are left out while they compile (`new_shaders`
/// skip) -- those otherwise held the compute compiles back -- and a thread
/// about to wait for a compile no worker has started runs it itself
/// (`SOTC_COMPILE_PRIO`, 1; 0: one queue in the order of queueing).
pub const COMPILE_PRIO: usize = 185;

/// Compile workers beyond `pipe_async`'s that take compiles only while a
/// frame waits for one (the title's threads then wait for that frame: their
/// cores are free): -1 (default) up to the logical processors less 1, else
/// this many (`SOTC_PIPE_BURST`; 0: none).
pub const PIPE_BURST: usize = 186;

/// Engine copies done by the CPU (`cpu_copy_max`, `cpu_pattern_max`) stay on
/// the GPU when any cached image's guest range is on the destination's pages
/// (`SOTC_COPY_ANY_IMAGE` 1), not only images with GPU-produced contents (0).
pub const COPY_ANY_IMAGE: usize = 187;

/// Engine copies smaller than this many bytes stay on the GPU even with
/// `cpu_copy_max`/`cpu_pattern_max` (`SOTC_CPU_COPY_MIN`, 1024): the ~1,400
/// small copies a second cost more on the CPU (each invalidates its bound
/// copies) than the waits they spare (all copies: 12.4 ms of waits a frame,
/// median 167.2 ms, vs 13.4 ms and 164.2 ms with only these).
pub const CPU_COPY_MIN: usize = 188;

/// Translations keep their SPIR-V packed (`spvpack`, `shaders::Spirv`):
/// unpacked for each shader module made from it (`SOTC_SPIRV_PACK`, 1; 0:
/// plain words). A session holds thousands -- the pipeline manifest's
/// replays of earlier sessions' pipelines among them: 8,391 translations,
/// 544 MiB of plain SPIR-V in one.
pub const SPIRV_PACK: usize = 189;

/// Shader translations persist across sessions of one build in
/// `translation-cache.bin` beside the pipeline cache (`gpu::tcache`;
/// `SOTC_TRANS_CACHE`, 1; 0: neither loaded nor written).
pub const TRANS_CACHE: usize = 190;

/// Write-watch queries and cold-block arming leave out 64 KiB blocks no
/// committed guest mapping covers (`SOTC_WW_UNMAPPED`, 1; 0: queried as
/// before): validation ranges reaching into unmapped memory had them queried
/// every CPU epoch and their arming refused ~20,000 times a second in the
/// Shrine (run 20261025-200125).
pub const WW_UNMAPPED: usize = 191;

/// Batches the graphics context keeps in flight before the CP waits for the
/// oldest (`SOTC_SLOTS`, 6; 2..16; render.rs `rotate_ctx`): a change takes
/// effect at the next batch once every submitted one completed, with the
/// rings divided into enough segments (the host ring at least that many
/// plus `upload_xbatch`'s 4, the device ring at least that many). 6 vs 12
/// in the Shrine, 4 rounds of 60 s at ~2.87 GHz with lazy carving on (run
/// 20261026-104953): frame median 88.2 vs 89.2 ms -- slot waits 6.6 vs 4.0
/// ms a flip, but CP sync waits 0.8 vs 3.4.
pub const SLOTS: usize = 192;

/// Wave-mode first-lane reads of values every lane holds take each
/// invocation's own value instead of the lane-exchange scratch and its
/// workgroup barrier (`SOTC_UNIFORM_LANES`, 1; gcn `translate::uniform`;
/// part of the translation key).
pub const UNIFORM_LANES: usize = 193;

/// A prepared result is validated with a mapping check of every guest read
/// even while the mappings are as when it was prepared (`SOTC_DRY_MAP_CHECK`,
/// 0: those checks skipped; A/B only).
pub const DRY_MAP_CHECK: usize = 194;

/// The prepare thread may run a graphics submission as soon as the title
/// submits it, ahead of the graphics CP (`SOTC_PREP_EARLY`, 0: once the CP
/// begins it; read at submission, `prepahead::submit`). Measured worse: the
/// title rewrites the data of queued submissions before the CP reaches
/// them, so most early results failed validation (8,641 a second vs 130)
/// and the CP prepared them itself -- the Shrine 370.7 vs 346.6 ms, run
/// 20261026-031254.
pub const PREP_EARLY: usize = 195;

/// Diagnostics: the next N prepared results that fail validation with their
/// shader code unchanged are classified by what wrote their first changed
/// word since the preparation (`SOTC_STALE_DIAG`, 0; logged as `stale_diag`;
/// `render::classify_stale`).
pub const STALE_DIAG: usize = 196;

/// Diagnostics: the next N graphics submissions' timeline in the log -- the
/// graphics CP's wait for each, its queue time and processing, the queue
/// behind it (`SOTC_SUB_TRACE`, 0; `sub_trace:` lines).
pub const SUB_TRACE: usize = 197;

/// A touch by one of our own threads of one 64 KiB block of a larger lazily
/// written-back range (`lazywb`) reads back and frees that block alone and
/// writes it back eagerly from then on, the rest staying lazy
/// (`SOTC_LAZY_CARVE`, 1; up to `lazywb::HOT_MAX` blocks a range, then the
/// whole range as before; scans from the range's start, the title's own
/// threads: the whole range). Our own threads' reads of a few words (shader
/// preparation's descriptor loads, ring copies of GPU-written data)
/// otherwise kept whole multi-MiB ranges eager:
/// ~15 MB of write-backs a frame in the Shrine, 8.6 MB of them between the
/// title's first submissions after a flip and the labels it waits for. 0:
/// no new carves (set at start for the old behaviour).
pub const LAZY_CARVE: usize = 198;

/// Uploads of guest data a lazy write-back holds -- its newest copy in a
/// mirror window, guest memory stale and inaccessible -- are copied from the
/// window on the GPU (`lazywb::source`), not read from guest memory, where
/// the ring copier's or the BAR ring's read faults and brings the whole range
/// back, eager after four such touches (`SOTC_LAZY_SOURCE`, 1); mirror
/// copy-ins also leave out pages a lazy range holds in the window being
/// filled, or copy them from the window holding them. The Shrine (runs
/// 20261026-120835 on, -121852 off): 47,708 uploads (9 MiB) served so in a
/// session, write-backs 11.0 vs 10.5 MB a frame -- the same ranges stayed
/// eager: the descriptor table shader preparation reads all over and a
/// texture the texture cache hashes.
pub const LAZY_SOURCE: usize = 199;

/// Cold blocks inside ranges the lazy write-back tracks may be armed while
/// none of those ranges keeps pages inaccessible (`SOTC_ARM_TRACKED`, 1; 0:
/// never inside a tracked range, as before; `lazywb::without_ranges`).
pub const ARM_TRACKED: usize = 200;

/// The command processor's synchronization statistics (`cp::note_sync`, the
/// wait times in `QUEUE_WAIT_REG_NS`) time with the time-stamp counter
/// (`SOTC_CP_TSC`, 1; 0: `Instant`, as before). `Instant::now` -- the
/// performance counter and its conversion -- at those sites was ~2% of the
/// graphics thread in the Shrine (run 20261026-150948).
pub const CP_TSC: usize = 201;

/// Uploads look up lazily held data (`lazywb::source`) in an index of their
/// own instead of under the lazy write-back's lock, which a readback holds
/// while it waits for the GPU (`SOTC_LAZY_INDEX`, 1; 0: under that lock, as
/// before).
pub const LAZY_INDEX: usize = 202;

/// 8-bit surfaces of one slice (whole-dword widths) are validated and
/// uploaded on the GPU like 32-bit ones (`render::gpu_gather8`; `SOTC_GATHER8`,
/// 1; 0: hashed and uploaded on the CPU, as before).
pub const GATHER8: usize = 203;

/// The write tracker stamps its 64 KiB block queries with the title's
/// submission clock (`gpu::SUBMIT_CLOCK`) instead of the CP's CPU
/// epochs: a block queried for one submission serves the later ones the
/// title had already submitted then; validations need queries from the
/// newest tick whose epoch has begun (both queue classes: what textures and
/// mirror windows stamped with the CPU epoch claim), and a wait met by a
/// label value the title's CPU wrote begins a new epoch (`SOTC_WW_CLOCK`,
/// 1; 0: CPU epochs per queue class, as before -- a check under the older
/// class's epoch could stamp a window or texture with the newer one).
pub const WW_CLOCK: usize = 204;

/// A compute queue's own thread looks whether the graphics CP is back
/// (`cs_on_gfx`, `cs_defer_us`) every this many packets (`SOTC_CS_STOP_EVERY`,
/// 16): each dispatch takes the renderer lock, and the graphics CP back from a
/// long command parks behind every one it still records. 1 against 16 in one
/// run at ~780 MHz (20261026-234109, 4 rounds of 40 s): the Shrine 359.5 vs
/// 377.2 ms frame median, Gaius 244.4 vs 232.9 -- no net gain.
pub const CS_STOP_EVERY: usize = 205;

/// Mirror copy-ins forward GPU-written data from batches older than
/// `forward_oldest` while their device-ring copies are intact -- every later
/// user of the segment allocated below them so far; the open batch then
/// allocates past them (`render::dev_copy_intact`; `SOTC_LATE_FWD`, 1; 0:
/// such copy-ins wait for those batches' write-backs, as before). Gaius's
/// fight start, ~780 MHz: without, 150-260 waits of ~16 ms within 60-90 s
/// (runs 20261027-001326, -003213); with, ~250 late forwards and no wait
/// (-015705).
pub const LATE_FWD: usize = 206;

/// An array texture uploaded before and written since in some of its layers
/// is uploaded again in those layers alone, without hashing it whole
/// (`render::written_layers`; `SOTC_TEX_LAYERS`, 1; 0: the whole texture is
/// hashed and uploaded). SotC streams its 85 MiB 1024x1024x64 BC3 array a
/// layer at a time: each whole upload read and detiled it on the graphics
/// thread, 80-740 ms, 2-4 times a second in loads (run 20261027-123158).
pub const TEX_LAYERS: usize = 207;

/// Under VRAM pressure, render targets idle for the eviction age whose
/// memory the CPU has rewritten since (the title reused it) or that is no
/// longer mapped stop standing for it and are evicted like textures
/// (`render::housekeeping`; `SOTC_EVICT_TARGETS`, 1; 0: GPU-written images
/// are kept for good, as before).
pub const EVICT_TARGETS: usize = 208;

/// Under VRAM pressure, sparse mirror blocks whose pages are all stale and
/// that no fill or invalidation touched for the eviction age are unbound
/// and their memory reused (`render::vcache_trim`; `SOTC_MIRROR_TRIM`, 1;
/// 0: blocks stay bound until their whole window is released, as before).
pub const MIRROR_TRIM: usize = 209;

/// Under VRAM pressure 2 and 3, a housekeeping pass evicts images idle for
/// the age the oldest first until it has freed what brings device-local use
/// down to this percentage of the budget (`render::housekeeping`;
/// `SOTC_EVICT_TARGET`, 80; 0: every image idle for the age at once, as
/// before).
pub const EVICT_TARGET: usize = 210;

/// Image memory and mirror blocks come from the fullest block / chunk with
/// room, so the emptier ones drain and are released (`suballoc::alloc`,
/// `render::BlockPool::take`; `SOTC_ALLOC_FULLEST`, 1; 0: the first with
/// room).
pub const ALLOC_FULLEST: usize = 211;

/// Under VRAM pressure, image blocks under a quarter used whose images are
/// all evictable and idle for the eviction age are emptied -- those images
/// evicted, pooled ones there destroyed -- so the block is released
/// (`render::housekeeping`; `SOTC_BLOCK_DRAIN`; 0: blocks go only when
/// their last image does). 2: also, from pressure 2 and a few a pass,
/// those whose evictable images are in use (re-uploaded at their next use,
/// where they fit into fuller blocks): lower usage, a few more re-uploads --
/// not shown to pay on an 8 GB card or under a 3.5 GB budget (STATUS gap 7).
pub const BLOCK_DRAIN: usize = 212;

/// Size in MiB of the device allocations sparse mirror blocks are cut from
/// (`render::BlockPool::take`; `SOTC_MIRROR_CHUNK_MIB`, 4; at most 16, the
/// size before): new chunks only.
pub const MIRROR_CHUNK_MIB: usize = 213;

/// Images the GPU writes (render and depth targets, copy destinations,
/// storage textures) take image blocks of their own, apart from textures
/// (`suballoc::alloc`; `SOTC_IMAGE_CLASSES`, 1; 0: one kind of block).
pub const IMAGE_CLASSES: usize = 214;

/// An unmap drops the lazily held GPU data inside the range unread -- its
/// pages are decommitted anyway -- instead of reading it back with the
/// memory map held (`lazywb::discard`; `SOTC_LAZY_DISCARD`, 1; 0: read back
/// as before).
pub const LAZY_DISCARD: usize = 215;

/// A job worker idle for `job_idle` rounds waits until something may have
/// made a job runnable -- its scheduler's mutex unlocked by another thread,
/// an end-of-pipe write of the GPU (`hle::kernel::sync::job_wake`) -- up to
/// ~0.5 ms (`SOTC_JOB_WAKE`, 1; 0: sleeps ~0.5 ms).
pub const JOB_WAKE: usize = 216;
/// Indirect draws match prepared results without the registers their
/// arguments set (base vertex, start instance), whose values the result then
/// takes when nothing else it resolved depends on them (`prepahead::
/// take_draw`), and the prepare thread prepares indirect draws whose
/// arguments read as nothing or implausible then (the GPU writes them
/// later) -- `SOTC_PREP_LOOSE_INDIRECT`, 1; 0: neither; 2: also each
/// patched result compared with a preparation then (SOTC_PERF counts).
pub const PREP_LOOSE_INDIRECT: usize = 217;
/// Prepared results are taken by the command's position in its submission
/// (packet address, draw of a multi-draw packet), their key checked
/// (`prepahead::take`; `SOTC_PREP_POS`, 1; 0: by key among the next ones).
pub const PREP_POS: usize = 218;
/// The prepare thread prepares nothing the graphics CP is past (its
/// progress in draw-engine packets, `prepahead::behind`): behind once, it
/// parses on to catch up (`SOTC_PREP_CATCH_UP`, 1; 0: prepares everything).
pub const PREP_CATCH_UP: usize = 219;
/// A compute queue's thread runs each rung range through a dry command
/// processor of its own and prepares its dispatches while the graphics CP
/// runs the queue (`gpu::csahead`; `SOTC_CS_PREP_AHEAD`, 1; 2: its registers
/// followed without preparing -- the A/B's other side; 3: as 1, each result
/// taken compared with a preparation then, which is used; 0: neither).
pub const CS_PREP_AHEAD: usize = 220;
/// `bind_memo` across context-register changes: the memo's key leaves the
/// context-register generation out, and the taking draw's render targets
/// are checked against the ranges its bindings read instead (`SOTC_MEMO_ANY_CTX`,
/// 0: the generation in the key, as before). Measured without gain (run
/// 20261028-213823, Gaius, counters on): memo hits 4,908 against 4,840 a
/// second, 46% of draws either way -- draws binding what the draw before them
/// bound (3,569 a second) nearly all qualify already (3,539: the next command,
/// the same context registers); `bind_memo 2` compared 8,038 memos taken with
/// it against bindings resolved anew: 0 differing (run -211448). Off.
pub const MEMO_ANY_CTX: usize = 221;
/// An indirect dispatch whose GPU-read form is declined (its kernel needs
/// the group counts, or its arguments are CPU-performed writes still
/// pending) keeps the compute stage it prepared for the same packet's direct
/// dispatch (`SOTC_KEEP_DECLINED`, 1; 0: the direct dispatch looks for a
/// prepared-ahead result again - taken already - and prepares itself).
pub const KEEP_DECLINED: usize = 222;
/// Slow mirror fills and written mirror bindings are logged from this many
/// microseconds (`SOTC_FILL_LOG_US`, 1000; `shader_stats`, `tune fill_log`
/// of them).
pub const FILL_LOG_US: usize = 223;
/// Strikes counted into a block's arming threshold at most
/// (`SOTC_ARM_STRIKE_MAX`, 6: `arm_after` << strikes, up to 512 clean
/// queries): a block written while armed waits that long before it is
/// armed again. At Gaius ~7,900 block queries a second (80%) were clean
/// blocks waiting after 5.4 strikes on average - the title's per-frame
/// pool, written once per cycle of its ring (run 20261029-040213).
pub const ARM_STRIKE_MAX: usize = 224;
/// The prepare thread may run a graphics submission once the graphics CP
/// has begun the one before it (`SOTC_PREP_LEAD`, 0: once the CP begins it):
/// its dry run keeps the overlay of the CP writes of the submissions the CP
/// has not finished (`prepahead::run`). Measured worse (run
/// 20261029-053454, the Shrine, 4 rounds of 45 s at ~786 MHz: +0, +2.7,
/// +4.0, +4.0% frame median): commands without a result fell from ~1,100
/// to 116-375 a second, but results failing validation rose from ~60 to
/// 730-1,705 - what the dry runs read changes before the CP gets there
/// (not the CP's own writes: those are in the overlay).
pub const PREP_LEAD: usize = 225;
/// A validation's write-watch runs closer than this many 64 KiB blocks share
/// one kernel call (`SOTC_WW_BRIDGE`, 4; `writes::query_runs`): the blocks
/// between them are queried too, ~0.05 us a page at ~786 MHz, against ~8 us
/// a call and a TLB flush on every core for each call that finds a written
/// page (26-47 us; Gaius's harvests made ~1.45 calls each, their runs split
/// by blocks armed or kept inaccessible by the lazy write-back). 0 vs 4, 4
/// rounds of 45 s each (run 20261029-071201, ~786 MHz, counters on): the
/// Shrine -0.3, -4.7, -5.6, -5.8% frame median (the graphics thread's CPU a
/// flip -0.7 to -5.8%, every per-command cost lower - more than the queries'
/// own time, 40 -> 39 ms a second, explains), Gaius -1.4, +1.3, -1.5, +1.0%
/// (kernel calls -16%, pages +8%).
pub const WW_BRIDGE: usize = 226;
/// A lazy write-back's readback for a fault lets the write-back state go
/// while the GPU copies (`SOTC_LAZY_UNLOCKED`, 0; `lazywb::resolve_unlocked`):
/// the readback waits for all work submitted (3-6 ms at ~786 MHz, 25-85 ms a
/// second at Gaius to Malus), and the graphics CP's skip decisions at each
/// submission waited behind it (0.8-2.7% of its time, run 20261029-044231).
/// 1 vs 0 (run 20261029-082241, the host at 2.1-3.0 GHz, 4 rounds of 45 s):
/// Kuromori -0.7, -0.5, +4.7, +1.6% frame median (its phases at lower clocks),
/// Malus +1.7, +2.7, +2.0, -1.8% -- others waited for a readback in flight 45
/// times in all; at ~2.3 GHz a readback took ~0.65 ms of GPU copy and ~0.9 ms
/// of install (the guest threads held), ~60 a second at Kuromori.
pub const LAZY_UNLOCKED: usize = 227;
/// Lazy write-back ranges smaller than this many KiB stay eager for good
/// from the first CPU access, a range replacing overlapping ones of other
/// extents keeps their strikes, and a small range starting where one was
/// accessed before is eager for good from the start (`SOTC_LAZY_SMALL_KIB`,
/// 256; 0: four accesses each, a new extent from none; `lazywb::strike`).
/// The title reads small GPU-written ranges in a ring of 1 MiB slots: at
/// Kuromori (~788 MHz, run 20261029-085334, 0 then 256 for 3 minutes each,
/// without the remembered starts) readbacks 17.2 -> 13.6 a second, 6.4 -> 1.4
/// MiB, 54 -> 37 ms; frame median 153.9 -> 149.4 ms, p90 180.7 -> 173.5.
pub const LAZY_SMALL_KIB: usize = 228;
/// Our own threads reading a lazy write-back range whose guest memory is
/// current (eager) count no strike (`SOTC_LAZY_OWN_FREE`, 0; 0: every access
/// does; `lazywb::fault`): the ring copier's uploads touched the title's large
/// GPU-written ranges four times and made them eager for good -- written back
/// every batch: 86 MB over 120 traced submissions in the Shrine, 160 MB at
/// Malus (run 20261029-103746), write-back copies 3.1-5.5 ms of GPU time a
/// frame (run -102930) -- while uploads take a lazy range's data from its
/// mirror window. A touch that reads a lazy range back still counts. 1 vs 0
/// in two sessions at 2.0 GHz (runs -110007, -104924, counters on): Malus
/// 166.3 vs 101.0 ms frame median -- written back 126 vs 194 MiB a second,
/// but the completion side's write-back and readback time 241 vs 136 ms a
/// second: the uploads do not all come from the mirror, the rest read back.
pub const LAZY_OWN_FREE: usize = 229;
/// Read-only bindings smaller than `vcache_read_min_kib` whose 64 KiB blocks
/// the lazy write-back keeps inaccessible (`lazywb::covered`: GPU-written, the
/// mirror current there) bind the VRAM mirror instead of a ring upload
/// (`SOTC_VCACHE_HELD_READS`, 0): the ring copier's reads of such ranges
/// counted as CPU accesses and made the title's large GPU-written ranges eager
/// for good, written back every batch (STATUS gap 7, 2026-10-29). 1 against
/// earlier runs at 2.0 GHz (run 20261029-112642): ~127 bindings a second took
/// it at Malus, written back 199 vs 194 MiB a second, frame median 101.7 vs
/// 101.0 ms -- the copier's reads come from elsewhere.
pub const VCACHE_HELD_READS: usize = 230;
/// An eager lazy write-back range protected again after its write-back is a
/// source for uploads (`SOTC_LAZY_EAGER_SOURCE`, 0; `lazywb::after_write`):
/// they copy its data from the mirror window on the GPU, as for lazy ranges,
/// instead of the ring copier reading guest memory -- a fault counted as a
/// CPU access, which kept the title's large GPU-written ranges eager for
/// good, written back every batch (STATUS gap 7, 2026-10-29). 1 (run
/// 20261029-114245): uploads from mirror windows 4x (273,672 vs 69,227 in a
/// session), copy-ins left out 343 vs 31 MiB, but written back the same (Malus
/// 190 vs 194-199 MiB a second) and frames too (Malus 101.2 ms; the Shrine
/// in-run 92.3 / 93.3 vs 92.4 / 92.6 ms, run -115526).
pub const LAZY_EAGER_SOURCE: usize = 231;
/// Every this many write-backs a lazy write-back range that is eager for good
/// is watched again (`SOTC_LAZY_RETRY`, 256; 0 = never; `lazywb::after_write`):
/// one strike short, its pages protected -- untouched it goes lazy, a CPU
/// access makes it eager for good again. Accesses early in a run kept ranges
/// eager for good, written back whole every batch, for the rest of it. 256
/// (run 20261029-120849, the host at ~790 MHz throughout, so no frame times
/// to compare): 317 ranges watched again, written back per frame 9.3 vs 12.5
/// MiB in the Shrine and 18 vs 19.8 MiB at Malus against run -114245.
pub const LAZY_RETRY: usize = 232;
/// With two renderers on their own locks (`cs_inst 2`), a command lets the
/// shared state -- the memory model and the image state -- go between its
/// bindings and after its guest reads and descriptors, instead of holding it
/// from its first use to its end (`SOTC_SHARED_FINE`, 0; render.rs
/// `shared_fine`): with one renderer they were held 72-76% of the time, and
/// the compute queues' own renderer was 10-19% slower (STATUS gap 7). At
/// Gaius, 2.0 GHz, in-run, 3 rounds (run 20261029-124328): compute on the
/// graphics renderer 73.8 / 77.6 / 77.0 ms frame median, on its own with this
/// 93.5 / 90.5 / 91.9, and with its threads stepping in sooner (`cs_on_gfx`
/// 2, `cs_defer_us` 300) 94.5 / 93.8 / 94.0 -- lock waits stayed small (1-5
/// ms a second; 29-74 with the threads sooner), but batches rose 1,107 ->
/// 1,435-1,705 a second and CP sync waits 0 -> 78-130 ms; the graphics
/// renderer still held the memory model 557 ms a second in ~207,000 holds.
pub const SHARED_FINE: usize = 233;
/// A compute dispatch the same as the one before it -- shader, resources,
/// SGPR data, batch, required epoch, nothing invalidated in between -- binds
/// that one's descriptors instead of resolving them again (`SOTC_CS_MEMO`, 0;
/// render.rs `CsMemo`): ~2,700 a second in the Shrine and ~1,000 at Gaius
/// repeat the dispatch before them by shader, resources and SGPR data, their
/// descriptors ~21.6 us each at 2.0 GHz (STATUS gap 7). Measured (runs
/// 20261029-131651, -132409, the Shrine): taken 0 times -- of ~2,900 kept a
/// second ~1,100 were dropped by a write to a range they bind before the next
/// dispatch (the CP writes their data in between: not the same dispatch) and
/// ~1,300 dispatches not kept (a read overlapping a write, the per-frame
/// pool's unbounded bindings among them); same-shader misses by resources
/// ~1,500, by command ~200, by batch ~18 a second.
pub const CS_MEMO: usize = 234;
/// Render targets at the size the title samples them (`SOTC_RT_VISIBLE`, 1;
/// render.rs `to_visible`): a color buffer whose pitch/slice describe padded
/// dimensions (1920x1088, 2048x1152) and which the title samples or writes
/// from compute at its visible size (the T#'s 1920x1080) is replaced once by
/// an image of that size, and later color buffers there render into it: no
/// shadow copy per sampling, no alias copies between the two sizes (a traced
/// Shrine frame: 22 shadow and 15 alias copies before, 7 and 2 after -- the
/// half-size 1024x576 targets sampled as 960x540 stay: that size pads to 544
/// rows, a different surface). In-run at 2.0 GHz (run 20261029-143331, four
/// rounds each): Malus frame median 83.5 / 84.0 / 82.7 / 84.1 vs 84.2 / 84.8 /
/// 85.6 / 84.5 ms, the GPU's execution 27 vs 28-32 ms a frame; the Shrine
/// 96.2 / 95.4 / 98.2 vs 95.7 / 97.9 / 96.5 / 100.1 (a disturbed round left
/// out); the same images. 0: the padded targets and their copies.
pub const RT_VISIBLE: usize = 235;
/// A draw that changed only user-data registers its stages' preparation
/// does not depend on since the draw before it -- the same shaders, the
/// context registers preparation reads and the primitive type, no packet in
/// between that touches memory or waits (`CommandProcessor::impure`), no
/// memory, mapping or code change and no new pending GPU write since --
/// takes that draw's prepared stages with those SGPR dwords replaced, instead
/// of taking a prepared result and guarding its reads again (`SOTC_FOLLOW`,
/// 1; render.rs `FollowStash`; 2: also prepared as before and compared, the
/// fresh stages used; 0: off). The Shrine, 2.0 GHz (runs 20261029-194520,
/// -195851): ~21,000 draws a second follow, 25,600 a second compared with
/// fresh preparations without a difference; those draws 4.8-5.4 instead of
/// 8.0-9.0 us (counters on).
pub const FOLLOW: usize = 236;
/// With `follow` 1, the prepare thread applies the same register rule
/// (`render::follow_regs`) and leaves draws the graphics CP follows
/// unprepared: their results were taken by nothing and drained past by the
/// next take (`SOTC_FOLLOW_PREP`, 1; 0: every draw prepared). A draw the
/// renderer then cannot follow (its stash out of date) is prepared on the
/// graphics CP (`FOLLOW_STATS` 18).
pub const FOLLOW_PREP: usize = 237;
/// With `SOTC_CS_INST=2` (the compute queues' renderer with its own lock):
/// their dispatches that bind images record on that renderer too
/// (`SOTC_CS_IMAGES`, 0: on the graphics renderer, a cross-renderer
/// submission whenever a queue switches). The graphics renderer then binds
/// an image the compute renderer's open batch binds only after that batch
/// is submitted (`cross_precheck`, as with one lock); the other way round
/// R1 holds already (every compute batch after the graphics renderer's open
/// work). Every image is in the GENERAL layout: no layout state to share.
pub const CS_IMAGES: usize = 238;

/// Measures what recording past the graphics CP's waits for compute work
/// would take (`SOTC_SPEC_PROBE`, 0): at each such wait that blocks, the
/// compute queues' dry runs (`cs_prep_ahead`) are asked which queue's queued
/// label write meets it and what the dispatches before it -- and before the
/// waits those make, across queues -- read and write (`csahead::promise`);
/// SOTC_PERF counts the waits with a complete answer and their time.
pub const SPEC_PROBE: usize = 239;

/// Zero-copy (`SOTC_ZERO_COPY=1`): a guest mapping change releases only the
/// imports over the changed range (`SOTC_ZC_KEEP`, 1); 0 drops every import
/// and the VRAM mirror at each change (`Renderer::zc_revalidate`).
pub const ZC_KEEP: usize = 240;
/// The graphics CP's census of parallel runs (`cp::run_census`): runs of
/// commands between packets other than register state, by length and end
/// (always on while a frame is replayed; reported at the replay's end).
pub const PAR_CENSUS: usize = 241;
/// Recording workers for the graphics queue's long runs (`gpu::par`; 0 off,
/// at most 6 -- `render::MAX_INST` less the graphics and compute renderers;
/// settings.txt `recording_threads` takes 0-4; -1, the default: that
/// setting, auto unless set: `par::auto_workers`).
pub const PAR: usize = 242;
/// The fewest commands a run is split into parallel chunks at (`gpu::par`).
pub const PAR_MIN: usize = 243;
/// Read guards consult a lock-free summary of the regions with pending GPU
/// writes first (`render::regions_maybe`; 1, 0 always the maps).
pub const GUARD_REGIONS: usize = 244;
/// Graphics-queue dispatches stay inside parallel runs (`gpu::par`; 0: they
/// end a run -- what they write later commands of the run may read).
pub const PAR_DISPATCHES: usize = 245;
/// Which parallel runs go to the workers, by their index since the replayed
/// frame's start (`cp::PAR_RUN_INDEX`): a mask, -1 all (bisects a rendering
/// difference to its run, `replay .. par_runs 0 <mask> cmp`).
pub const PAR_RUNS: usize = 246;
/// Frame replays log the operations that change images outside draws and
/// dispatches, per iteration (`render::OPLOG`; 0 off).
pub const PAR_OPLOG: usize = 247;
/// Diagnosis (`gpu::par`): workers record their chunks one at a time, each
/// once the graphics CP has recorded and submitted everything before it --
/// a difference left is in what a chunk takes over, not a race (1; 0 off).
pub const PAR_SERIAL: usize = 248;
/// Diagnosis (`gpu::par`): a worker ends its chunk after this many commands,
/// the graphics CP recording the rest (0 no limit) -- bisects a rendering
/// difference to the command a worker records differently.
pub const PAR_STOP_AFTER: usize = 249;
/// Zero-copy imports in fixed chunks, released before their pages'
/// decommit (`render::ZC_CHUNK`; 1, 0 whole committed spans as before).
pub const ZC_CHUNKS: usize = 250;
/// The title's unmaps keep the host pages committed (closed to the CPU,
/// zeroed when mapped again) instead of decommitting them: GPU imports of
/// them outlive the unmaps (`mem::KEPT`; 0, 1 for zero-copy experiments).
pub const MEM_KEEP: usize = 251;
/// Shader analyses kept for later sessions of the build (`gpu::acache`,
/// `SOTC_ANA_CACHE`, 1; 0: neither looked up nor written).
pub const ANA_CACHE: usize = 252;
/// Texture bindings without the image state where atomic summaries answer
/// (`render::BASE_GEN_BUCKETS`, `STENCIL_BITS`; 1, 0 the image state for
/// every check).
pub const IMG_FAST: usize = 253;
/// `writeback_images`' test for stale images near a range from a snapshot of
/// the sorted index without the memory model (`render::StaleSnap`; 1, 0
/// under the memory model each time).
pub const STALE_FAST: usize = 254;
/// A CP waiting for its batch's ring copies makes queued ones itself
/// (`copier::wait`; 1, 0 waits for the copy thread).
pub const COPY_HELP: usize = 255;
/// Pipelines with the same binding structure share their set and pipeline
/// layouts (`Renderer::layouts`; 1, 0 a pair per pipeline).
pub const LAYOUT_CACHE: usize = 256;
/// Pipelines compiled by a worker get their shader modules made there too --
/// packed translations inflated there (`shaders::Spirv`): 1 compute
/// pipelines (`Renderer` compute path), 2 graphics pipelines too when a
/// stage's translation is still packed (the module kept for later
/// pipelines, `render::worker_module`), 3 every graphics pipeline's (2 and 3:
/// more compile waits in loads, see `spirv_lazy`); 0 made by the CP first.
pub const MODULE_ON_WORKER: usize = 257;
/// Retired mirror windows and buffers destroyed on the `GPU-free` thread
/// (`gpu::reclaim`; 1, 0 by the renderer that frees them).
pub const ASYNC_DESTROY: usize = 258;
/// Lazy write-backs read the data of completed batches back on the readback
/// queue (`lazywb::own_queue`; 1, 0 on the main queue after all submitted
/// work). Their GPU copies at boot 1.5 ms each against 4.3 on the main
/// queue (runs 20261031-075417, -081541); in the loads 1.29 against 1.54
/// ms, 10.4 against 8.3 ms a MiB (run -075417).
pub const LAZY_RB_QUEUE: usize = 259;
/// Holds of the guest threads leave threads blocked in gated HLE waits
/// running; woken, they wait at the gate (`thread::gated`; 1, 0 every thread
/// stopped).
pub const HOLD_GATE: usize = 260;
/// A closing batch waits for all its ring copies on the graphics CP (1), or
/// only for those reading a range it makes lazy (0, `Renderer::close_ctx`;
/// the submit waits for the rest).
pub const CLOSE_COPIES: usize = 261;
/// Where a packed translation (`shaders::Spirv`) is inflated: 0 at
/// preparation by whichever thread prepares it first -- the prepare thread,
/// ahead of the graphics CP, for most --; 2 there only off the graphics
/// thread, a graphics pipeline whose stage is still packed then getting its
/// module made by the compile worker (`module_on_worker` 2); 1 never at
/// preparation. Loads, warm, counters on, the same route (runs
/// 20261031-174715 with 0 and `module_on_worker` 1, -181044 with 1 and 3,
/// -190002 with 2 and 2): with 0 the graphics thread inflated 15-44 modules
/// a load (6-17 ms at ~2.0 GHz), with 1 or 2 none, but pipelines waited for
/// compiles 146 against 333 and 346 ms over the five loads (at like clocks
/// 59 against 109 ms in two of them) -- more than the inflates had cost.
pub const SPIRV_LAZY: usize = 262;
/// Uploads and mirror copy-ins over data a lazy write-back holds that
/// `lazywb::source` cannot answer whole -- part of a held range, or one with
/// hot blocks -- take the held parts from their windows on the GPU and only
/// the rest from guest memory (`lazywb::sources`; 0: all from guest memory,
/// faulting the held pages back). Loads of Quadratus and Gaius alternated,
/// three rounds (run 20261031-195718, ~750 MHz after the first): readbacks
/// 47 / 89 and 158 / 153 a load with 0 against 133 / 59 and 164 / 138 with
/// 1, worst frames and time in long frames level -- the copier's faults
/// that remain come after the upload was planned (a range made lazy while
/// its copy waited), the rest from the title and the CP's own reads: off.
pub const LAZY_SPLIT: usize = 263;
/// A lazy range an eager write-back copies out whole -- inside its range,
/// copied whole or every page marked -- is made accessible without being
/// read back first (`lazywb::before_write`; 0: read back, then
/// overwritten). Off: in alternating loads (run 20261031-215515) it dropped
/// one range -- the eager write-backs over held ranges are mostly as large
/// as the range but shifted against it, not containing it.
pub const LAZY_COVERED: usize = 264;
/// A lazy range read back for an eager write-back of another extent -- the
/// title's GPU-written regions moving between frames -- takes a strike that
/// the write-back's range inherits (`lazywb::before_write`; 0: no strike):
/// such regions would stay eager after a few moves. Off: two sessions over
/// Continue and four loads (runs 20261031-223645 on, -225616 off) had 616
/// against 659 such readbacks (103-241 against 114-225 a load), totals and
/// worst frames level -- the moving regions do not form long enough chains.
pub const LAZY_MOVED: usize = 265;
/// A batch's sparse binds wait for its ring copies (`rec::Rec::bind_sparse`;
/// 0: bound at once, the copies waited for at the submit -- the order the
/// device losses of 2026-11-01 met, STATUS gap 7).
pub const BIND_AFTER_COPIES: usize = 266;
/// Mirror write-backs are held lazily even when their window was replaced
/// in their batch (`render::close_ctx`; 0, the default since 2026-11-01:
/// written back at once -- held, their later readback copied the replaced
/// window's freed memory and lost the device, STATUS gap 7). A/B only.
pub const LAZY_DEAD_WINDOW: usize = 267;
/// Anisotropic filtering forced on the title's mipmapped, linearly filtered
/// samplers (`gpu::resources::Samplers`; not shadow compares): the largest
/// anisotropy, 2-16; 0 the title's own; -1 settings.txt `texture_filtering`.
pub const ANISO: usize = 268;
/// The upscalers' jitter (`gpu::upscale`: the title's NDC offset in the
/// vendors' pixels): bit 0 negates x, bit 1 negates y, bit 2 passes none
/// (A/B: a wrong sign blurs a still scene); bit 3 keeps the title's own
/// jitter (+-0.25 px, 8 phases) under a vendor upscaler instead of the
/// whole pixel in 8 x (output / render)^2 phases (read when the method
/// changes).
pub const UPSCALE_JITTER: usize = 269;
/// The upscalers' motion vectors (the title's UV-space current minus
/// previous, scaled to the vendors' pixels pointing back): bit 0 negates x,
/// bit 1 negates y.
pub const UPSCALE_MV: usize = 270;
/// Images needed again soon after an eviction (within `STRIKE_GAP` frames)
/// wait twice as long idle before the next one, per strike up to 16x
/// (`SOTC_EVICT_STRIKES`, 1; 0: the plain age, A/B). Malus's fight under a
/// 6,000 MiB budget, four alternating rounds each (run 20261102-040949,
/// ~750 MHz): 0 against 1 -- evicted 3,143 against 1,495 images (8.9 against
/// 4.3 GB), needed again 2,495 against 1,137; frame median / p90 / max 186.6
/// / 248.4 / 1,676 against 176.0 / 216.6 / 671 ms; the GPU's longest frame
/// 1,272 against 60 ms.
pub const EVICT_STRIKES: usize = 271;
/// Only the graphics CP tells the prepare thread how far it is, and it
/// counts the packets of the chunks recording workers ran (`gpu::par`)
/// when it takes over their end state (`SOTC_PREP_PAR_PROGRESS`, 1; 0: as
/// before -- workers reported their own counts, never reset, so the dry
/// run took itself to be behind and left commands unprepared while a
/// parallel run was recorded, and the CP's count after a run lagged the
/// dry run's; `prepahead::behind`). Valus's walk with two workers, four
/// rounds each way (run 20261102-060659, ~747 MHz): commands without a
/// result 717 against 2,467 a second, frame p90 313 against 368 ms, the
/// stutters' time 14.0 against 16.6 s, the median 217 against 209 ms.
pub const PREP_PAR_PROGRESS: usize = 272;
/// The graphics CP's chunk of a parallel run relative to a worker's, in
/// 1/1000 (`SOTC_PAR_WEIGHT`, 0: half with four workers or more, else
/// equal; `par::main_weight`).
pub const PAR_WEIGHT: usize = 273;
/// A renderer waiting for the shared state (memory model, image state)
/// spins this many ns before it parks (`SOTC_SHARED_SPIN_NS`, 100,000; 0:
/// parks as `parking_lot` does; `render::lock_spin`). With two recording
/// workers, replayed frames 0.962-0.976 of the time in the Shrine and
/// 0.909-0.962 at Gaius (30 and 100 us, six A/Bs, CPU per command lower
/// too); live at Gaius, three rounds of 40 s a side at ~750 MHz, frame
/// median 174-192 against 202-210 ms (run 20261102-093626). At full clocks
/// 100 against 30 us: -0.5% in the Shrine, -2.1% at Gaius (run
/// 20261104-223223, `autotune.py`, five to six rounds of 30 s).
pub const SHARED_SPIN_NS: usize = 274;
/// A render target stale and in the stale list already is marked without
/// the memory model, and the bind memo's overlap check bounds a draw's
/// targets without the image state (`SOTC_MARK_LIGHT`, 1; `Renderer::mark_stale`,
/// `BatchCtx::draw_target_ends`). The Shrine's replayed frame without ~3,000
/// memory-model and ~1,900 image-state takes, waits at the marks' image-state
/// site -37%; wall 0.951-0.992 there, 1.000-1.034 at Gaius (images equal), live
/// at Gaius level to -2.5% (run 20261102-111231).
pub const MARK_LIGHT: usize = 275;
/// How long a recording worker or the graphics CP polls a hand-over of a
/// parallel run before it parks, ns (`SOTC_PAR_SPIN_NS`; `par::spin_for`).
pub const PAR_SPIN_NS: usize = 276;
/// A mirror binding whose blocks' CPU writes were applied up to the
/// submission clock commands need stays current past new CPU epochs, without
/// the memory model (`SOTC_VBIND_CLOCK`, 1; `render::VBind::clock`).
pub const VBIND_CLOCK: usize = 277;
/// Measurement only, as `delay_gfx_ns`: per draw on the graphics CP, per draw
/// on a recording worker (`SOTC_DELAY_CP_NS`, `SOTC_DELAY_WORKER_NS`, 0): which
/// of them the frame time follows.
pub const DELAY_CP_NS: usize = 278;
pub const DELAY_WORKER_NS: usize = 279;
/// With `gfx_core`: this many recording workers on physical cores of their
/// own, the other threads off them (`SOTC_PAR_CORES`, -1: every worker with 6
/// cores or more, two left for the title's threads and the others;
/// `thread::dedicate_core`). A hyperthread sibling costs a worker what it cost
/// the graphics CP, and runs end with their slowest chunk: 2 against 0 with
/// `poll_core` on, the Shrine -1.5 to -3.3%, Gaius -1.5 to -6.4% (Gaius without
/// `poll_core` +1.9%: the title's threads short of processors; run
/// 20261105-045335). On 2026-11-12, walking (in-run, two sessions, the Shrine
/// and colossi 15 and 14), 0 against 2 lowered the worst frame in 5 of 6
/// comparisons (stutter time 2.20 against 2.61 s, medians -3 to +7%: the
/// title's job workers waited for its 4 logical processors), but riding
/// (legs 1 2 10) 0 was worse on every leg -- medians +3 to +15%, worst frames
/// 173 / 138 / 124 against 163 / 100 / 97 ms, stutter time +24%, the CP's own
/// stutters: 2 stays.
pub const PAR_CORES: usize = 280;
/// Parallel runs are split by bytes of the command stream, each command
/// counting this many more (`SOTC_PAR_BYTES`; -1: equal command counts).
pub const PAR_BYTES: usize = 281;
/// With `gfx_core`: the recorder and the copy thread, which poll for work, on
/// one physical core, the other threads off it (`SOTC_POLL_CORE`, -1: with 6
/// cores or more; `thread::dedicate_core`). -2.7% in the Shrine, -2.6% at
/// Gaius (run 20261105-043318).
pub const POLL_CORE: usize = 282;
/// Each worker chunk's planned start state compared with the exact end state
/// of the chunk before it (`SOTC_PAR_CHECK`, 0; `CommandProcessor::par_collect`).
pub const PAR_CHECK: usize = 283;
/// With `par_cores`: a recording worker on one logical processor of its core,
/// the other left to the other threads (`SOTC_PAR_SOFT`, 0).
pub const PAR_SOFT: usize = 284;
/// Fence waits come after the recorder's submit of their batch
/// (`rec::wait_submitted`; `SOTC_WAIT_SUBMITTED`, 1). 0: as before 2026-11-05,
/// the waits racing vkQueueSubmit -- an experiment only: against the
/// specification, and the completion thread reports a fence that signalled
/// before its batch's end stamp.
pub const WAIT_SUBMITTED: usize = 285;
/// `rec::wait_submitted` polls this long before it parks (ns;
/// `SOTC_WAIT_SPIN_NS`, 50,000): the recorder is usually about to submit, and
/// a wake-up delays every batch's completion.
pub const WAIT_SPIN_NS: usize = 286;
/// Shaders report invocations leaving their loops at the iteration cap
/// (`SOTC_LOOP_MARK`, 0; at start: translations change, compiled anew; logged
/// as "shader loops past the iteration cap", "loop mark" names the programs).
pub const LOOP_MARK: usize = 287;
/// SOTC_PERF: how much of the graphics queue's commands repeats earlier
/// frames' (`cp::REPEAT_STATS`; `SOTC_REPEAT_STAT`, 0).
pub const REPEAT_STAT: usize = 288;
/// Commands between a batch's time stamps, its draws and dispatches logged, the
/// indirect dispatches' arguments copied to the host: how far a batch got when
/// the GPU hung, in the stall report (`SOTC_BATCH_MARKS`, 0: none).
pub const BATCH_MARKS: usize = 289;
/// Draws that differ from the draw before only in their parameters and vertex
/// stage's SGPR data go to the GPU as one multi-draw (`Renderer::try_multi`;
/// `SOTC_MULTI_DRAW`, 1; vertex programs are translated for it unless 0: a new
/// translation; 2 keeps those translations but draws one at a time, for A/Bs).
pub const MULTI_DRAW: usize = 290;
/// Recording workers step a run's register writes up to their chunks
/// themselves, the graphics CP recording meanwhile (`SOTC_PAR_SCAN`, 1).
pub const PAR_SCAN: usize = 291;
/// Measurement only: per pushed descriptor set on the recorder
/// (`SOTC_DELAY_REC_NS`, 0): whether the frame follows the recorder's work.
pub const DELAY_REC_NS: usize = 292;
/// With no submission queued the graphics CP goes on running the compute
/// queues itself, on its own core, until this long has passed without any
/// work for them (us; `SOTC_CP_IDLE_US`, 2000; 0: their threads take over at
/// once, on the cores the title's job workers need then).
pub const CP_IDLE_US: usize = 293;
/// The title's sleeps up to this long (us) only yield the processor
/// (`SOTC_USLEEP_YIELD`, 8; 0: all sleep): its spin waits call usleep(1) every
/// 1,000 pauses, a few microseconds on the console, ~0.5-1 ms in a Windows
/// sleep (timers fire on a grid), so what they wait for was seen that late.
pub const USLEEP_YIELD: usize = 294;
/// New small blocks from the thread-caching allocator (`SOTC_FAST_ALLOC`, 1;
/// 0: the system heap; `falloc.rs`).
pub const FAST_ALLOC: usize = 295;
/// An indirect dispatch right behind the title's argument kernel on its queue
/// reads the arguments where that kernel wrote them, without the validating
/// kernel and its barrier: they are bounded by what wrote them
/// (`SOTC_ARGS_TRUST`, 1; `shaders::Utility::ArgsPrep`).
pub const ARGS_TRUST: usize = 296;
/// SOTC_PERF: the eager write-backs by range, what stands between the title
/// and labels met at submission (`SOTC_WB_CENSUS`, 0).
pub const WB_CENSUS: usize = 297;
/// The title's flip event is raised before the frame is presented, once the
/// flip is done as the title sees it (`SOTC_FLIP_FIRST`, 1); 0: after.
pub const FLIP_FIRST: usize = 298;
/// The completion thread polls a batch's fence this long (us) before it sleeps
/// on it (`SOTC_COMPLETE_SPIN_US`, 0): a label reaches the title that much
/// sooner, the wake-up of a fence wait is 50-150 us at best.
pub const COMPLETE_SPIN_US: usize = 299;
/// SOTC_TRACE_HLE's calls are logged (`SOTC_HLE_TRACE`, 1): 0 at start and 1
/// for a moment traces a few frames of gameplay without a boot's worth of log.
pub const HLE_TRACE: usize = 300;
/// `batch_idle` applies with at most this many batches in flight
/// (`SOTC_BATCH_LOW`, 0): 1 submits before the GPU runs out of work.
pub const BATCH_LOW: usize = 301;
/// What ends the graphics queue's runs, in the SOTC_PERF log
/// (`SOTC_PAR_BREAKS`, 0): by the packet, runs and their commands.
pub const PAR_BREAKS: usize = 302;
/// Measurement (`SOTC_COPYIN_HASH`, 0): the pages of mirror copy-ins hashed,
/// how many hold what their last copy-in held (SOTC_PERF, `copyin_report`).
pub const COPYIN_HASH: usize = 303;
/// SET_PREDICATION does not end a parallel run (`SOTC_PAR_PRED`, 1): it is
/// not emulated, and ended 13-24 runs a frame.
pub const PAR_PRED: usize = 304;
/// Blocks in a row a touch of a lazy range carves before the next counts as a
/// scan of the range (`SOTC_LAZY_SCAN_RUN`, 3; `lazywb::fault`). 1 was the
/// third block in a row: shader preparation reading three neighbours of the 4
/// MiB descriptor table made it eager for good, 4 MiB written back every
/// frame: 1.15 ms of the GPU, 1.4 ms of the completion thread, every label
/// behind them.
pub const LAZY_SCAN_RUN: usize = 305;
/// Blocks of a range a touch carves alone (`SOTC_LAZY_HOT_MAX`, at most
/// `lazywb::HOT_MAX`).
pub const LAZY_HOT_MAX: usize = 306;
/// GPU detiling of a texture this batch wrote through the mirror, in queue
/// order (`SOTC_DETILE_MIRROR`, 0; 1: not declined for mirror-resident writes,
/// `gpu_texture_validate`): declined, the CPU path reads and hashes it, and
/// those reads kept the 2.25 MiB 8-bit surface written back every frame. 1
/// against 0 at colossus 5, uncapped: +3 to +4.6% in 4 of 5 rounds.
pub const DETILE_MIRROR: usize = 307;
/// The engine's pattern copy stores and marks only what changes
/// (`SOTC_STORE_CHANGED`, 1; `gcn::translate::Spec::store_changed`).
pub const STORE_CHANGED: usize = 308;
/// Workers step register writes on their way to a chunk without the general
/// packet path (`SOTC_PAR_FAST_SCAN`, 1; `CommandProcessor::scan_to`).
pub const PAR_FAST_SCAN: usize = 309;
/// A run's chunks divided by what they took in the same place of the frame
/// before (`SOTC_PAR_ADAPT`, 1; `CommandProcessor::par_adapt`).
pub const PAR_ADAPT: usize = 310;
/// The prepare thread leaves recording workers' chunks to them while no
/// pipeline compiles (`SOTC_PREP_SKIP_CHUNKS`, 1; `prepahead::workers_take`).
pub const PREP_SKIP_CHUNKS: usize = 311;
/// Measurement only (`SOTC_SKIP_QUEUE`, 0): a compute queue's dispatches
/// (its number, pipe * 8 + queue + 1) are not recorded: what they cost the
/// frame, GPU and CPU (frames then show nothing valid of what they compute).
pub const SKIP_QUEUE: usize = 312;
/// Measurement only (`SOTC_PRESENT_OFF`, 0): no frame goes to the window: what
/// presenting costs the frame (over Remote Desktop, ~11 frames a second).
pub const PRESENT_OFF: usize = 313;
/// How long the slot wait polls the batch's fence before it blocks in
/// vkWaitForFences (`SOTC_SLOT_SPIN_US`, 200; 0: at once): 137 waits a Shrine
/// frame, 39 us each, a third of their time with the GPU idle: the wake-up of
/// a fence wait is the wait. Walking, the Shrine -2.3%, 6 rounds of 7 (runs
/// 20261106-170930, -174728).
pub const SLOT_SPIN_US: usize = 314;
/// While the window takes too few frames: `batch_idle` this high
/// (`SOTC_BATCH_IDLE_STARVED`, 256; 0: never; `vk::present::note_flip`).
pub const BATCH_IDLE_STARVED: usize = 315;

/// One pipeline per key for all renderers (`SOTC_PIPE_SHARE`, 1; with
/// `pipe_ahead`): 0 each renderer makes its own (`render::ahead_take`).
pub const PIPE_SHARE: usize = 316;

/// The pipeline manifest's pipelines made in every session and kept
/// (`SOTC_PIPE_READY`, 1; `gpu::manifest`): 0 once per build, into the
/// pipeline cache, and dropped. Read at start.
pub const PIPE_READY: usize = 317;

/// Textures are evicted for what is not free inside the image blocks already
/// (`SOTC_EVICT_HOLES`, 1; `render::housekeeping`): 0 by device-local use alone.
pub const EVICT_HOLES: usize = 318;
/// Lazy write-backs (lazywb.rs): a GPU-written range of this many KiB or more
/// the lazy write-back has no entry for -- written for the first time, as the
/// title's streamed world data is -- is skipped and protected at its first
/// write-back already instead of copied out four times first
/// (`lazywb::skip_writeback`; `SOTC_LAZY_FIRST_KIB`, 0 = off).
pub const LAZY_FIRST_KIB: usize = 319;
/// A renderer lets go of the shared state (memory model, image state) before
/// it waits for a batch slot (`Renderer::rotate_ctx`; `SOTC_SLOT_RELEASE`, 1;
/// 0 holds it through the wait, as before 2026-11-07). Walking A/B (run
/// 20261107-094801, 3 rounds of 30 s): the Shrine's p99 50.3 against 61.6 ms,
/// frames over 50 ms 1.1% against 5.5%, medians 32.1 / 32.1 / 33.9 against
/// 38.7 / 33.4 / 34.4; colossus 14 even but for a burst of the title's own.
pub const SLOT_RELEASE: usize = 320;
/// A command processor's immediate label writes (`WRITE_DATA` to memory) wake
/// the title's idle job workers, as end-of-pipe writes do (`SOTC_LABEL_WAKE`,
/// 1): a job waiting for such a label otherwise noticed it when the idle
/// wait ran out, 2-3.4 ms later (`sync::job_idle_backoff`, run
/// 20261107-091648). Walking A/B (run 20261107-094801, 3 rounds of 30 s):
/// colossus 14's medians 26.8 / 25.7 / 26.1 against 32.0 / 26.5 / 27.2 ms,
/// p99 37.3 against 51.7; the Shrine's frames over 50 ms 2.0% against 9.1%.
pub const LABEL_WAKE: usize = 321;
/// The compute queues' dry runs (`csahead`) start the pipelines of the
/// dispatches they prepare, as the prepare thread does for the graphics
/// queue's (`render::ahead_dispatch`; `SOTC_CS_PIPE_AHEAD`, 0): a rung range's
/// new compute pipelines compile together from when the title rang the queue,
/// not one after another as its CP reaches each dispatch -- six new ones of
/// 0.5-0.95 s each made a 2.4 s frame on a first visit (run 20261107-091648).
pub const CS_PIPE_AHEAD: usize = 322;
/// A mip chain's GPU detiling writes its linear copy to a device buffer of its
/// own, freed after the batch, when the device ring cannot take it now,
/// instead of leaving the texture to the CPU path (`Renderer::
/// gpu_texture_levels`; `SOTC_GPU_TEX_OWN`, 1; 2 always, to check the path
/// with SOTC_GPU_TEX_VERIFY).
pub const GPU_TEX_OWN: usize = 323;
/// The job workers' idle rounds count as a streak (`job_idle`) by the time
/// from the previous round's end, its yield included (`SOTC_JOB_STREAK`, 1):
/// counted from its start, a yield that lost the processor for 10-15 ms
/// broke every streak, and a crowded set of processors kept the workers
/// yielding instead of waiting (76 idle waits in a slow second against
/// ~3,000; run 20261107-021016). Walking A/B (run 20261107-111046, 3 rounds of
/// 30 s): medians better in 5 of 6 rounds (colossus 14 29.5 against 31.0 ms),
/// the Shrine's frames over 50 ms 0.26% against 1.42%, p99 44.9 against 51.4.
/// Their job workers above normal (`guest_prio` 600) was worse in all 6.
pub const JOB_STREAK: usize = 324;
/// With `par_cores`: each recording worker on the first logical processor of
/// its core, the siblings a set of their own for our prepare, completion and
/// compute-queue threads (`SOTC_PAR_HELPERS`, 0; `thread::dedicate_core`):
/// those took ~27 ms a frame of the title's four logical processors (the
/// Shrine, run 20261107-142245) while the workers' cores idled 71% of the
/// time; `par_soft` gave the siblings to every thread of the title's set.
pub const PAR_HELPERS: usize = 325;
/// A mirror binding whose window part changed elsewhere stays served when
/// every page of its own range is current and its blocks were checked for
/// the required epoch (`SOTC_VBIND_PAGES`; `Renderer::vcache_bind_ex`): the
/// part generations are 64 KiB wide, and the title's CPU writes beside a
/// binding sent it through a fill that found nothing to copy (STATUS gap 7,
/// the validation census of 2026-11-07).
pub const VBIND_PAGES: usize = 326;
/// The texture upload estimate's readiness answers (`ready_local`,
/// `ready_bases`) count for every command whose required epoch they meet,
/// not only in the CPU epoch they were made in (`SOTC_EST_EPOCH`;
/// `Renderer::texture_upload_estimate`): compute doorbells start half the
/// CPU epochs without changing what a draw requires, and the estimate was
/// 2.7% of the graphics thread (the Shrine, run 20261107-142245).
pub const EST_EPOCH: usize = 327;
/// The graphics CP forwards GPU writes from a recording worker's device ring
/// while the worker has not opened the batch that reuses their segment
/// (`SOTC_FWD_FOREIGN`; `Renderer::foreign_copy_intact`): its open batch
/// reaches the GPU before any worker batch opened later. Without it such a
/// fill waits for the write-back: colossus 13 10-18 ms a second at ~0.75-
/// 0.95 ms each (forward reason 6, run 20261107-163314).
pub const FWD_FOREIGN: usize = 328;
/// Ring copies forward an older batch's GPU writes from its device-ring
/// copies while those are intact (`SOTC_UPLOAD_LATE`; `tune late_fwd` for
/// the mirror's fills already): 36-byte copies in the per-frame region
/// waited 0.3-1.3 ms for such a batch to land, a 92-byte written copy 3-6
/// ms (colossus 7, run 20261107-163314).
pub const UPLOAD_LATE: usize = 329;
/// Ring copies (`upload_guest_ex`, the BAR ring's uploads) wait for an
/// in-flight batch's end-of-pipe writes over their range -- labels,
/// timestamps, occlusion dumps the CPU performs at the batch's completion,
/// which no device copy holds -- as the mirror's fills do (forward reason
/// 3); 0: only write-backs and in-place writes are waited for, as before
/// 2026-11-07 (`SOTC_UPLOAD_ACTIONS`; census `UPLOAD_ACTIONS`).
pub const UPLOAD_ACTIONS: usize = 330;
/// While other renderers record in parallel (`render::shared_fine`), a
/// texture's CPU passes over its guest memory -- the hash that decides an
/// upload, the read and detile of the upload itself -- run without the
/// shared memory model and image state (`SOTC_TEX_UNLOCKED`, 1; textures of
/// `render::TEX_UNLOCK_MIN` bytes and more). Streaming at riding speed the
/// workers' 2048x2048 BC reads took 3-7 ms each with the image state held:
/// the graphics CP waited 34-57 ms for it in frames of 120-270 ms (run
/// 20261107-201020, `timeline hitch 120`).
pub const TEX_UNLOCKED: usize = 331;
/// GPU detiling reads a texture's guest data from its host-ring copy itself
/// (`SOTC_DETILE_RING_SRC`, 1; `render::guest_surface_source`) instead of a
/// device-ring copy of it, which took as much of the device ring again as
/// the detiled result: a recording worker's draw binding three new 2048x2048
/// BC textures (5.4 MB each) overflowed its 32 MiB segment even after the
/// retry in a fresh batch, and the third was detiled on the CPU, 3-7 ms with
/// the image state held (368 times in a flight, run 20261107-214057's log).
pub const DETILE_RING_SRC: usize = 332;
/// Array textures' changed layers detiled on the GPU (`SOTC_GPU_TEX_LAYERS`,
/// 1; `Renderer::gpu_texture_layers`), only those slices staged; 0: on the
/// CPU (`upload_texture_layers`), as before -- the streamed 85.6 MiB BC3
/// array's 4-12 changed layers took the graphics CP ~5 ms each, ~120 times
/// a flight (run 20261107-204557).
pub const GPU_TEX_LAYERS: usize = 333;
/// Diagnostic (`SOTC_FWD_VERIFY`, 0): every ring copy that took an older
/// batch's device-ring copy by an `upload_late` forward is compared, when
/// its batch completes, with what that batch's write-back read from the same
/// device copy (`render::fwd_verify_complete`): a difference means the source
/// was not intact when forwarded (`Renderer::dev_copy_intact`).
pub const FWD_VERIFY: usize = 334;
/// Direct maps' aliasing check by the physical-range index (`SOTC_ALIAS_INDEX`,
/// 1; `mem::MemState::dphys`) instead of a pass over every mapping under the
/// mappings held alone: that pass was most of the title's slow
/// `sceKernelBatchMap` calls while riding (run 20261108-024638). 0: the pass.
pub const ALIAS_INDEX: usize = 335;
/// Unmapped host ranges of `decommit_async_kib` (256) KiB and more decommitted
/// by a thread of their own (`SOTC_DECOMMIT_ASYNC`, 0; `mem::decommit_thread`),
/// a piece at a time: the title's unmaps return without the kernel's decommit
/// (its slow `sceKernelBatchMap` calls were half decommits while riding, a
/// 16 MiB unmap 15 ms); a commit over a queued range decommits its part first.
/// Off: with it and 256 KiB pieces the graphics thread's slow write-watch
/// queries in decommit seconds were unchanged (10.8 against 10.5 ms a second)
/// and colossus 7's leg no better (52 against 27 stutters; that leg varies
/// 27-52 between runs alike), the thread on the title's processors (runs
/// 20261108-033310, -034354). Again with the thread on the polling core,
/// the queue let go during each piece and an unmap's adjacent ranges merged
/// (run 20261108-133828): the title's decommit phase 14-33 against 171-337
/// ms a leg, the pieces 98% on CPU (the title's own decommits 75-85% waiting
/// for a processor), but stutters and our slow write-watch queries level.
pub const DECOMMIT_ASYNC: usize = 336;
pub const DECOMMIT_ASYNC_KIB: usize = 337;
/// Decommits in pieces of this many KiB (`SOTC_DECOMMIT_PIECE_KIB`, 0: one
/// call; measured with `decommit_async` at 256, see there): the kernel's other callers -- page faults, our write-watch
/// queries -- get the address space between them (`mem::decommit_pieces`).
pub const DECOMMIT_PIECE_KIB: usize = 338;
/// Write-watch queries timed by their thread's CPU too (`SOTC_WW_CYCLES`, 0;
/// diagnostic: two QueryThreadCycleTime calls a query): a slow query that
/// used little CPU waited (for the address space, or for a processor).
pub const WW_CYCLES: usize = 339;
/// Pending fast clears and reloads from guest memory taken in program order
/// (`SOTC_META_ORDER`, 1; `render::apply_meta_clears`, `refresh_from_guest`):
/// a recording worker meeting one stops its chunk there and the graphics CP
/// takes it in order. 0 (A/B only): the first renderer to meet it takes it --
/// a later chunk's worker cleared the sun cascades after an earlier chunk had
/// drawn into them, one frame in ~10 lit as if no shadow fell (2026-11-08).
pub const META_ORDER: usize = 340;
/// The texture upload estimate re-checks a CPU-sourced texture whose check
/// in this CPU epoch is due (`SOTC_EST_VALIDATE`, 1; `render::
/// texture_upload_estimate`): the write tracker answers as the lookup would,
/// and an unchanged texture counts nothing -- every texture of a draw was
/// counted at each new CPU epoch, a terrain draw's 67 MiB more than a
/// recording worker's whole 43 MiB segment: 5-12% of the workers' chunks
/// stopped there, their rest recorded and prepared by the graphics CP.
pub const EST_VALIDATE: usize = 341;
/// End-of-pipe writes (EVENT_WRITE_EOP, RELEASE_MEM) stay inside parallel
/// runs (`SOTC_PAR_EOP`, 0; `cp::run_commands`): a recording worker queues
/// those of its chunk and submits them with its batch at its turn, after the
/// chunk's work -- they cut colossus 5's graphics queue into runs of 2-3
/// commands, 74% of its commands too few to split (LOG 2026-11-08 evening).
/// Off: replays at colossus 5 0.931 the graphics thread, but live +3.8% there
/// and +6.3% at colossus 13 -- the waits after those writes keep the runs
/// short, and the labels reach their waiters later (run 20261108-180238).
pub const PAR_EOP: usize = 342;
/// Recording workers free the objects they retired (their own linear copies
/// for GPU detiling, staging buffers, descriptor sets) once the batches
/// using them completed, at each of their submissions (`SOTC_WORKER_FREE`,
/// 1; `render::Renderer::submit_batch`); 0: never, as before 2026-11-08 --
/// 290 MiB of VRAM in 74 such buffers after a riding flight and eight
/// upload bursts (run 20261108-195110).
pub const WORKER_FREE: usize = 343;
/// Image blocks under half used whose images are all uploaded CPU-sourced
/// textures are emptied by moving those images into fuller blocks -- a new
/// image and a GPU copy each, at most `MOVE_IMAGES_PER_PASS` a pass under VRAM
/// pressure once the blocks' free ranges hold `MOVE_HOLES_MIN` -- so the
/// emptied blocks are released (`SOTC_BLOCK_MOVE`; `render::move_sparse_blocks`).
/// `block_drain` empties blocks only by evicting their images, which come
/// back as uploads.
pub const BLOCK_MOVE: usize = 344;
/// Frames (at up to `render::EVICT_AGE_FPS`, time above it) a texture may
/// go unused at VRAM pressure 1 (70-85% of the budget, the image blocks' free
/// ranges counted free) before it is evicted (`SOTC_EVICT_AGE1`; 600 = 75 s
/// is `render::EVICT_AGE[1]`).
pub const EVICT_AGE1: usize = 345;
/// Image blocks drain (`block_drain`: their images evicted together) once
/// their images are idle for the textures' age rather than the overall
/// pressure's (`SOTC_DRAIN_TEX_AGE`; 0: the pressure's -- 3.75-15 s while
/// riding at pressure 2-3).
pub const DRAIN_TEX_AGE: usize = 346;
/// Top levels of a new BC texture uploaded in later frames once a frame's
/// first uploads passed `mip_defer_free` MiB (`SOTC_MIP_DEFER`, levels: 2; 0 off;
/// `render::mip_defer_levels`): its views clamp to the levels there
/// (VK_EXT_image_view_min_lod) until `mip_complete_mib` MiB a frame of deferred
/// levels arrive (`render::complete_partial`). Streaming bursts of ~700 MB held
/// the GPU 154-194 ms on this laptop's PCIe Gen3 x8 link.
pub const MIP_DEFER: usize = 347;
/// `mip_defer`: a frame's first-upload MiB before textures' top levels wait
/// (`SOTC_MIP_DEFER_FREE`).
pub const MIP_DEFER_FREE: usize = 348;
/// `mip_defer`: deferred levels' MiB uploaded a frame (`SOTC_MIP_COMPLETE_MIB`).
pub const MIP_COMPLETE_MIB: usize = 349;
/// `mip_defer`: the completion budget times this while at most one batch is
/// in flight at the flip (`SOTC_MIP_COMPLETE_IDLE_X`; 1: no boost).
pub const MIP_COMPLETE_IDLE_X: usize = 350;
/// Sparse buffers for VRAM mirror windows made ahead on a thread of their own
/// (`SOTC_SPARSE_AHEAD`, 1; `gpu::sparsepool`): making one took 1-2.5 ms on the
/// recording thread that needed a new window.
pub const SPARSE_AHEAD: usize = 351;
/// Textures' images made without the shared state while other renderers
/// record (`SOTC_IMG_UNLOCKED`; `render::init_image_as`): 0.7-2.4 ms each for
/// 2048x2048 BC textures with the image state held.
pub const IMG_UNLOCKED: usize = 352;
/// An older batch's writes that all lie in live mirror windows forwarded from
/// those windows as they are now (`SOTC_FWD_OLD_MIRROR`, 0: an experiment;
/// `render::mirror_forwards_keep`): colossus 15's copy-ins waited ~300 ms a
/// second for such write-backs (LOG 2026-11-09).
pub const FWD_OLD_MIRROR: usize = 353;
/// Upscaling's texture LOD bias (`gpu::upscale::lod_bias`): this percent
/// of log2(render / output) -- -1 level at 50% -- added to the pixel
/// shaders' implicit-LOD texture reads (`Spec::lod_bias`), as the vendors'
/// guides ask, so textures keep the output size's detail; 0 none. Read when
/// a shader is translated: set before the session's first frames.
pub const UPS_LOD_BIAS: usize = 354;
/// The title's particle systems with no placed instance within their LOD
/// fade distance for this many frames have their emitters left out of
/// UpdateSimulation's five dispatch steps (`particles.rs`; 0 off): they
/// spawn nothing there, and their particles have died by then (1800: 30 s
/// at 60 fps; the systems seen idle held none after 1,187 frames). The
/// Shrine 2026-11-09: 23 of 51 systems, ~220 dispatches a frame, frames
/// -6 to -7% standing and walking.
pub const PARTICLE_SKIP: usize = 355;
/// `particle_skip` also counts as idle the systems in range none of whose
/// live instances can spawn (each one's no-spawn flag set: the enqueue
/// kernels test it with the weight; `particles::spawners`), 0 range only.
pub const PARTICLE_FLAGS: usize = 356;
/// Measurement only (`SOTC_SKIP_CS`, 0): the dispatches of the compute
/// shader at this address are not recorded (decimal; e.g. the title's
/// pattern copy kernel, its instance-data copies) -- what they cost.
pub const SKIP_CS: usize = 357;
/// The title's instance-data copies that bring their destination the bytes
/// it already holds are left out, but for one every this many frames per
/// destination (`instcopy.rs`; `SOTC_COPY_SKIP`, 60; 0 off): ~98% of
/// colossus 13's ~1,100 a frame, ~93% of the Shrine's ~200. Colossus 13
/// 2026-11-09: standing -10.5% (median 47.7 -> 42.7 ms), walking -11.6%,
/// colossus 12 (~180 a frame) level. LOG 2026-11-09 night, later.
pub const COPY_SKIP: usize = 358;
/// Measurement only (`SOTC_SKIP_MARKER`, 0): the draws and dispatches under
/// the title marker whose name hashes to this (`render::marker_hash`;
/// control `markerhash <name>`) are not recorded -- with replays, what a
/// marker group costs (the frame is then wrong).
pub const SKIP_MARKER: usize = 359;
/// While other renderers record in parallel, a mirror fill that must wait
/// for write-backs in flight over the pages it copies in lets go of the
/// shared state for the wait and makes the binding again after it
/// (`render::vcache_bind_ex`; `SOTC_FILL_UNLOCKED`). Held through it, the
/// other renderers waited as long: colossus 15 2026-11-10, ~45 such waits a
/// second of ~3 ms, a recording worker parked in them 14% of its time
/// holding the memory model, the graphics CP waiting for it 17.7%.
pub const FILL_UNLOCKED: usize = 360;
/// Read-only mirror bindings (index data, read bindings) need only their
/// own bytes current: writes in flight on their pages that cannot be
/// forwarded but lie outside the binding are left out, those pages copied
/// in for the binding and left not current (`render::mirror_forwards_need`;
/// `SOTC_FILL_PARTIAL`). Colossus 15: ~50 fills a second had waited ~3 ms
/// for 20-byte indirect arguments on their index data's pages.
pub const FILL_PARTIAL: usize = 361;
/// A release of one of the title's pooled handles whose released flag is
/// set already is left out (`handlepool.rs`; `SOTC_HANDLE_ONCE`, 1): pushed
/// onto the release list again, a handle whose memory its owner may reuse
/// corrupted the list -- the crashes at colossus 11 (2026-10-24,
/// 2026-11-11); a material teardown released one twice 2 minutes after a
/// jump there (run 20261111-143908).
pub const HANDLE_ONCE: usize = 362;
/// While recording workers record in parallel, a mirror binding over pages
/// a later chunk's open batch copied in copies those pages in again in its
/// own batch -- ahead of the later chunk's in GPU order, from the same guest
/// memory -- and takes the rest of the binding from the mirror as current
/// (`render::vcache_bind_ex`, `later_force`; `SOTC_LATER_FILL`, 1). Without it
/// the binding is uploaded whole from guest memory: colossus 15 2026-11-11,
/// ~1,000 a second, mostly 34-574 KiB read bindings for one shared page,
/// whose uploads read back what the lazy write-back held in their other
/// pages and made those ranges eager for good. With it there: ~7 page
/// copy-ins a frame instead of ~200 uploads, read-only upload bytes -36%,
/// replays' pixels as without it (2026-11-11 evening, LOG).
pub const LATER_FILL: usize = 363;
/// A lazy range an eager write-back of marked pages lands on none of --
/// the title's sub-ranges inside a larger written binding, its marks
/// elsewhere -- stays lazy and protected: no readback, not removed; that
/// write-back's own extent is then not tracked (entries stay disjoint)
/// (`lazywb::before_write`, `after_write`; `SOTC_LAZY_UNTOUCHED`).
/// Colossi 15, 13 and 7 2026-11-11: 34 of 42 sampled readbacks under eager
/// write-backs were such, every held range's data in the write-back's own
/// window at the same offsets. Off: walking, readback time the Shrine -69%,
/// colossus 15 +28% (the title then writes kept ranges itself), at most
/// ~0.15 ms a frame either way (LOG 2026-11-11 late evening).
pub const LAZY_UNTOUCHED: usize = 364;
/// Diagnostic (`SOTC_WB_LOST`, 0): CPU writes that eager write-backs
/// overwrite -- each written-back page kept as it was right after our last
/// copy into it, compared at the next one (`gpu::wblost`; SOTC_PERF report).
pub const WB_LOST: usize = 365;
/// A frame's flip -- the title's flip event, its flip count and buffer --
/// waits until the GPU has completed the batches submitted with it, as the
/// console flips once the GPU is past the frame (`SOTC_FLIP_WAIT`, 0;
/// `videoout`). Without it the title hears of a flip once our CP has only
/// recorded the frame. Measured 2026-11-12 against `tune wb_lost`'s counts:
/// no change (those are program order), frames level -- off.
pub const FLIP_WAIT: usize = 366;
/// A written copy (a buffer a shader writes through a device-ring copy of
/// it) is written back by the bytes that differ from the data uploaded for
/// it, not whole: the title's CPU writes to other bytes of the range made
/// while the batch was in flight stay (`SOTC_WB_EXACT`; the write-back data
/// gets ring space of its own beside the upload). The Shrine 2026-11-12:
/// 9% of written-copy bytes differ; `tune wb_lost`'s counts of that kind
/// stayed (they are program-order reuse, see `wb_diff`).
pub const WB_EXACT: usize = 367;
/// Page-marked write-backs merged by dword (`SOTC_WB_DIFF`, 0): a range is
/// copied in VRAM when its batch first binds it written; at the batch's end
/// the copy-out kernel marks the dwords that differ from that copy and
/// passes their earlier values; a page the CPU changed since is merged --
/// a changed dword lands only where the guest still holds its earlier value
/// (else the CPU wrote it after the GPU work was recorded, which wins, as on
/// the console where that work ran right after submission) -- and keeps its
/// write-watch bit so the mirror takes the CPU's bytes. 2026-11-12: pages
/// merged the Shrine 0, colossus 15 ~22 a second (~20,800 dwords the CPU's
/// value won) -- the precise measure; costs ~20% there (3.6 GB/s of
/// snapshots and their barriers: 15.76 against 19.71 fps), so off.
pub const WB_DIFF: usize = 368;
/// Breadcrumbs: each batch's first command writes its batch number to a
/// host-visible buffer, its prologue's first command and its last command
/// too (`render::crumb`); stall reports read them beside the timestamps --
/// whether the GPU entered a batch that shows none (2026-11-12: recording
/// workers' batches that never began while later ones ran). Three 4-byte
/// fills a batch (`SOTC_CRUMBS`, 1; 0 off).
pub const CRUMBS: usize = 369;
/// Recording workers' batches go in the next submission on the main queue,
/// in the same vkQueueSubmit (`SOTC_PAR_MERGE`, 1; `rec::Held`): every device
/// loss since 2026-11-10 had the workers' own submissions held below the API
/// while graphics batches submitted after them ran. A held batch completes
/// with the taking submission's fence; it goes on its own before a sparse
/// bind, for a drain, or after `par_merge_us` microseconds without one
/// (`SOTC_PAR_MERGE_US`, 1000).
pub const PAR_MERGE: usize = 370;
pub const PAR_MERGE_US: usize = 371;
/// With `par_merge`: at a parallel run's end the graphics CP submits a batch
/// of its own -- an empty one if none is open -- to take the chunks' held
/// batches at once (`SOTC_PAR_MERGE_CARRY`, 1; `render::carry_held`).
pub const PAR_MERGE_CARRY: usize = 372;
/// A streamed texture whose finest levels the title left unmapped (its
/// descriptor's BASE_LEVEL above 0 over reserved memory: most of SotC's
/// 2048x2048 textures stand at their second level) is taken as the texture
/// of its resident levels -- its image holds those alone, where it held
/// levels from 0 whose top, never sampled, was uploaded as zeros (75% of a
/// texture's bytes for one level). Only where the resident levels' layout in
/// the chain is that of a texture of their size, level by level, and no
/// GPU-written image stands at the base (`SOTC_TEX_RESIDENT`, 0: off since
/// 2026-11-12 -- with it textures took ~1.5 GiB less VRAM and first uploads
/// carried no zero levels (95% of their bytes had been views starting above
/// level 0), but frame replays against full chains differed beyond the
/// scene's noise and two device losses came in its first hour of play;
/// LOG 2026-11-12 evening; `render::resident_tsharp`).
pub const TEX_RESIDENT: usize = 373;
/// A streamed texture's top levels the title left unmapped (its descriptor's
/// BASE_LEVEL b above 0 over a reserved base page) are not uploaded: its
/// image keeps every level and its views as before, the upload starts at
/// level b (`render::unmapped_top_levels`; no view clamp -- the descriptor
/// views from level b on --, the image notes them, `skipped_top`). They were
/// uploaded as zeros -- 95% of
/// the first-upload bytes of a 105-minute soak were such textures, 75% of a
/// 2048x2048 texture's bytes for one level. An image viewed from above its
/// skipped levels later -- they came in -- is uploaded again whole
/// (`SOTC_TEX_SKIP_TOP`, 1; 0: every level, as before).
pub const TEX_SKIP_TOP: usize = 374;
/// Streamed textures whose top levels the title left unmapped (as
/// `tex_skip_top` finds them) are sparse-resident images: the whole mip chain
/// and its views as before -- sampling unchanged --, memory bound only to
/// the levels mapped and the mip tail (2048x2048 BC: 1.4 of 5.4 MiB with
/// level 0 unmapped; ~1.5 GiB of textures in play, LOG 2026-11-12 evening).
/// Levels mapped later are bound before they are uploaded; binds go to a
/// queue of their own in the recorder's order (on the main queue each one
/// idled the GPU 0.3-1 ms: it waited for the work before it), and a later
/// main-queue submission waits for one not done yet
/// (`render::Renderer::sparse_bind_levels`, `vk::Ctx::bind_image_sparse`;
/// `SOTC_TEX_SPARSE`; needs sparseResidencyImage2D, SOTC_SPARSE_IMAGES=0 off).
/// -1 (default): on where the device-local budget is under 6.5 GiB, off on
/// larger cards (walks' worst frames 10-40 ms higher with it on this 8 GB
/// laptop, `render::tex_sparse_on`); 0 off, 1 on.
pub const TEX_SPARSE: usize = 375;
/// With `tex_sparse`: sparse textures of the shapes lately asked for made
/// ahead by a thread of their own, levels 1.. and the mip tail bound in
/// groups of 8 by one call on the bind queue; a new texture takes one and
/// needs no bind, inline ones bind from level 1 too (`texpool`; needs the
/// bind queue; `SOTC_TEX_SPARSE_AHEAD`).
pub const TEX_SPARSE_AHEAD: usize = 376;
/// The mirror block pool's empty chunks freed under VRAM pressure (1); 0
/// keeps them as free blocks -- a test for the device losses under
/// mirror-block churn (the stress losses of 2026-11-14 came 1-38 s after
/// a chunk was freed); 2 frees only chunks empty for 20 s
/// (`SOTC_MIRROR_CHUNK_FREE`).
pub const MIRROR_CHUNK_FREE: usize = 377;
/// With batch marks: each prologue operation followed by a barrier and a
/// breadcrumb (the last one completed, for a loss's report); 0 leaves them
/// out -- the timing of the stress losses' sessions; 2 the breadcrumb
/// alone, no barrier (how far the GPU got, the operations not serialized)
/// (`SOTC_PRO_MARKS`).
pub const PRO_MARKS: usize = 378;
/// Fast-clear metadata that the parked compute context's open batch writes
/// (the title clears a target's CMASK with a dispatch right before drawing
/// to it): that batch goes to the GPU at once, without a wait, so the GPU
/// path decides the clear with the write in flight -- instead of the CPU
/// path submitting and waiting for it, ~2 ms a frame while riding
/// (2026-11-14; `SOTC_META_PARKED`).
pub const META_PARKED: usize = 379;
/// Each batch-prologue operation (uploads, copy-ins, forwards, bitmap
/// fills) completes before the next starts: a transfer barrier behind each.
/// The device losses of 2026-11-14 stood at a prologue's closing barrier with
/// every operation issued and one never completing; with the operations
/// serialized the stress mode (`mirror_trim 2`) ran 3.6 hours without a
/// loss (m8, m11, m12) where it lost one about every 45 minutes without.
/// Cost: the Shrine level, colossus 15 +2% (in-run rounds). 1 by default
/// (`SOTC_PRO_SERIAL`).
pub const PRO_SERIAL: usize = 380;
/// Fast-clear metadata (CMASK/HTILE) smaller than a mirror binding (64 KiB)
/// with no mirror window over it: the metadata check and fills over
/// metadata make the window, as larger bindings do. Without it the title's
/// clear fill of a target's CMASK ran as a shader into a ring copy, and the
/// check before the next draw found no binding for the GPU path: the CPU
/// path submitted the batch and waited for it, ~2 ms each, dozens a second
/// while riding (a 256x128 R8 target, 2026-11-14). With the window the
/// fill is done in place and its value known. 1 by default
/// (`SOTC_META_WINDOW`).
pub const META_WINDOW: usize = 381;
/// Runs without a window present one 64x64 image a flip to a swapchain that
/// is never shown (`vk::present::headless_present`, adapted from another port
///  port): without any present the driver left the desktop's RTX 4090 at
/// P3-P5 (1,155-1,545 MHz of 2,760) in headless runs, and the presenter's
/// starvation check (`batch_idle_starved`) saw a window taking no frames, so
/// headless runs batched as over Remote Desktop. 1 by default
/// (`SOTC_HEADLESS_PRESENT`); 0: nothing presented, as until 2026-11-21.
pub const HEADLESS_PRESENT: usize = 382;
/// Device-memory chunks for the sparse mirror windows' block pool kept ready
/// by the `GPU-chunks` thread (`gpu::sparsepool::take_chunk`; `SOTC_CHUNK_AHEAD`,
/// 8; 0: each chunk allocated where the pool runs out, as until 2026-11-22):
/// a chunk took 1-3 ms on the recording thread under the memory model's lock,
/// ~100 a riding leg in bursts.
pub const CHUNK_AHEAD: usize = 383;
/// Frames (at up to `render::EVICT_AGE_FPS`, time above it) a texture may go
/// unused at VRAM pressure 0 (below 70% of the budget) before it is evicted
/// (`SOTC_EVICT_AGE0`, 5400 = ~11 minutes, as `render::EVICT_AGE[0]`; 0:
/// none evicted for age at pressure 0). On the desktop's 24 GiB a warm riding
/// pass made ~230 aged textures again (legs revisited 10-15 minutes apart,
/// VRAM ~20% used): each a new image and an upload, some with the shared
/// state held (LOG 2026-11-22 late morning).
pub const EVICT_AGE0: usize = 384;
/// The read guard's waits for the GPU (record-time reads of guest memory a
/// pending GPU write covers: shader preparation's descriptors and scalar
/// loads, the engine's copy parameters) let go of the shared state first
/// while other renderers record (`SOTC_GUARD_UNLOCKED`; 0: held through the
/// wait, as before): the caller prepares again after such a wait, taking it
/// anew. In riding's slow draws the graphics CP held the memory model in 8.4
/// of its 9.4% of samples waiting for the GPU there, the workers waiting for
/// it (run 20261122-112737).
pub const GUARD_UNLOCKED: usize = 385;
/// The native renderer's frame limit in frames a second (`SOTC_FPS`; 0: the title's own, `frame_cap`): any number, for
/// comparing the game at several rates (`bytime`).
pub const FPS: usize = 386;
/// The game is told that each frame lasts exactly 1/n s, whatever it takes (`SOTC_PRETEND`; 0: as measured): the same
/// scene by the game's own clock at any rate (`bytime::PRETEND`, read at the start).
pub const PRETEND: usize = 387;
/// The physics, the game's countdowns and its automation step by the frame's real length, at most so many milliseconds
/// (`SOTC_PHYSICS_STEP`, 34: about the console's 30 fps mode; 0: by the display's interval, as the game does; `bytime`).
pub const PHYSICS_STEP: usize = 388;
/// The pads sampled so many times a second of the game's time (`SOTC_INPUT_HZ`, 60; 0: once a frame, as the game does; `bytime`).
pub const INPUT_HZ: usize = 389;
/// Waits of the game's tasks for n > 1 frames last n frames at so many a second of the game's time (`SOTC_FRAME_WAITS`, 60; 0: n frames;
/// `bytime`).
pub const FRAME_WAITS: usize = 390;
/// (Trial, off) the temporal anti-aliasing's shares set as if its history lasted as long as at so many frames a second (`SOTC_AA_HZ`, 0: as the game does; `bytime`).
pub const AA_HZ: usize = 391;
/// The exposure's ring of brightness takes one value per 1/n s of the game's time (`SOTC_EXPOSURE_HZ`, 60; 0: one a frame; `bytime`).
pub const EXPOSURE_HZ: usize = 392;
/// The game's job workers (`SOTC_JOB_WORKERS`, read at the start; 0: the game's 4; it has room for 6, but with 6 long runs stuck
/// loading; `bytime::workers`).
pub const JOB_WORKERS: usize = 393;
/// The game's frame step quantized to whole multiples of 1/120 s, the rest carried to later frames, as on the console
/// (`SOTC_STEP_QUANTUM=1`, read at the start; 0, the default: each frame's real step; `bytime::QUANTIZE`).
pub const STEP_QUANTUM: usize = 394;
/// Memory the renderer lets go is deleted at most so many times a second of real time, as at 30 frames a second (`SOTC_FREE_HZ`, 30;
/// 0: at every frame's end, as the game does; `bytime::FLUSH`).
pub const FREE_HZ: usize = 395;
/// The game's loading screen held, with the native renderer, while compute programs it loaded aren't made yet (`SOTC_HOLD_LOADING`,
/// 1: those earlier runs dispatched, every one where there is no such list; 2: every compute program; 3: the other programs'
/// translations and parts too; 0: never, the world shows when the game has loaded it; `native::hold`).
pub const HOLD_LOADING: usize = 396;
/// The longest a loading screen is held so, in seconds (`SOTC_HOLD_CAP`, 300).
pub const HOLD_CAP: usize = 397;

const TABLE: [(&str, &str, i64); 398] = [
    ("inbatch", "SOTC_INBATCH_WAITS", 1),
    ("batch_max", "SOTC_BATCH_MAX", 128),
    ("batch_idle", "SOTC_BATCH_IDLE", 64),
    ("vcache", "SOTC_VCACHE", 1),
    ("gpu_textures", "SOTC_GPU_TEXTURES", 1),
    ("elide_ext", "SOTC_ELIDE_EXT", 11),
    ("evict", "SOTC_EVICT", 1),
    ("clipdist", "SOTC_CLIP_DIST", 1),
    ("occl", "SOTC_OCCL", 1),
    ("ftz", "SOTC_FTZ", 1),
    ("tess", "SOTC_TESS", 1),
    ("early_tex", "SOTC_EARLY_TEX", 1),
    ("dma_gpu", "SOTC_DMA_GPU", 1),
    ("bar_sgpr", "SOTC_BAR_SGPR", 0),
    ("coalesce", "SOTC_COALESCE", 1),
    ("ww_blocks", "SOTC_WW_BLOCKS", 1),
    ("gpu_indirect", "SOTC_GPU_INDIRECT", 1),
    ("meta_gpu", "SOTC_META_GPU", 1),
    ("pass_barrier", "SOTC_PASS_BARRIER", 1),
    ("mirror_gpu_stamps", "SOTC_MIRROR_GPU_STAMPS", 0),
    ("dyn_loads", "SOTC_DYN_LOADS", 1),
    ("vcache_read_min_kib", "SOTC_VCACHE_READ_MIN_KIB", 16),
    ("depth_load_view", "SOTC_DEPTH_LOAD_VIEW", 1),
    ("elide_utility", "SOTC_ELIDE_UTILITY", 1),
    ("vcache_write_min_kib", "SOTC_VCACHE_WRITE_MIN_KIB", 16),
    ("vcache_gpu_reads", "SOTC_VCACHE_GPU_READS", 0),
    ("lazy_wb", "SOTC_LAZY_WB", 1),
    ("cp_wait_notify", "SOTC_CP_WAIT_NOTIFY", 1),
    ("depth_copy_cs", "SOTC_DEPTH_COPY_CS", 1),
    ("upload_reuse", "SOTC_UPLOAD_REUSE", 1),
    ("bar_uploads", "SOTC_BAR_UPLOADS", 0),
    ("index_mirror", "SOTC_INDEX_MIRROR", 1),
    ("cp_sync_view", "SOTC_CP_SYNC_VIEW", 1),
    ("evict_small", "SOTC_EVICT_SMALL", 2),
    ("dispatch_hazards", "SOTC_DISPATCH_HAZARDS", 1),
    ("bits_arena", "SOTC_BITS_ARENA", 0),
    ("cpu_watch", "SOTC_CPU_WATCH", 1),
    ("image_pool", "SOTC_IMAGE_POOL", 1),
    ("wait_timer_keep", "SOTC_WAIT_TIMER_KEEP", 1),
    ("wb_lock_bump", "SOTC_WB_LOCK_BUMP", 1),
    ("lock_fair", "SOTC_LOCK_FAIR", 0),
    ("cross_waits", "SOTC_CROSS_WAITS", 0),
    ("indirect_draw_gpu", "SOTC_INDIRECT_DRAW_GPU", 1),
    ("vbind_cache", "SOTC_VBIND_CACHE", 1),
    ("prologue", "SOTC_PROLOGUE", 1),
    ("prepare_unlocked", "SOTC_PREPARE_UNLOCKED", 1),
    ("devcopy_reads", "SOTC_DEVCOPY_READS", 0),
    ("chain_written", "SOTC_CHAIN_WRITTEN", 1),
    ("skip_cmds", "SOTC_SKIP_CMDS", 0),
    ("recorder", "SOTC_RECORDER", 1),
    ("rec_batch", "SOTC_REC_BATCH", 64),
    ("prefetch", "SOTC_PREFETCH", 0),
    ("async_copies", "SOTC_ASYNC_COPIES", 1),
    ("vbind_parts", "SOTC_VBIND_PARTS", 1),
    ("prep_ahead", "SOTC_PREP_AHEAD", 1),
    ("decoded_cp", "SOTC_DECODED_CP", 0),
    ("prep_priority", "SOTC_PREP_PRIORITY", 0),
    ("ww_filter", "SOTC_WW_FILTER", 1),
    ("hoist_copyins", "SOTC_HOIST_COPYINS", 1),
    ("copy_inline", "SOTC_COPY_INLINE", 0),
    ("title_sync", "SOTC_TITLE_SYNC", 1),
    ("push_desc", "SOTC_PUSH_DESC", 1),
    ("delay_gfx_ns", "SOTC_DELAY_GFX_NS", 0),
    ("delay_cs_ns", "SOTC_DELAY_CS_NS", 0),
    ("ww_log", "SOTC_WW_LOG", 0),
    ("ww_bulk", "SOTC_WW_BULK", 0),
    ("copy_spin_us", "SOTC_COPY_SPIN_US", 150),
    ("target_cache", "SOTC_TARGET_CACHE", 1),
    ("dma_reg_bulk", "SOTC_DMA_REG_BULK", 1),
    ("desc_templates", "SOTC_DESC_TEMPLATES", 1),
    ("tex_cache", "SOTC_TEX_CACHE", 1),
    ("perf_hot", "SOTC_PERF_HOT", 1),
    ("dma_reg_last", "SOTC_DMA_REG_LAST", 1),
    ("rec_spin_us", "SOTC_REC_SPIN_US", 150),
    ("vbind_part_kib", "SOTC_VBIND_PART_KIB", 64),
    ("yield_queues", "SOTC_YIELD_QUEUES", 0),
    ("sema_wake", "SOTC_SEMA_WAKE", 1),
    ("mutex_spins", "SOTC_MUTEX_SPINS", 4000),
    ("spin_pauses", "SOTC_SPIN_PAUSES", 1),
    ("hrt_spin", "SOTC_HRT_SPIN", -1),
    ("gfx_core", "SOTC_GFX_CORE", -2),
    ("gfx_core_soft", "SOTC_GFX_CORE_SOFT", 1),
    ("cs_core", "SOTC_CS_CORE", -1),
    ("shadow_load_view", "SOTC_SHADOW_LOAD_VIEW", 0),
    ("zero_groups", "SOTC_ZERO_GROUPS", 0),
    ("arm_after", "SOTC_ARM_AFTER", 8),
    ("ring_bytes_ahead", "SOTC_RING_BYTES_AHEAD", 1),
    ("vbind_recheck", "SOTC_VBIND_RECHECK", 1),
    ("hz_dedupe", "SOTC_HZ_DEDUPE", 1),
    ("frame_cap", "SOTC_FRAME_CAP", -1),
    ("attach_once", "SOTC_ATTACH_ONCE", 3),
    ("early_eop", "SOTC_EARLY_EOP", 0),
    ("cs_ctx", "SOTC_CS_CTX", 0),
    ("cs_inst", "SOTC_CS_INST", 0),
    ("early_release", "SOTC_EARLY_RELEASE", 0),
    ("cs_route", "SOTC_CS_ROUTE", 1),
    ("upload_xbatch", "SOTC_UPLOAD_XBATCH", 0),
    ("scan_index", "SOTC_SCAN_INDEX", 1),
    ("tex_memo", "SOTC_TEX_MEMO", -1),
    ("shader_stats", "SOTC_SHADER_STATS", 0),
    ("memo_base", "SOTC_MEMO_BASE", 1),
    ("page_marks", "SOTC_PAGE_MARKS", 3),
    ("hoist_fwd", "SOTC_HOIST_FWD", 1),
    ("guest_prio", "SOTC_GUEST_PRIO", 256),
    ("rev_db", "SOTC_REV_DB", 0),
    ("rev_ab", "SOTC_REV_AB", 0),
    ("ngs2_compat", "SOTC_NGS2_COMPAT", 0),
    ("pipe_async", "SOTC_PIPE_ASYNC", -1),
    ("pipe_ahead", "SOTC_PIPE_AHEAD", 1),
    ("ngs2_ftz", "SOTC_NGS2_FTZ", 1),
    ("ps4_fpu", "SOTC_PS4_FPU", 1),
    ("ngs2_idle", "SOTC_NGS2_IDLE", 1),
    ("pipe_manifest", "SOTC_PIPE_MANIFEST", 1),
    ("new_shaders", "SOTC_NEW_SHADERS", -1),
    ("ngs2_vec", "SOTC_NGS2_VEC", 1),
    ("ngs2_threads", "SOTC_NGS2_THREADS", 1),
    ("pipe_lookup1", "SOTC_PIPE_LOOKUP1", 1),
    ("pool_local", "SOTC_POOL_LOCAL", 1),
    ("dry_words", "SOTC_DRY_WORDS", 1),
    ("pool_cap", "SOTC_POOL_CAP", 8192),
    ("stream_copies", "SOTC_STREAM_COPIES", 0),
    ("same_state", "SOTC_SAME_STATE", 1),
    ("block_stamps", "SOTC_BLOCK_STAMPS", 1),
    ("vbind_fast", "SOTC_VBIND_FAST", 1),
    ("wb_ranges", "SOTC_WB_RANGES", 1),
    ("surface_memo", "SOTC_SURFACE_MEMO", 1),
    ("tex_memo_first", "SOTC_TEX_MEMO_FIRST", 1),
    ("ngs2_fades", "SOTC_NGS2_FADES", 3),
    ("ngs2_rev8", "SOTC_NGS2_REV8", 3),
    ("ccd_split", "SOTC_CCD_SPLIT", -1),
    ("slot_fence", "SOTC_SLOT_FENCE", 1),
    ("lazy_hold", "SOTC_LAZY_HOLD", 1),
    ("gpu_volumes", "SOTC_GPU_VOLUMES", 1),
    ("lazy_big_kib", "SOTC_LAZY_BIG_KIB", 0),
    ("image_blocks", "SOTC_IMAGE_BLOCKS", 1),
    ("mem_shared", "SOTC_MEM_SHARED", 1),
    ("lazy_skip", "SOTC_LAZY_SKIP", 1),
    ("ring_prefetch", "SOTC_RING_PREFETCH", 1),
    ("ring_segs", "SOTC_RING_SEGS_TUNE", 0),
    ("cpu_copy_max", "SOTC_CPU_COPY_MAX", 0),
    ("mouse_direct", "SOTC_MOUSE_DIRECT", 1),
    ("ww_pretend", "SOTC_WW_PRETEND", 0),
    ("dring_segs", "SOTC_DRING_SEGS_TUNE", 0),
    ("fill_log", "SOTC_FILL_LOG", 100),
    ("page_seqs_small", "SOTC_PAGE_SEQS_SMALL", 1),
    ("prefetch_next", "SOTC_PREFETCH_NEXT", 1),
    ("cs_on_gfx", "SOTC_CS_ON_GFX", 1),
    ("cs_defer_us", "SOTC_CS_DEFER_US", 8000),
    ("pm4_capture", "SOTC_PM4_CAPTURE", 0),
    ("ww_round_log", "SOTC_WW_ROUND_LOG", 0),
    ("readback_kib", "SOTC_READBACK_KIB", 256),
    ("barycentric", "SOTC_BARYCENTRIC", 1),
    ("pos_w_clip", "SOTC_POS_W_CLIP", 1),
    ("wave_mode", "SOTC_WAVE_MODE", 1),
    ("mutex_yields", "SOTC_MUTEX_YIELDS", 0),
    ("depth_equal", "SOTC_DEPTH_EQUAL", 0),
    ("wave_ballot", "SOTC_WAVE_BALLOT", 1),
    ("indirect_force", "SOTC_INDIRECT_FORCE", 0),
    ("cmp_filter", "SOTC_CMP_FILTER", 0),
    ("fwd_pieces", "SOTC_FWD_PIECES", 1),
    ("depth_ro", "SOTC_DEPTH_RO", 1),
    ("reload_all", "SOTC_RELOAD_ALL", 0),
    ("wave_mbcnt", "SOTC_WAVE_MBCNT", 1),
    ("structured", "SOTC_STRUCTURED", 1),
    ("lds_lockstep", "SOTC_LDS_LOCKSTEP", 1),
    ("wave_loops", "SOTC_WAVE_LOOPS", 1),
    ("lod_stats", "SOTC_LOD_STATS", 1),
    ("lod_level", "SOTC_LOD_LEVEL", 2),
    ("reconverge", "SOTC_RECONVERGE", 1),
    ("early_z", "SOTC_EARLY_Z", 1),
    ("reg_cache", "SOTC_REG_CACHE", 1),
    ("ring_est", "SOTC_RING_EST", 1),
    ("fiber_stacks", "SOTC_FIBER_STACKS", 1),
    ("evict_images", "SOTC_EVICT_IMAGES", 1),
    ("guard_exact", "SOTC_GUARD_EXACT", 1),
    ("arm_split", "SOTC_ARM_SPLIT", 0),
    ("gpu_sloads", "SOTC_GPU_SLOADS", 0),
    ("prep_indirect", "SOTC_PREP_INDIRECT", 1),
    ("job_idle", "SOTC_JOB_IDLE", 4),
    ("cpu_pattern_max", "SOTC_CPU_PATTERN_MAX", 4096),
    ("bind_memo", "SOTC_BIND_MEMO", 1),
    ("bind_memo_min_ns", "SOTC_BIND_MEMO_MIN_NS", 0),
    ("page_cache", "SOTC_PAGE_CACHE", 1),
    ("salt", "SOTC_SPIRV_SALT", 0),
    ("pipe_cache_max_mib", "SOTC_PIPE_CACHE_MAX_MIB", 384),
    ("compile_prio", "SOTC_COMPILE_PRIO", 1),
    ("pipe_burst", "SOTC_PIPE_BURST", -1),
    ("copy_any_image", "SOTC_COPY_ANY_IMAGE", 0),
    ("cpu_copy_min", "SOTC_CPU_COPY_MIN", 1024),
    ("spirv_pack", "SOTC_SPIRV_PACK", 1),
    ("trans_cache", "SOTC_TRANS_CACHE", 1),
    ("ww_unmapped", "SOTC_WW_UNMAPPED", 1),
    ("slots", "SOTC_SLOTS", 6),
    ("uniform_lanes", "SOTC_UNIFORM_LANES", 1),
    ("dry_map_check", "SOTC_DRY_MAP_CHECK", 0),
    ("prep_early", "SOTC_PREP_EARLY", 0),
    ("stale_diag", "SOTC_STALE_DIAG", 0),
    ("sub_trace", "SOTC_SUB_TRACE", 0),
    ("lazy_carve", "SOTC_LAZY_CARVE", 1),
    ("lazy_source", "SOTC_LAZY_SOURCE", 1),
    ("arm_tracked", "SOTC_ARM_TRACKED", 1),
    ("cp_tsc", "SOTC_CP_TSC", 1),
    ("lazy_index", "SOTC_LAZY_INDEX", 1),
    ("gather8", "SOTC_GATHER8", 1),
    ("ww_clock", "SOTC_WW_CLOCK", 1),
    ("cs_stop_every", "SOTC_CS_STOP_EVERY", 16),
    ("late_fwd", "SOTC_LATE_FWD", 1),
    ("tex_layers", "SOTC_TEX_LAYERS", 1),
    ("evict_targets", "SOTC_EVICT_TARGETS", 1),
    ("mirror_trim", "SOTC_MIRROR_TRIM", 1),
    ("evict_target", "SOTC_EVICT_TARGET", 80),
    ("alloc_fullest", "SOTC_ALLOC_FULLEST", 1),
    ("block_drain", "SOTC_BLOCK_DRAIN", 1),
    ("mirror_chunk_mib", "SOTC_MIRROR_CHUNK_MIB", 4),
    ("image_classes", "SOTC_IMAGE_CLASSES", 1),
    ("lazy_discard", "SOTC_LAZY_DISCARD", 1),
    ("job_wake", "SOTC_JOB_WAKE", 1),
    ("prep_loose_indirect", "SOTC_PREP_LOOSE_INDIRECT", 1),
    ("prep_pos", "SOTC_PREP_POS", 1),
    ("prep_catch_up", "SOTC_PREP_CATCH_UP", 1),
    ("cs_prep_ahead", "SOTC_CS_PREP_AHEAD", 1),
    ("memo_any_ctx", "SOTC_MEMO_ANY_CTX", 0),
    ("keep_declined", "SOTC_KEEP_DECLINED", 1),
    ("fill_log_us", "SOTC_FILL_LOG_US", 1000),
    ("arm_strike_max", "SOTC_ARM_STRIKE_MAX", 6),
    ("prep_lead", "SOTC_PREP_LEAD", 0),
    ("ww_bridge", "SOTC_WW_BRIDGE", 4),
    ("lazy_unlocked", "SOTC_LAZY_UNLOCKED", 0),
    ("lazy_small_kib", "SOTC_LAZY_SMALL_KIB", 256),
    ("lazy_own_free", "SOTC_LAZY_OWN_FREE", 0),
    ("vcache_held_reads", "SOTC_VCACHE_HELD_READS", 0),
    ("lazy_eager_source", "SOTC_LAZY_EAGER_SOURCE", 0),
    ("lazy_retry", "SOTC_LAZY_RETRY", 256),
    ("shared_fine", "SOTC_SHARED_FINE", 0),
    ("cs_memo", "SOTC_CS_MEMO", 0),
    ("rt_visible", "SOTC_RT_VISIBLE", 1),
    ("follow", "SOTC_FOLLOW", 1),
    ("follow_prep", "SOTC_FOLLOW_PREP", 1),
    ("cs_images", "SOTC_CS_IMAGES", 0),
    ("spec_probe", "SOTC_SPEC_PROBE", 0),
    ("zc_keep", "SOTC_ZC_KEEP", 1),
    ("par_census", "SOTC_PAR_CENSUS", 0),
    ("par", "SOTC_PAR", -1),
    ("par_min", "SOTC_PAR_MIN", 128),
    ("guard_regions", "SOTC_GUARD_REGIONS", 1),
    ("par_dispatches", "SOTC_PAR_DISPATCHES", 0),
    ("par_runs", "SOTC_PAR_RUNS", -1),
    ("par_oplog", "SOTC_PAR_OPLOG", 0),
    ("par_serial", "SOTC_PAR_SERIAL", 0),
    ("par_stop_after", "SOTC_PAR_STOP_AFTER", 0),
    ("zc_chunks", "SOTC_ZC_CHUNKS", 1),
    ("mem_keep", "SOTC_MEM_KEEP", 0),
    ("ana_cache", "SOTC_ANA_CACHE", 1),
    ("img_fast", "SOTC_IMG_FAST", 1),
    ("stale_fast", "SOTC_STALE_FAST", 1),
    ("copy_help", "SOTC_COPY_HELP", 1),
    ("layout_cache", "SOTC_LAYOUT_CACHE", 1),
    ("module_on_worker", "SOTC_MODULE_ON_WORKER", 1),
    ("async_destroy", "SOTC_ASYNC_DESTROY", 1),
    ("lazy_rb_queue", "SOTC_LAZY_RB_QUEUE", 1),
    ("hold_gate", "SOTC_HOLD_GATE", 1),
    ("close_copies", "SOTC_CLOSE_COPIES", 0),
    ("spirv_lazy", "SOTC_SPIRV_LAZY", 0),
    ("lazy_split", "SOTC_LAZY_SPLIT", 0),
    ("lazy_covered", "SOTC_LAZY_COVERED", 0),
    ("lazy_moved", "SOTC_LAZY_MOVED", 0),
    ("bind_after_copies", "SOTC_BIND_AFTER_COPIES", 1),
    ("lazy_dead_window", "SOTC_LAZY_DEAD_WINDOW", 0),
    ("aniso", "SOTC_ANISO", -1),
    ("ups_jitter", "SOTC_UPS_JITTER", 0),
    ("ups_mv", "SOTC_UPS_MV", 0),
    ("evict_strikes", "SOTC_EVICT_STRIKES", 1),
    ("prep_par_progress", "SOTC_PREP_PAR_PROGRESS", 1),
    ("par_weight", "SOTC_PAR_WEIGHT", 0),
    ("shared_spin_ns", "SOTC_SHARED_SPIN_NS", 100000),
    ("mark_light", "SOTC_MARK_LIGHT", 1),
    ("par_spin_ns", "SOTC_PAR_SPIN_NS", 50000),
    ("vbind_clock", "SOTC_VBIND_CLOCK", 1),
    ("delay_cp_ns", "SOTC_DELAY_CP_NS", 0),
    ("delay_worker_ns", "SOTC_DELAY_WORKER_NS", 0),
    ("par_cores", "SOTC_PAR_CORES", -1),
    ("par_bytes", "SOTC_PAR_BYTES", 64),
    ("poll_core", "SOTC_POLL_CORE", -1),
    ("par_check", "SOTC_PAR_CHECK", 0),
    ("par_soft", "SOTC_PAR_SOFT", 0),
    ("wait_submitted", "SOTC_WAIT_SUBMITTED", 1),
    ("wait_spin_ns", "SOTC_WAIT_SPIN_NS", 50000),
    ("loop_mark", "SOTC_LOOP_MARK", 0),
    ("repeat_stat", "SOTC_REPEAT_STAT", 0),
    ("batch_marks", "SOTC_BATCH_MARKS", 0),
    ("multi_draw", "SOTC_MULTI_DRAW", 1),
    ("par_scan", "SOTC_PAR_SCAN", 1),
    ("delay_rec_ns", "SOTC_DELAY_REC_NS", 0),
    ("cp_idle_us", "SOTC_CP_IDLE_US", 2000),
    ("usleep_yield", "SOTC_USLEEP_YIELD", 8),
    ("fast_alloc", "SOTC_FAST_ALLOC", 1),
    ("args_trust", "SOTC_ARGS_TRUST", 1),
    ("wb_census", "SOTC_WB_CENSUS", 0),
    ("flip_first", "SOTC_FLIP_FIRST", 1),
    ("complete_spin_us", "SOTC_COMPLETE_SPIN_US", 0),
    ("hle_trace", "SOTC_HLE_TRACE", 1),
    ("batch_low", "SOTC_BATCH_LOW", 0),
    ("par_breaks", "SOTC_PAR_BREAKS", 0),
    ("copyin_hash", "SOTC_COPYIN_HASH", 0),
    ("par_pred", "SOTC_PAR_PRED", 1),
    ("lazy_scan_run", "SOTC_LAZY_SCAN_RUN", 3),
    ("lazy_hot_max", "SOTC_LAZY_HOT_MAX", 32),
    ("detile_mirror", "SOTC_DETILE_MIRROR", 0),
    ("store_changed", "SOTC_STORE_CHANGED", 1),
    ("par_fast_scan", "SOTC_PAR_FAST_SCAN", 1),
    ("par_adapt", "SOTC_PAR_ADAPT", 1),
    ("prep_skip_chunks", "SOTC_PREP_SKIP_CHUNKS", 1),
    ("skip_queue", "SOTC_SKIP_QUEUE", 0),
    ("present_off", "SOTC_PRESENT_OFF", 0),
    ("slot_spin_us", "SOTC_SLOT_SPIN_US", 200),
    ("batch_idle_starved", "SOTC_BATCH_IDLE_STARVED", 256),
    ("pipe_share", "SOTC_PIPE_SHARE", 1),
    ("pipe_ready", "SOTC_PIPE_READY", 1),
    ("evict_holes", "SOTC_EVICT_HOLES", 1),
    ("lazy_first_kib", "SOTC_LAZY_FIRST_KIB", 0),
    ("slot_release", "SOTC_SLOT_RELEASE", 1),
    ("label_wake", "SOTC_LABEL_WAKE", 1),
    ("cs_pipe_ahead", "SOTC_CS_PIPE_AHEAD", 0),
    ("gpu_tex_own", "SOTC_GPU_TEX_OWN", 1),
    ("job_streak", "SOTC_JOB_STREAK", 1),
    ("par_helpers", "SOTC_PAR_HELPERS", 0),
    ("vbind_pages", "SOTC_VBIND_PAGES", 1),
    ("est_epoch", "SOTC_EST_EPOCH", 0),
    ("fwd_foreign", "SOTC_FWD_FOREIGN", 0),
    ("upload_late", "SOTC_UPLOAD_LATE", 0),
    ("upload_actions", "SOTC_UPLOAD_ACTIONS", 1),
    ("tex_unlocked", "SOTC_TEX_UNLOCKED", 1),
    ("detile_ring_src", "SOTC_DETILE_RING_SRC", 1),
    ("gpu_tex_layers", "SOTC_GPU_TEX_LAYERS", 1),
    ("fwd_verify", "SOTC_FWD_VERIFY", 0),
    ("alias_index", "SOTC_ALIAS_INDEX", 1),
    ("decommit_async", "SOTC_DECOMMIT_ASYNC", 0),
    ("decommit_async_kib", "SOTC_DECOMMIT_ASYNC_KIB", 256),
    ("decommit_piece_kib", "SOTC_DECOMMIT_PIECE_KIB", 0),
    ("ww_cycles", "SOTC_WW_CYCLES", 0),
    ("meta_order", "SOTC_META_ORDER", 1),
    ("est_validate", "SOTC_EST_VALIDATE", 1),
    ("par_eop", "SOTC_PAR_EOP", 0),
    ("worker_free", "SOTC_WORKER_FREE", 1),
    ("block_move", "SOTC_BLOCK_MOVE", 1),
    ("evict_age1", "SOTC_EVICT_AGE1", 600),
    ("drain_tex_age", "SOTC_DRAIN_TEX_AGE", 0),
    ("mip_defer", "SOTC_MIP_DEFER", 2),
    ("mip_defer_free", "SOTC_MIP_DEFER_FREE", 32),
    ("mip_complete_mib", "SOTC_MIP_COMPLETE_MIB", 16),
    ("mip_complete_idle_x", "SOTC_MIP_COMPLETE_IDLE_X", 1),
    ("sparse_ahead", "SOTC_SPARSE_AHEAD", 1),
    ("img_unlocked", "SOTC_IMG_UNLOCKED", 0),
    ("fwd_old_mirror", "SOTC_FWD_OLD_MIRROR", 0),
    ("ups_lod_bias", "SOTC_UPS_LOD_BIAS", 100),
    ("particle_skip", "SOTC_PARTICLE_SKIP", 1800),
    ("particle_flags", "SOTC_PARTICLE_FLAGS", 0),
    ("skip_cs", "SOTC_SKIP_CS", 0),
    ("copy_skip", "SOTC_COPY_SKIP", 60),
    ("skip_marker", "SOTC_SKIP_MARKER", 0),
    ("fill_unlocked", "SOTC_FILL_UNLOCKED", 1),
    ("fill_partial", "SOTC_FILL_PARTIAL", 1),
    ("handle_once", "SOTC_HANDLE_ONCE", 1),
    ("later_fill", "SOTC_LATER_FILL", 1),
    ("lazy_untouched", "SOTC_LAZY_UNTOUCHED", 0),
    ("wb_lost", "SOTC_WB_LOST", 0),
    ("flip_wait", "SOTC_FLIP_WAIT", 0),
    ("wb_exact", "SOTC_WB_EXACT", 0),
    ("wb_diff", "SOTC_WB_DIFF", 0),
    ("crumbs", "SOTC_CRUMBS", 1),
    ("par_merge", "SOTC_PAR_MERGE", 1),
    ("par_merge_us", "SOTC_PAR_MERGE_US", 1000),
    ("par_merge_carry", "SOTC_PAR_MERGE_CARRY", 1),
    ("tex_resident", "SOTC_TEX_RESIDENT", 0),
    ("tex_skip_top", "SOTC_TEX_SKIP_TOP", 1),
    ("tex_sparse", "SOTC_TEX_SPARSE", -1),
    ("tex_sparse_ahead", "SOTC_TEX_SPARSE_AHEAD", 1),
    ("mirror_chunk_free", "SOTC_MIRROR_CHUNK_FREE", 1),
    ("pro_marks", "SOTC_PRO_MARKS", 1),
    ("meta_parked", "SOTC_META_PARKED", 0),
    ("pro_serial", "SOTC_PRO_SERIAL", 1),
    ("meta_window", "SOTC_META_WINDOW", 1),
    ("headless_present", "SOTC_HEADLESS_PRESENT", 1),
    ("chunk_ahead", "SOTC_CHUNK_AHEAD", 8),
    ("evict_age0", "SOTC_EVICT_AGE0", 5400),
    ("guard_unlocked", "SOTC_GUARD_UNLOCKED", 0),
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
    ("hold_cap", "SOTC_HOLD_CAP", 300),
];
const UNSET: i64 = i64::MIN;
static VALUES: [AtomicI64; TABLE.len()] = [const { AtomicI64::new(UNSET) }; TABLE.len()];

/// (Inlined: one relaxed load where it is read. As a call it was ~3% of the
/// graphics thread at Gaius - hot paths read tunables per page and per
/// binding, and codegen units do not inline across modules unasked; run
/// 20261027-072402.)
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

/// A tunable's value by name (None: no such tunable).
pub fn value(name: &str) -> Option<i64> {
    TABLE.iter().position(|t| t.0 == name).map(get)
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
