//! Programs and pipelines.

use super::resources::{compare, vk_format};
use super::{Garbage, Gpu, err};
use crate::{Blend, Format, FormatClass, PipelineDesc, Topology};
use ash::vk;
use std::sync::Arc;

pub struct Module {
    gpu: &'static Gpu,
    /// The device's object for it; null when it was let go (`let_go`).
    raw: parking_lot::Mutex<vk::ShaderModule>,
    /// Which of the pipeline caches keeps what is made of it (a hash of its words: the same in every run).
    pub(crate) shard: usize,
    /// Where its words can be had again.
    again: Option<Words>,
}
type Words = Box<dyn Fn() -> Option<Vec<u32>> + Send + Sync>;

impl Module {
    /// Its words can be had again: it may be let go between its uses.
    pub fn with_words(mut self, f: impl Fn() -> Option<Vec<u32>> + Send + Sync + 'static) -> Module {
        self.again = Some(Box::new(f));
        self
    }
    /// Nothing is made of it for now. Pipelines don't need it once they are made, and the driver keeps a copy of its words as long
    /// as it lives: some 16,000 programs of a game came to 1.6 GB (2026-12-23). It is made again when it is needed.
    pub fn let_go(&self) {
        if self.again.is_some() {
            let raw = std::mem::take(&mut *self.raw.lock());
            // SAFETY: whoever makes something of it holds the lock (`held`).
            unsafe { self.gpu.dev.destroy_shader_module(raw, None) };
        }
    }
    /// The device's object, there as long as this is held.
    fn held(&self) -> Result<parking_lot::MutexGuard<'_, vk::ShaderModule>, String> {
        let mut g = self.raw.lock();
        if *g == vk::ShaderModule::null() {
            let w = self.again.as_ref().and_then(|f| f()).ok_or("a program's words can't be had again")?;
            *g = self.gpu.raw_module(&w)?;
        }
        Ok(g)
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        // SAFETY: pipelines don't need their modules once made.
        unsafe { self.gpu.dev.destroy_shader_module(*self.raw.get_mut(), None) };
    }
}

pub struct Pipeline {
    gpu: &'static Gpu,
    pub(crate) raw: vk::Pipeline,
    pub(crate) compute: bool,
    /// What it was joined from: the interface has that live as long.
    parts: Vec<Arc<Part>>,
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Pipeline(self.raw, std::mem::take(&mut self.parts)));
    }
}

/// A part of pipelines, made before what it is joined with is known (`Caps::parts`).
pub struct Part {
    gpu: &'static Gpu,
    raw: vk::Pipeline,
}

impl Drop for Part {
    fn drop(&mut self) {
        // SAFETY: pipelines joined from it hold it; none is ever recorded itself.
        unsafe { self.gpu.dev.destroy_pipeline(self.raw, None) };
    }
}

type Lib = vk::GraphicsPipelineLibraryFlagsEXT;

fn factor(f: u8) -> vk::BlendFactor {
    use vk::BlendFactor as F;
    match f {
        1 => F::ZERO,
        2 => F::ONE,
        3 => F::SRC_COLOR,
        4 => F::ONE_MINUS_SRC_COLOR,
        5 => F::SRC_ALPHA,
        6 => F::ONE_MINUS_SRC_ALPHA,
        7 => F::DST_ALPHA,
        8 => F::ONE_MINUS_DST_ALPHA,
        9 => F::DST_COLOR,
        10 => F::ONE_MINUS_DST_COLOR,
        11 => F::SRC_ALPHA_SATURATE,
        14 => F::CONSTANT_COLOR,
        15 => F::ONE_MINUS_CONSTANT_COLOR,
        16 => F::SRC1_COLOR,
        17 => F::ONE_MINUS_SRC1_COLOR,
        18 => F::SRC1_ALPHA,
        19 => F::ONE_MINUS_SRC1_ALPHA,
        // (Beyond Direct3D 11's: the console's constant alpha and its complement, its 19 and 20.)
        20 => F::CONSTANT_ALPHA,
        21 => F::ONE_MINUS_CONSTANT_ALPHA,
        _ => F::ONE,
    }
}

pub(crate) fn topology(t: Topology) -> vk::PrimitiveTopology {
    match t {
        Topology::Points => vk::PrimitiveTopology::POINT_LIST,
        Topology::Lines => vk::PrimitiveTopology::LINE_LIST,
        Topology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        Topology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
        Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        Topology::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
    }
}

fn operation(o: u8) -> vk::BlendOp {
    match o {
        2 => vk::BlendOp::SUBTRACT,
        3 => vk::BlendOp::REVERSE_SUBTRACT,
        4 => vk::BlendOp::MIN,
        5 => vk::BlendOp::MAX,
        _ => vk::BlendOp::ADD,
    }
}

fn blend(b: &Blend) -> vk::PipelineColorBlendAttachmentState {
    vk::PipelineColorBlendAttachmentState {
        blend_enable: b.enable as u32,
        src_color_blend_factor: factor(b.color[0]),
        dst_color_blend_factor: factor(b.color[1]),
        color_blend_op: operation(b.color[2]),
        src_alpha_blend_factor: factor(b.alpha[0]),
        dst_alpha_blend_factor: factor(b.alpha[1]),
        alpha_blend_op: operation(b.alpha[2]),
        color_write_mask: vk::ColorComponentFlags::from_raw(b.mask as u32 & 15),
    }
}

/// Graphics pipelines and parts made quickly (found in a cache) and slowly (compiled), and their microseconds.
pub static MADE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
/// The same by kind (whole, vertex input, before the rasterizer, pixel program, targets and blending), found and compiled each.
pub static KINDS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

impl Gpu {
    pub fn module(&'static self, spirv: &[u32]) -> Result<Module, String> {
        let raw = self.raw_module(spirv)?;
        let shard = spirv.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, w| (h ^ *w as u64).wrapping_mul(0x100_0000_01b3)) as usize % super::CACHES;
        Ok(Module { gpu: self, raw: parking_lot::Mutex::new(raw), shard, again: None })
    }
    fn raw_module(&self, spirv: &[u32]) -> Result<vk::ShaderModule, String> {
        // `GPU_COLD=1` (or 2): as on a first start. No cache, the driver's own included, knows these words (the third one says
        // which tool made them, nothing else).
        static COLD: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        let cold = COLD.get_or_init(|| std::env::var("GPU_COLD").is_ok_and(|v| v == "1" || v == "2").then(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_secs() as u32)));
        let mut marked = Vec::new();
        let spirv = match cold {
            Some(n) if spirv.len() > 5 => {
                marked.extend_from_slice(spirv);
                marked[2] = *n;
                &marked[..]
            }
            _ => spirv,
        };
        // SAFETY: the words come from this port's own translators, checked by the validator in development.
        err("program", unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None) })
    }

    /// `lanes`: how many have to run together (0: whatever the device likes).
    pub fn compute(&'static self, m: &Module, lanes: u32) -> Result<Pipeline, String> {
        let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(lanes);
        let raw = m.held()?;
        let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(*raw).name(c"main");
        if lanes != 0 && self.caps.lanes.0 != self.caps.lanes.1 && (self.caps.lanes.0..=self.caps.lanes.1).contains(&lanes) {
            stage = stage.push_next(&mut size);
        }
        // (NVIDIA makes them no faster when asked not to optimize, `DISABLE_OPTIMIZATION`: 72.9 against 73.5 ms each for every 25th
        // compute program of the game with no cache knowing them, 2026-12-22.)
        let mut info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout);
        let at: *mut vk::ComputePipelineCreateInfo = &mut info;
        let cache = if self.binaries.is_some() { vk::PipelineCache::null() } else { self.cache(m.shard) };
        // SAFETY: the create info above.
        let next = unsafe { &raw mut (*at).p_next };
        let mut run = move |extra: u64| {
            // SAFETY: the create info above, alive through the call.
            let mut i = unsafe { *at };
            let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(i.flags.as_raw() as u64 | extra));
            if extra != 0 {
                f2.p_next = i.p_next;
                i.p_next = &f2 as *const _ as *const std::ffi::c_void;
            }
            // SAFETY: plain object creation.
            unsafe { self.dev.create_compute_pipelines(cache, &[i], None) }.map(|p| p[0]).map_err(|e| e.1)
        };
        let p = match &self.binaries {
            // SAFETY: as above.
            Some(b) => unsafe { b.made(at as *const std::ffi::c_void, next, &mut run) },
            None => run(0),
        };
        Ok(Pipeline { gpu: self, raw: p.map_err(|e| format!("compute pipeline: {e}"))?, compute: true, parts: vec![] })
    }

    /// A whole pipeline, made in one piece.
    pub fn graphics(&'static self, d: &PipelineDesc) -> Result<Pipeline, String> {
        Ok(Pipeline { gpu: self, raw: self.make(d, None)?, compute: false, parts: vec![] })
    }

    /// The topology, made ready for pipelines to be joined from parts (programs fetch their vertices themselves).
    pub fn part_input(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::VERTEX_INPUT_INTERFACE))? })
    }
    /// The programs before the rasterizer, with the size of patches, wireframe and the clamping of depth.
    pub fn part_front(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::PRE_RASTERIZATION_SHADERS))? })
    }
    /// The pixel program (or that there is none).
    pub fn part_pixel(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::FRAGMENT_SHADER))? })
    }
    /// The targets' formats, samples and blending.
    pub fn part_output(&'static self, d: &PipelineDesc) -> Result<Part, String> {
        Ok(Part { gpu: self, raw: self.make(d, Some(Lib::FRAGMENT_OUTPUT_INTERFACE))? })
    }
    /// One pipeline of the four kinds of part, there at once. (Not kept in the cache for the next run: joining again costs
    /// microseconds, and with every pipeline joined the cache grew to gigabytes.) `bindable`: it may be in a set of pipelines
    /// the device changes between itself (`Caps::generated`).
    pub fn join(&'static self, parts: [Arc<Part>; 4], bindable: bool) -> Result<Pipeline, String> {
        let raw = parts.each_ref().map(|p| p.raw);
        let mut l = vk::PipelineLibraryCreateInfoKHR::default().libraries(&raw);
        let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(super::generated::BINDABLE));
        let mut info = [vk::GraphicsPipelineCreateInfo::default().layout(self.layout).push_next(&mut l)];
        if bindable && self.caps.generated {
            info[0] = info[0].push_next(&mut f2);
        }
        // SAFETY: plain object creation.
        let p = unsafe { self.dev.create_graphics_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|e| format!("joined pipeline: {}", e.1))?;
        Ok(Pipeline { gpu: self, raw: p[0], compute: false, parts: parts.into() })
    }

    /// `part`: which part alone, None for a whole pipeline. What doesn't belong to a part is ignored by the interface's rules.
    fn make(&self, d: &PipelineDesc, part: Option<Lib>) -> Result<vk::Pipeline, String> {
        let has = |l: Lib| part.is_none_or(|p| p == l);
        let (mut stages, mut held) = (Vec::new(), Vec::new());
        // (The programs' specialization constants, where values are given: one word each, numbered from 0.)
        let words: Vec<u8> = d.vertex_constants.iter().flat_map(|w| w.to_le_bytes()).collect();
        let entries: Vec<_> = (0..d.vertex_constants.len() as u32).map(|i| vk::SpecializationMapEntry { constant_id: i, offset: 4 * i, size: 4 }).collect();
        let constants = vk::SpecializationInfo::default().map_entries(&entries).data(&words);
        for (m, s, of) in [
            (d.vertex, vk::ShaderStageFlags::VERTEX, Lib::PRE_RASTERIZATION_SHADERS),
            (d.pixel, vk::ShaderStageFlags::FRAGMENT, Lib::FRAGMENT_SHADER),
        ] {
            if let (Some(m), true) = (m, has(of)) {
                let raw = m.held()?;
                let mut x = vk::PipelineShaderStageCreateInfo::default().stage(s).module(*raw).name(c"main");
                if s == vk::ShaderStageFlags::VERTEX && !entries.is_empty() {
                    x = x.specialization_info(&constants);
                }
                stages.push(x);
                held.push(raw);
            }
        }
        let vi = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology(d.topology));
        let vp = vk::PipelineViewportStateCreateInfo::default();
        let rs = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(if d.wireframe && self.caps.wide_fill { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
            .depth_clamp_enable(d.clamp_depth)
            .rasterizer_discard_enable(d.undrawn)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::from_raw(d.samples.max(1) as u32)).alpha_to_coverage_enable(d.alpha_to_coverage);
        let ds = vk::PipelineDepthStencilStateCreateInfo::default().max_depth_bounds(1.0);
        let n = d.colors.iter().rposition(|f| *f != Format::NONE).map_or(0, |i| i + 1);
        let formats: Vec<_> = d.colors[..n].iter().map(|&f| vk_format(f)).collect();
        let blends: Vec<_> = (0..n).map(|i| if d.colors[i] == Format::NONE { Default::default() } else { blend(&d.blend[i]) }).collect();
        let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
        use vk::DynamicState as D;
        let dynamic = [
            D::VIEWPORT_WITH_COUNT,
            D::SCISSOR_WITH_COUNT,
            D::CULL_MODE,
            D::FRONT_FACE,
            D::PRIMITIVE_TOPOLOGY,
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
            D::DEPTH_BIAS_ENABLE,
            D::DEPTH_BIAS,
            D::BLEND_CONSTANTS,
            D::DEPTH_CLAMP_ENABLE_EXT,
        ];
        // (The last one only where the device has it.)
        let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic[..dynamic.len() - !self.caps.dynamic_clamp as usize]);
        let depth = vk_format(d.depth);
        let stencil = if d.depth.class() == FormatClass::DepthStencil { depth } else { vk::Format::UNDEFINED };
        let mut ri = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(depth).stencil_attachment_format(stencil);
        let mut lib = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(part.unwrap_or_default());
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vi)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rs)
            .multisample_state(&ms)
            .depth_stencil_state(&ds)
            .color_blend_state(&cb)
            .dynamic_state(&dy)
            .layout(self.layout)
            .push_next(&mut ri);
        if part.is_some() {
            // (Joined without link-time optimization only: nothing more is kept for it.)
            info = info.flags(vk::PipelineCreateFlags::LIBRARY_KHR).push_next(&mut lib);
        }
        let at: *mut vk::GraphicsPipelineCreateInfo = &mut info;
        let shard = d.vertex.or(d.pixel).map_or(0, |m| m.shard);
        let cache = if self.binaries.is_some() { vk::PipelineCache::null() } else { self.cache(shard) };
        // SAFETY: the create info above.
        let next = unsafe { &raw mut (*at).p_next };
        let run = move |extra: u64| {
            // SAFETY: the create info above, alive through the call.
            let mut i = unsafe { *at };
            let mut f2 = vk::PipelineCreateFlags2CreateInfoKHR::default().flags(vk::PipelineCreateFlags2KHR::from_raw(i.flags.as_raw() as u64 | extra));
            if extra != 0 {
                f2.p_next = i.p_next;
                i.p_next = &f2 as *const _ as *const std::ffi::c_void;
            }
            // SAFETY: plain object creation.
            unsafe { self.dev.create_graphics_pipelines(cache, &[i], None) }.map(|p| p[0]).map_err(|e| e.1)
        };
        let t = std::time::Instant::now();
        // (A pipeline that may be in a set the device changes between itself: a flag of the second kind.)
        let bindable = if d.bindable && part.is_none() && self.caps.generated { super::generated::BINDABLE } else { 0 };
        let mut run = move |extra: u64| run(extra | bindable);
        let p = match &self.binaries {
            // SAFETY: as above.
            Some(b) => unsafe { b.made(at as *const std::ffi::c_void, next, &mut run) },
            None => run(0),
        };
        // (Under 5 ms the driver found it in a cache; over, it compiled.)
        let us = t.elapsed().as_micros() as u64;
        let k = if us < 5000 { 0 } else { 1 };
        MADE[k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        MADE[2 + k].fetch_add(us, std::sync::atomic::Ordering::Relaxed);
        let kind = match part {
            None => 0,
            Some(l) if l == Lib::VERTEX_INPUT_INTERFACE => 1,
            Some(l) if l == Lib::PRE_RASTERIZATION_SHADERS => 2,
            Some(l) if l == Lib::FRAGMENT_SHADER => 3,
            Some(_) => 4,
        };
        KINDS[kind * 2 + k].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        p.map_err(|e| format!("{}: {e}", if part.is_some() { "part of a pipeline" } else { "pipeline" }))
    }
}

pub(crate) fn stencil_op(o: u8) -> vk::StencilOp {
    use vk::StencilOp as S;
    // Direct3D 11's order, less one.
    [S::KEEP, S::ZERO, S::REPLACE, S::INCREMENT_AND_CLAMP, S::DECREMENT_AND_CLAMP, S::INVERT, S::INCREMENT_AND_WRAP, S::DECREMENT_AND_WRAP][o as usize & 7]
}

pub(crate) fn compare_index(i: u8) -> vk::CompareOp {
    compare(crate::Compare::from_index(i as u32))
}
