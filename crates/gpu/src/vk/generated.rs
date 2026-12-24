//! Commands the device makes itself from lists in its own memory (`VK_EXT_device_generated_commands`): each entry of a list
//! (a "sequence") changes to a pipeline of one set, sets the push constants, binds an index buffer and draws as many indexed
//! draws as it says. What makes the lists, and leaves out what would draw nothing, is the caller's program on the device.
//!
//! The extension is newer than the bindings (ash 0.38): its structures, numbers and functions are written out here from
//! Khronos' header (Vulkan-Headers, `include/vulkan/vulkan_core.h`, header version 372; Apache-2.0 OR MIT).

use super::{Gpu, err, pipeline::Pipeline};
use ash::vk;
use std::ffi::{CStr, c_void};

pub(crate) const NAME: &CStr = c"VK_EXT_device_generated_commands";
/// `VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT`, `...PropertiesEXT`.
pub(crate) const FEATURES: i32 = 1000572000;
pub(crate) const PROPERTIES: i32 = 1000572001;
const MEMORY_INFO: i32 = 1000572002;
const SET_INFO: i32 = 1000572003;
const COMMANDS_INFO: i32 = 1000572004;
const LAYOUT_INFO: i32 = 1000572006;
const LAYOUT_TOKEN: i32 = 1000572007;
const WRITE_PIPELINE: i32 = 1000572008;
const SET_PIPELINE_INFO: i32 = 1000572010;
/// `VK_PIPELINE_CREATE_2_INDIRECT_BINDABLE_BIT_EXT`: a pipeline that may be in a set.
pub(crate) const BINDABLE: u64 = 0x40_0000_0000;
/// `VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`.
pub(crate) const PREPROCESS_USAGE: u64 = 0x8000_0000;
/// `VK_PIPELINE_STAGE_2_COMMAND_PREPROCESS_BIT_EXT` and `VK_ACCESS_2_COMMAND_PREPROCESS_READ_BIT_EXT`: where and how the device
/// reads the lists.
pub(crate) const PREPROCESS_STAGE: u64 = 0x2_0000;
pub(crate) const PREPROCESS_READ: u64 = 0x2_0000;

/// An entry of a list, as the device reads it (bytes): the pipeline's place in its set (4), twelve bytes of nothing, the push
/// constants (128), the index buffer (`VkBindIndexBufferIndirectCommandEXT`: address, size, type), the draws
/// (`VkDrawIndirectCountIndirectCommandEXT`: address, stride, how many). (Each part from a multiple of 16.)
pub const ENTRY: u32 = 176;
const PUSH_AT: u32 = 16;
const INDEX_AT: u32 = 144;
const DRAWS_AT: u32 = 160;

#[repr(C)]
pub(crate) struct Features {
    pub ty: i32,
    pub next: *mut c_void,
    pub generated: u32,
    pub dynamic_layout: u32,
}
impl Features {
    pub fn new(on: bool) -> Features {
        Features { ty: FEATURES, next: std::ptr::null_mut(), generated: on as u32, dynamic_layout: 0 }
    }
}

#[repr(C)]
pub(crate) struct Properties {
    pub ty: i32,
    pub next: *mut c_void,
    pub max_pipelines: u32,
    pub max_shader_objects: u32,
    pub max_sequences: u32,
    pub max_tokens: u32,
    pub max_token_offset: u32,
    pub max_stride: u32,
    pub input_modes: u32,
    pub stages: u32,
    pub pipeline_stages: u32,
    pub shader_stages: u32,
    pub transform_feedback: u32,
    pub counted: u32,
}
impl Properties {
    pub fn new() -> Properties {
        // SAFETY: plain numbers.
        Properties { ty: PROPERTIES, next: std::ptr::null_mut(), ..unsafe { std::mem::zeroed() } }
    }
    /// What this port needs of it: sets of graphics pipelines, index buffers as Vulkan's, counted draws in entries.
    pub fn enough(&self) -> bool {
        let stages = (vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT).as_raw();
        self.pipeline_stages & stages == stages && self.input_modes & 1 != 0 && self.counted != 0 && self.max_pipelines >= 64 && self.max_stride >= ENTRY && self.max_token_offset >= DRAWS_AT
    }
}

#[repr(C)]
struct MemoryInfo {
    ty: i32,
    next: *const c_void,
    set: u64,
    layout: u64,
    max_sequences: u32,
    max_draws: u32,
}
#[repr(C)]
struct SetPipelineInfo {
    ty: i32,
    next: *const c_void,
    initial: vk::Pipeline,
    max: u32,
}
#[repr(C)]
struct SetInfo {
    ty: i32,
    next: *const c_void,
    /// `VK_INDIRECT_EXECUTION_SET_INFO_TYPE_PIPELINES_EXT`: 0.
    kind: i32,
    info: *const SetPipelineInfo,
}
#[repr(C)]
struct CommandsInfo {
    ty: i32,
    next: *const c_void,
    stages: vk::ShaderStageFlags,
    set: u64,
    layout: u64,
    address: u64,
    size: u64,
    preprocess: u64,
    preprocess_size: u64,
    max_sequences: u32,
    count: u64,
    max_draws: u32,
}
#[repr(C)]
struct WritePipeline {
    ty: i32,
    next: *const c_void,
    index: u32,
    pipeline: vk::Pipeline,
}
#[repr(C)]
struct Token {
    ty: i32,
    next: *const c_void,
    kind: i32,
    data: *const c_void,
    offset: u32,
}
#[repr(C)]
struct LayoutInfo {
    ty: i32,
    next: *const c_void,
    flags: u32,
    stages: vk::ShaderStageFlags,
    stride: u32,
    pipeline_layout: vk::PipelineLayout,
    n: u32,
    tokens: *const Token,
}
#[repr(C)]
struct SetToken {
    kind: i32,
    stages: vk::ShaderStageFlags,
}
#[repr(C)]
struct PushToken {
    range: vk::PushConstantRange,
}
#[repr(C)]
struct IndexToken {
    mode: u32,
}

type GetRequirements = unsafe extern "system" fn(vk::Device, *const MemoryInfo, *mut vk::MemoryRequirements2);
type Execute = unsafe extern "system" fn(vk::CommandBuffer, u32, *const CommandsInfo);
type CreateLayout = unsafe extern "system" fn(vk::Device, *const LayoutInfo, *const c_void, *mut u64) -> vk::Result;
type CreateSet = unsafe extern "system" fn(vk::Device, *const SetInfo, *const c_void, *mut u64) -> vk::Result;
type UpdateSet = unsafe extern "system" fn(vk::Device, u64, u32, *const WritePipeline);

/// The extension's functions, and the two layouts of entries this port uses: with a pixel program, and without.
pub(crate) struct Generated {
    device: vk::Device,
    requirements: GetRequirements,
    execute: Execute,
    create_set: CreateSet,
    update_set: UpdateSet,
    layouts: [u64; 2],
    pub max_pipelines: u32,
}

fn stages(pixel: bool) -> vk::ShaderStageFlags {
    if pixel { vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT } else { vk::ShaderStageFlags::VERTEX }
}

impl Generated {
    /// # Safety
    /// A device made with the extension and its feature on; `layout` the pipelines' layout.
    pub unsafe fn new(instance: &ash::Instance, dev: &ash::Device, layout: vk::PipelineLayout, max_pipelines: u32) -> Result<Generated, String> {
        let get = |n: &CStr| unsafe { instance.get_device_proc_addr(dev.handle(), n.as_ptr()) }.ok_or_else(|| format!("{} missing", n.to_string_lossy()));
        // SAFETY: the functions by their names, of the types the header gives them.
        unsafe {
            let requirements: GetRequirements = std::mem::transmute(get(c"vkGetGeneratedCommandsMemoryRequirementsEXT")?);
            let execute: Execute = std::mem::transmute(get(c"vkCmdExecuteGeneratedCommandsEXT")?);
            let create_layout: CreateLayout = std::mem::transmute(get(c"vkCreateIndirectCommandsLayoutEXT")?);
            let create_set: CreateSet = std::mem::transmute(get(c"vkCreateIndirectExecutionSetEXT")?);
            let update_set: UpdateSet = std::mem::transmute(get(c"vkUpdateIndirectExecutionSetPipelineEXT")?);
            let mut layouts = [0u64; 2];
            for (k, l) in layouts.iter_mut().enumerate() {
                let set = SetToken { kind: 0, stages: stages(k == 1) };
                let push = PushToken { range: vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::ALL, offset: 0, size: 128 } };
                // (`VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT`.)
                let index = IndexToken { mode: 1 };
                let token = |kind: i32, data: *const c_void, offset: u32| Token { ty: LAYOUT_TOKEN, next: std::ptr::null(), kind, data, offset };
                // (Kinds: the set 0, push constants 1, index buffer 3, counted indexed draws 7.)
                let tokens = [
                    token(0, &raw const set as *const c_void, 0),
                    token(1, &raw const push as *const c_void, PUSH_AT),
                    token(3, &raw const index as *const c_void, INDEX_AT),
                    token(7, std::ptr::null(), DRAWS_AT),
                ];
                let info = LayoutInfo { ty: LAYOUT_INFO, next: std::ptr::null(), flags: 0, stages: stages(k == 1), stride: ENTRY, pipeline_layout: layout, n: tokens.len() as u32, tokens: tokens.as_ptr() };
                err("layout of generated commands", create_layout(dev.handle(), &info, std::ptr::null(), l).result())?;
            }
            Ok(Generated { device: dev.handle(), requirements, execute, create_set, update_set, layouts, max_pipelines })
        }
    }
}

/// A set of pipelines that the device's lists change between (`VkIndirectExecutionSetEXT`). Every pipeline in it has the same
/// state but for its programs, and the same programs' stages as the first one. Lives as long as the port runs.
pub struct Set {
    gpu: &'static Gpu,
    raw: u64,
    pixel: bool,
    pub max: u32,
}

impl Gpu {
    /// A set whose place 0 holds `first`, for at most `max` pipelines; `pixel`: they have a pixel program.
    pub fn generated_set(&'static self, first: &Pipeline, pixel: bool, max: u32) -> Result<Set, String> {
        let g = self.generated.as_ref().ok_or("the device makes no commands itself")?;
        let max = max.min(g.max_pipelines).max(1);
        let p = SetPipelineInfo { ty: SET_PIPELINE_INFO, next: std::ptr::null(), initial: first.raw, max };
        let info = SetInfo { ty: SET_INFO, next: std::ptr::null(), kind: 0, info: &p };
        let mut raw = 0u64;
        // SAFETY: plain object creation.
        err("set of pipelines", unsafe { (g.create_set)(g.device, &info, std::ptr::null(), &mut raw) }.result())?;
        Ok(Set { gpu: self, raw, pixel, max })
    }

    /// A buffer the device may use for its work of making commands (`VK_BUFFER_USAGE_2_PREPROCESS_BUFFER_BIT_EXT`), in memory
    /// of the kinds `types` (bits, as `Set::requirements` gives them).
    pub fn preprocess_buffer(&'static self, size: u64, types: u32) -> Result<super::Buffer, String> {
        if self.generated.is_none() {
            return Err("the device makes no commands itself".into());
        }
        let size = size.max(256).next_multiple_of(256);
        let usage = vk::BufferUsageFlags2KHR::from_raw(PREPROCESS_USAGE | vk::BufferUsageFlags2KHR::SHADER_DEVICE_ADDRESS.as_raw());
        let mut u2 = vk::BufferUsageFlags2CreateInfoKHR::default().usage(usage);
        // SAFETY: as for other buffers.
        unsafe {
            let raw = err("buffer for generated commands", self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS).push_next(&mut u2), None))?;
            let mut req = self.dev.get_buffer_memory_requirements(raw);
            if req.memory_type_bits & types != 0 {
                req.memory_type_bits &= types;
            }
            let memory = match self.memory.alloc(&self.dev, req, super::memory::Kind::Device, super::memory::Class::Linear, false) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_buffer(raw, None);
                    return Err(e);
                }
            };
            err("bind buffer", self.dev.bind_buffer_memory(raw, memory.raw, memory.offset))?;
            Ok(self.made(raw, memory, size, "generated commands"))
        }
    }
}

impl Set {
    /// Puts `p` in place `index`. The caller keeps others from the set meanwhile; no list the device may still read uses
    /// that place.
    pub fn write(&self, index: u32, p: &Pipeline) {
        let Some(g) = self.gpu.generated.as_ref() else { return };
        let w = WritePipeline { ty: WRITE_PIPELINE, next: std::ptr::null(), index, pipeline: p.raw };
        // SAFETY: the set and pipeline are alive; the caller's promise.
        unsafe { (g.update_set)(g.device, self.raw, 1, &w) };
    }

    /// The bytes, alignment and kinds of memory (bits) of the device's work memory for lists of up to `sequences` entries of
    /// up to `draws` draws each.
    pub fn requirements(&self, sequences: u32, draws: u32) -> (u64, u64, u32) {
        let Some(g) = self.gpu.generated.as_ref() else { return (0, 1, 0) };
        let info = MemoryInfo { ty: MEMORY_INFO, next: std::ptr::null(), set: self.raw, layout: g.layouts[self.pixel as usize], max_sequences: sequences.max(1), max_draws: draws.max(1) };
        let mut r = vk::MemoryRequirements2::default();
        // SAFETY: plain query.
        unsafe { (g.requirements)(g.device, &info, &mut r) };
        (r.memory_requirements.size, r.memory_requirements.alignment.max(1), r.memory_requirements.memory_type_bits)
    }
}

impl super::Commands {
    /// Draws what a list in the device's memory says: up to `sequences` entries from `entries` (device addresses), as many as
    /// the word at `count` says, each of at most `draws` draws. The set's first pipeline must be bound, and the dynamic state
    /// set; afterwards the pipeline, push constants and index buffer are unknown. `work`: the device's work memory (address,
    /// size), as `Set::requirements` asks.
    pub fn execute_generated(&mut self, set: &Set, entries: u64, sequences: u32, count: u64, draws: u32, work: (u64, u64)) {
        let Some(g) = self.gpu.generated.as_ref() else { return };
        let info = CommandsInfo {
            ty: COMMANDS_INFO,
            next: std::ptr::null(),
            stages: stages(set.pixel),
            set: set.raw,
            layout: g.layouts[set.pixel as usize],
            address: entries,
            size: sequences as u64 * ENTRY as u64,
            preprocess: work.0,
            preprocess_size: work.1,
            max_sequences: sequences,
            count,
            max_draws: draws.max(1),
        };
        // SAFETY: recording; the caller's promises.
        unsafe { (g.execute)(self.cmd, 0, &info) };
        // (The table bound again, should the device's commands have changed it.)
        // SAFETY: as when the recording was begun.
        unsafe { self.gpu.dev.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::GRAPHICS, self.gpu.layout, 0, &[self.gpu.table.set], &[]) };
    }
}
