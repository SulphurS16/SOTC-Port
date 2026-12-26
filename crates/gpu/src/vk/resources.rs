//! Images, buffers, views, samplers, and the one table of descriptors every program indexes.

use super::memory::{Class, Kind, Memory};
use super::{Garbage, Gpu, err};
use crate::{Compare, Filter, Format, FormatClass, ImageDesc, ImageKind, SamplerDesc, ViewDesc, ViewKind, Wrap, usage};
use ash::vk;
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Vulkan's format of each DXGI number.
#[rustfmt::skip]
pub(crate) fn vk_format(f: Format) -> vk::Format {
    use vk::Format as V;
    match f.0 {
        1 | 2 => V::R32G32B32A32_SFLOAT, 3 => V::R32G32B32A32_UINT, 4 => V::R32G32B32A32_SINT,
        5 | 6 => V::R32G32B32_SFLOAT, 7 => V::R32G32B32_UINT, 8 => V::R32G32B32_SINT,
        9 | 10 => V::R16G16B16A16_SFLOAT, 11 => V::R16G16B16A16_UNORM, 12 => V::R16G16B16A16_UINT, 13 => V::R16G16B16A16_SNORM, 14 => V::R16G16B16A16_SINT,
        15 | 16 => V::R32G32_SFLOAT, 17 => V::R32G32_UINT, 18 => V::R32G32_SINT,
        19..=22 | 44..=47 => V::D32_SFLOAT_S8_UINT,
        23 | 24 => V::A2B10G10R10_UNORM_PACK32, 25 => V::A2B10G10R10_UINT_PACK32, 26 => V::B10G11R11_UFLOAT_PACK32,
        27 | 28 => V::R8G8B8A8_UNORM, 29 => V::R8G8B8A8_SRGB, 30 => V::R8G8B8A8_UINT, 31 => V::R8G8B8A8_SNORM, 32 => V::R8G8B8A8_SINT,
        33 | 34 => V::R16G16_SFLOAT, 35 => V::R16G16_UNORM, 36 => V::R16G16_UINT, 37 => V::R16G16_SNORM, 38 => V::R16G16_SINT,
        39 | 41 => V::R32_SFLOAT, 40 => V::D32_SFLOAT, 42 => V::R32_UINT, 43 => V::R32_SINT,
        48 | 49 => V::R8G8_UNORM, 50 => V::R8G8_UINT, 51 => V::R8G8_SNORM, 52 => V::R8G8_SINT,
        53 | 56 => V::R16_UNORM, 54 => V::R16_SFLOAT, 55 => V::D16_UNORM, 57 => V::R16_UINT, 58 => V::R16_SNORM, 59 => V::R16_SINT,
        60 | 61 | 65 => V::R8_UNORM, 62 => V::R8_UINT, 63 => V::R8_SNORM, 64 => V::R8_SINT,
        67 => V::E5B9G9R9_UFLOAT_PACK32,
        70 | 71 => V::BC1_RGBA_UNORM_BLOCK, 72 => V::BC1_RGBA_SRGB_BLOCK, 73 | 74 => V::BC2_UNORM_BLOCK, 75 => V::BC2_SRGB_BLOCK,
        76 | 77 => V::BC3_UNORM_BLOCK, 78 => V::BC3_SRGB_BLOCK, 79 | 80 => V::BC4_UNORM_BLOCK, 81 => V::BC4_SNORM_BLOCK,
        82 | 83 => V::BC5_UNORM_BLOCK, 84 => V::BC5_SNORM_BLOCK, 85 => V::R5G6B5_UNORM_PACK16, 86 => V::A1R5G5B5_UNORM_PACK16,
        87 | 88 | 90 | 92 => V::B8G8R8A8_UNORM, 91 | 93 => V::B8G8R8A8_SRGB,
        94 | 95 => V::BC6H_UFLOAT_BLOCK, 96 => V::BC6H_SFLOAT_BLOCK, 97 | 98 => V::BC7_UNORM_BLOCK, 99 => V::BC7_SRGB_BLOCK,
        _ => V::UNDEFINED,
    }
}

pub struct Image {
    gpu: &'static Gpu,
    pub(crate) raw: vk::Image,
    memory: Memory,
    pub desc: ImageDesc,
    /// The format it was made with.
    pub(crate) format: vk::Format,
    pub(crate) aspect: vk::ImageAspectFlags,
}

/// A view of an image.
pub struct View {
    gpu: &'static Gpu,
    pub(crate) raw: vk::ImageView,
    pub desc: ViewDesc,
}

/// Entries of the table of images in a row, one for each level of a texture. Each entry names an image to be read and one to
/// be written; programs find them by `first` + the level.
pub struct Slots {
    gpu: &'static Gpu,
    pub first: u32,
    pub count: u32,
}

pub struct Buffer {
    pub(super) gpu: &'static Gpu,
    pub(crate) raw: vk::Buffer,
    memory: Memory,
    pub size: u64,
    /// Where it lies for programs, which read every buffer by address.
    pub address: u64,
    /// The processor reads what is copied into it (`Commands::finish`).
    pub(super) read: bool,
}

unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Drop for Image {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Image(self.raw, self.memory));
    }
}
impl Drop for View {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::View(self.raw));
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Buffer(self.raw, self.memory, self.address));
    }
}
impl Drop for Slots {
    fn drop(&mut self) {
        self.gpu.retire(Garbage::Slots(self.first, self.count));
    }
}

impl Image {
    /// An image owned by something else (a swapchain).
    pub(crate) fn borrowed(gpu: &'static Gpu, raw: vk::Image, desc: ImageDesc, format: vk::Format) -> Image {
        Image { gpu, raw, memory: Memory::NONE, desc, format, aspect: vk::ImageAspectFlags::COLOR }
    }
    pub fn bytes(&self) -> u64 {
        self.memory.size
    }
    pub fn gpu(&self) -> &'static Gpu {
        self.gpu
    }
    /// For the vendors' libraries.
    pub fn raw(&self) -> (vk::Image, vk::Format) {
        (self.raw, self.format)
    }
}

impl View {
    /// For the vendors' libraries.
    pub fn raw(&self) -> vk::ImageView {
        self.raw
    }
}

impl Buffer {
    /// The processor's view of it; null for device memory.
    pub fn ptr(&self) -> *mut u8 {
        self.memory.ptr
    }
    /// For the vendors' libraries and programs recorded beside ours.
    pub fn raw(&self) -> vk::Buffer {
        self.raw
    }
}

/// The table's bindings (what `shaders` expects): images that are read, images that are written (the same numbers), samplers,
/// one uniform buffer, then the images of both kinds seen as arrays.
const IMAGES: u32 = 0;
const STORAGE: u32 = 1;
const SAMPLERS: u32 = 2;
const GLOBALS: u32 = 3;
const IMAGES_ARRAYS: u32 = 4;
const STORAGE_ARRAYS: u32 = 5;
/// Bytes of the uniform buffer every program sees.
pub const GLOBALS_BYTES: u64 = 4096;
const MAX_SAMPLERS: u32 = 2048;

/// Free runs of entries by size, and the end of those ever used.
struct Places {
    next: u32,
    max: u32,
    free: HashMap<u32, Vec<u32>>,
}

pub(crate) struct Table {
    pub layout: vk::DescriptorSetLayout,
    pub set: vk::DescriptorSet,
    images: Mutex<Places>,
    samplers: Mutex<(u32, HashMap<SamplerDesc, (u32, vk::Sampler)>)>,
    /// The least anisotropy of samplers that filter (`Gpu::least_anisotropy`).
    least: AtomicU32,
    /// Entries of the table of images.
    pub size: u32,
}

impl Table {
    /// `most`: how many images the device takes in one table.
    pub fn new(dev: &ash::Device, most: u32) -> Result<Table, String> {
        let n = (most / 2).min(1 << 17);
        let kinds = [(vk::DescriptorType::SAMPLED_IMAGE, n), (vk::DescriptorType::STORAGE_IMAGE, n), (vk::DescriptorType::SAMPLER, MAX_SAMPLERS), (vk::DescriptorType::UNIFORM_BUFFER, 1), (vk::DescriptorType::SAMPLED_IMAGE, n), (vk::DescriptorType::STORAGE_IMAGE, n)];
        let binds: Vec<_> = kinds.iter().enumerate().map(|(i, k)| vk::DescriptorSetLayoutBinding::default().binding(i as u32).descriptor_type(k.0).descriptor_count(k.1).stage_flags(vk::ShaderStageFlags::ALL)).collect();
        let f = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        let flags = [f, f, f, vk::DescriptorBindingFlags::empty(), f, f];
        let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        // SAFETY: plain object creation.
        unsafe {
            let layout = err("table layout", dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds).flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL).push_next(&mut bf), None))?;
            let sizes: Vec<_> = kinds.iter().map(|k| vk::DescriptorPoolSize { ty: k.0, descriptor_count: k.1 }).collect();
            let pool = err("table pool", dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes).flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND), None))?;
            let layouts = [layout];
            let set = err("table", dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)))?[0];
            Ok(Table { layout, set, images: Mutex::new(Places { next: 0, max: n, free: HashMap::new() }), samplers: Mutex::new((0, HashMap::new())), least: AtomicU32::new(0), size: n })
        }
    }

    pub fn free(&self, first: u32, count: u32) {
        self.images.lock().free.entry(count).or_default().push(first);
    }
}

impl Gpu {
    /// A row of `count` entries of the table of images, empty.
    pub fn slots(&'static self, count: u32) -> Result<Slots, String> {
        let mut p = self.table.images.lock();
        let first = match p.free.get_mut(&count).and_then(|l| l.pop()) {
            Some(f) => f,
            None if p.next + count <= p.max => {
                p.next += count;
                p.next - count
            }
            None => return Err(format!("the table of images is full ({} entries)", p.max)),
        };
        Ok(Slots { gpu: self, first, count })
    }

    /// Entries that name no image: reads of them give zeros (`Caps::robust`).
    pub fn empty_slots(&self, first: u32, count: u32) {
        if !self.caps.robust {
            return;
        }
        let none = vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::GENERAL };
        let infos = vec![none; count.min(4096) as usize];
        let mut at = first;
        while at < first + count {
            let n = (first + count - at).min(4096) as usize;
            let w: Vec<_> = [(IMAGES, vk::DescriptorType::SAMPLED_IMAGE), (STORAGE, vk::DescriptorType::STORAGE_IMAGE), (IMAGES_ARRAYS, vk::DescriptorType::SAMPLED_IMAGE), (STORAGE_ARRAYS, vk::DescriptorType::STORAGE_IMAGE)]
                .into_iter()
                .map(|(b, t)| vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(b).dst_array_element(at).descriptor_type(t).image_info(&infos[..n]))
                .collect();
            // SAFETY: the entries are the caller's.
            unsafe { self.dev.update_descriptor_sets(&w, &[]) };
            at += n as u32;
        }
    }

    /// Addresses with nothing behind them, which programs may read (zeros) and write (lost) without harm. None: the device
    /// can't promise that.
    pub fn nothing(&'static self, size: u64) -> Option<Buffer> {
        if !self.sparse {
            return None;
        }
        let info = self.buffer_info().size(size).usage(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS | vk::BufferUsageFlags::STORAGE_BUFFER).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        // SAFETY: plain object creation; the device reads memory that isn't there as zeros (checked when it was opened).
        let raw = unsafe { self.dev.create_buffer(&info, None) }.ok()?;
        Some(self.made(raw, Memory::NONE, size, "nothing"))
    }

    /// How many entries the table of images has.
    pub fn table_size(&self) -> u32 {
        self.table.size
    }

    /// Sets the uniform buffer every program sees (binding 3), once, before any work.
    pub fn set_globals(&self, b: &Buffer) {
        let info = [vk::DescriptorBufferInfo { buffer: b.raw, offset: 0, range: b.size.min(GLOBALS_BYTES) }];
        let w = [vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(GLOBALS).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&info)];
        // SAFETY: nothing uses the table yet.
        unsafe { self.dev.update_descriptor_sets(&w, &[]) };
    }

    #[track_caller]
    pub fn image(&'static self, d: &ImageDesc) -> Result<Image, String> {
        let depth = d.usage & usage::DEPTH != 0;
        let f = if depth { d.format.depth() } else { d.format };
        let format = vk_format(f);
        if format == vk::Format::UNDEFINED {
            return Err(format!("no format for {:?}", d.format));
        }
        let mut u = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        for (bit, flag) in [(usage::SAMPLED, vk::ImageUsageFlags::SAMPLED), (usage::STORAGE, vk::ImageUsageFlags::STORAGE), (usage::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT), (usage::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)] {
            if d.usage & bit != 0 {
                u |= flag;
            }
        }
        let mut flags = vk::ImageCreateFlags::empty();
        if d.cube {
            flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
        }
        // Other members of the family its views may name: the sRGB twin alone where that is all there is to expect.
        let list: Vec<vk::Format> = if depth {
            vec![]
        } else if let (Some((a, b)), false) = (d.format.srgb_pair(), d.format.is_typeless() && d.usage & usage::STORAGE != 0) {
            vec![vk_format(a), vk_format(b)]
        } else {
            vec![]
        };
        let mutable = !depth && (d.format.is_typeless() || !list.is_empty());
        if mutable {
            flags |= vk::ImageCreateFlags::MUTABLE_FORMAT;
        }
        if !list.is_empty() && d.usage & usage::STORAGE != 0 {
            flags |= vk::ImageCreateFlags::EXTENDED_USAGE; // (no device stores to sRGB)
        }
        let mut fl = vk::ImageFormatListCreateInfo::default().view_formats(&list);
        let mut info = self.image_info()
            .flags(flags)
            .image_type(if d.kind == ImageKind::D3 { vk::ImageType::TYPE_3D } else { vk::ImageType::TYPE_2D })
            .format(format)
            .extent(vk::Extent3D { width: d.width.max(1), height: d.height.max(1), depth: d.depth.max(1) })
            .mip_levels(d.mips.max(1))
            .array_layers(d.layers.max(1))
            .samples(vk::SampleCountFlags::from_raw(d.samples.max(1)))
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(u)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        if mutable && !list.is_empty() {
            info = info.push_next(&mut fl);
        }
        let aspect = match f.class() {
            FormatClass::DepthStencil => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            FormatClass::Depth if depth => vk::ImageAspectFlags::DEPTH,
            _ => vk::ImageAspectFlags::COLOR,
        };
        // SAFETY: plain object creation, the memory bound before anything uses the image.
        unsafe {
            let raw = self.dev.create_image(&info, None).map_err(|e| format!("image {d:?}: {e}"))?;
            let req = self.dev.get_image_memory_requirements(raw);
            let spill = d.usage & (usage::STORAGE | usage::COLOR | usage::DEPTH) == 0;
            let memory = match self.memory.alloc(&self.dev, req, Kind::Device, if d.usage & usage::PASSING != 0 { Class::Passing } else { Class::Images }, spill) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_image(raw, None);
                    return Err(e);
                }
            };
            err("bind image", self.dev.bind_image_memory(raw, memory.raw, memory.offset))?;
            Ok(Image { gpu: self, raw, memory, desc: *d, format, aspect })
        }
    }

    pub fn view(&'static self, i: &Image, d: &ViewDesc) -> Result<View, String> {
        let depth = i.desc.usage & usage::DEPTH != 0;
        let format = if depth { i.format } else { vk_format(d.format) };
        if format == vk::Format::UNDEFINED {
            return Err(format!("no format for a view of {:?}", d.format));
        }
        let target = d.usage & (usage::COLOR | usage::DEPTH) != 0;
        let aspect = match (depth, target, d.stencil) {
            (false, ..) => vk::ImageAspectFlags::COLOR,
            (true, true, _) => i.aspect,
            (true, false, true) => vk::ImageAspectFlags::STENCIL,
            (true, false, false) => vk::ImageAspectFlags::DEPTH,
        };
        let c = |k: usize| match d.swizzle[k] {
            0 => vk::ComponentSwizzle::R,
            1 => vk::ComponentSwizzle::G,
            2 => vk::ComponentSwizzle::B,
            3 => vk::ComponentSwizzle::A,
            5 => vk::ComponentSwizzle::ONE,
            _ => vk::ComponentSwizzle::ZERO,
        };
        let plain = target || d.usage & usage::STORAGE != 0;
        let mut u = vk::ImageUsageFlags::empty();
        for (bit, flag) in [(usage::SAMPLED, vk::ImageUsageFlags::SAMPLED), (usage::STORAGE, vk::ImageUsageFlags::STORAGE), (usage::COLOR, vk::ImageUsageFlags::COLOR_ATTACHMENT), (usage::DEPTH, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)] {
            if d.usage & bit != 0 {
                u |= flag;
            }
        }
        let mut vu = vk::ImageViewUsageCreateInfo::default().usage(u);
        let info = vk::ImageViewCreateInfo::default()
            .image(i.raw)
            .view_type(match d.kind {
                ViewKind::D2 => vk::ImageViewType::TYPE_2D,
                ViewKind::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
                ViewKind::Cube => vk::ImageViewType::CUBE,
                ViewKind::CubeArray => vk::ImageViewType::CUBE_ARRAY,
                ViewKind::D3 => vk::ImageViewType::TYPE_3D,
            })
            .format(format)
            .components(if plain { vk::ComponentMapping::default() } else { vk::ComponentMapping { r: c(0), g: c(1), b: c(2), a: c(3) } })
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: d.mip, level_count: d.mips.max(1), base_array_layer: d.layer, layer_count: d.layers.max(1) })
            .push_next(&mut vu);
        // SAFETY: plain object creation; the table's free place belongs to this view until it is freed.
        unsafe {
            let raw = self.dev.create_image_view(&info, None).map_err(|e| format!("view {d:?} of {:?}: {e}", i.desc))?;
            Ok(View { gpu: self, raw, desc: *d })
        }
    }

    /// Puts views into entries of the table: (entry, view, to be written). An entry must not be in use by the device with
    /// another view.
    pub fn put(&self, l: &[(u32, &View, bool)]) {
        for l in l.chunks(64) {
            let infos: Vec<_> = l.iter().map(|x| [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: x.1.raw, image_layout: vk::ImageLayout::GENERAL }]).collect();
            let w: Vec<_> = l
                .iter()
                .zip(&infos)
                .map(|(x, i)| {
                    let array = matches!(x.1.desc.kind, ViewKind::D2Array | ViewKind::CubeArray);
                    let binding = match (x.2, array) {
                        (false, false) => IMAGES,
                        (false, true) => IMAGES_ARRAYS,
                        (true, false) => STORAGE,
                        (true, true) => STORAGE_ARRAYS,
                    };
                    (x, i, binding)
                })
                .map(|(x, i, binding)| vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(binding).dst_array_element(x.0).descriptor_type(if x.2 { vk::DescriptorType::STORAGE_IMAGE } else { vk::DescriptorType::SAMPLED_IMAGE }).image_info(i))
                .collect();
            // SAFETY: the entries are the caller's; the table takes changes to entries not in use at any time.
            unsafe { self.dev.update_descriptor_sets(&w, &[]) };
        }
    }

    /// (Every queue uses every buffer and image, in whatever order their work gives.)
    pub(super) fn buffer_info(&self) -> vk::BufferCreateInfo<'_> {
        let i = vk::BufferCreateInfo::default();
        if self.sharing.len() > 1 { i.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.sharing) } else { i }
    }
    fn image_info(&self) -> vk::ImageCreateInfo<'_> {
        let i = vk::ImageCreateInfo::default();
        if self.sharing.len() > 1 { i.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.sharing) } else { i }
    }

    #[track_caller]
    fn buffer_in(&'static self, size: u64, kind: Kind) -> Result<Buffer, String> {
        use vk::BufferUsageFlags as U;
        let mut usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER;
        if kind != Kind::Readback {
            usage |= U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER | self.for_trees();
        }
        self.buffer_for(size, kind, usage)
    }
    /// Triangles and places of trees may lie in any buffer.
    pub(super) fn for_trees(&self) -> vk::BufferUsageFlags {
        if self.caps.rays { vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR } else { vk::BufferUsageFlags::empty() }
    }
    /// What a tree lies in.
    #[track_caller]
    pub(crate) fn tree_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_for(size, Kind::Device, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
    }

    #[track_caller]
    fn buffer_for(&'static self, size: u64, kind: Kind, usage: vk::BufferUsageFlags) -> Result<Buffer, String> {
        let size = size.max(16).next_multiple_of(16);
        // SAFETY: as for images.
        unsafe {
            let raw = err("buffer", self.dev.create_buffer(&self.buffer_info().size(size).usage(usage), None))?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            let memory = match self.memory.alloc(&self.dev, req, kind, Class::Linear, false) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_buffer(raw, None);
                    return Err(e);
                }
            };
            err("bind buffer", self.dev.bind_buffer_memory(raw, memory.raw, memory.offset))?;
            let tree = usage.contains(vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR);
            let mut b = self.made(raw, memory, size, if tree { "tree" } else { ["device", "upload", "staging", "readback", "direct", "far"][kind as usize] });
            b.read = kind == Kind::Readback;
            Ok(b)
        }
    }

    pub(crate) fn made(&'static self, raw: vk::Buffer, memory: Memory, size: u64, what: &'static str) -> Buffer {
        // SAFETY: the buffer was made for it.
        let address = unsafe { self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(raw)) };
        self.fault.made(address, size, what);
        Buffer { gpu: self, raw, memory, size, address, read: false }
    }

    /// Device memory for `size` bytes.
    #[track_caller]
    pub fn buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Device)
    }
    /// Memory the processor fills in order and the device reads.
    #[track_caller]
    pub fn upload_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Upload)
    }
    /// As `upload_buffer`, but only in video memory the processor writes directly; an error where the device has none left.
    #[track_caller]
    pub fn direct_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Direct)
    }
    /// The same for what is only copied from.
    #[track_caller]
    pub fn staging_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Staging)
    }
    /// In the PC's memory, for what the device reads seldom.
    #[track_caller]
    pub fn far_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Far)
    }
    #[track_caller]
    pub fn readback_buffer(&'static self, size: u64) -> Result<Buffer, String> {
        self.buffer_in(size, Kind::Readback)
    }

    /// The device's own look at memory of this process, which it reads and writes where it lies (`Caps::import`: the
    /// alignment both the address and the size need). The memory must stay while the buffer does, and must not be written
    /// while this runs: the system may set the first byte of each page back (seen on NVIDIA's driver).
    ///
    /// # Safety
    /// `ptr` is valid for `size` bytes for the buffer's whole life.
    pub unsafe fn import(&'static self, ptr: *mut u8, size: u64) -> Result<Buffer, String> {
        use vk::BufferUsageFlags as U;
        let f = self.host_memory.as_ref().ok_or("the device can't use the process's own memory")?;
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: the caller's promise; the rest is plain object creation.
        unsafe {
            let mut p = vk::MemoryHostPointerPropertiesEXT::default();
            err("memory of the process", f.get_memory_host_pointer_properties(kind, ptr as *const _, &mut p))?;
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER | self.for_trees();
            let raw = err("buffer over the process's memory", self.dev.create_buffer(&self.buffer_info().size(size).usage(usage).push_next(&mut ext), None))?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            let ty = self.memory.shared_type(req.memory_type_bits & p.memory_type_bits).ok_or("no kind of memory fits the process's own")?;
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(kind).host_pointer(ptr as *mut _);
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let m = match self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(ty).push_next(&mut imp).push_next(&mut flags), None) {
                Ok(m) => m,
                Err(e) => {
                    self.dev.destroy_buffer(raw, None);
                    return Err(format!("the process's memory ({} MiB) refused: {e}", size >> 20));
                }
            };
            err("bind buffer", self.dev.bind_buffer_memory(raw, m, 0))?;
            Ok(self.made(raw, Memory::own(m, size, ptr), size, "the process's memory"))
        }
    }

    /// A buffer of `size` bytes that begins with memory of this process and goes on with nothing: programs may reach for any
    /// byte of it, where nothing lies they read zeros and what they write is lost. Err: the device can't do that.
    ///
    /// # Safety
    /// As for `import`.
    pub unsafe fn import_padded(&'static self, ptr: *mut u8, n: u64, size: u64) -> Result<Buffer, String> {
        use vk::BufferUsageFlags as U;
        let f = self.host_memory.as_ref().ok_or("the device can't use the process's own memory")?;
        if !self.sparse {
            return Err("the device can't leave parts of a buffer empty".into());
        }
        let kind = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        // SAFETY: the caller's promise; the rest is plain object creation, the binding waited for.
        unsafe {
            let mut p = vk::MemoryHostPointerPropertiesEXT::default();
            err("memory of the process", f.get_memory_host_pointer_properties(kind, ptr as *const _, &mut p))?;
            let usage = U::TRANSFER_DST | U::TRANSFER_SRC | U::SHADER_DEVICE_ADDRESS | U::STORAGE_BUFFER | U::INDEX_BUFFER | U::UNIFORM_BUFFER | U::INDIRECT_BUFFER | self.for_trees();
            let mut ext = vk::ExternalMemoryBufferCreateInfo::default().handle_types(kind);
            let info = self.buffer_info().size(size).usage(usage).flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY).push_next(&mut ext);
            let raw = err("a buffer with empty parts", self.dev.create_buffer(&info, None))?;
            let req = self.dev.get_buffer_memory_requirements(raw);
            let give_up = |e: String| {
                self.dev.destroy_buffer(raw, None);
                Err(e)
            };
            let Some(ty) = self.memory.shared_type(req.memory_type_bits & p.memory_type_bits) else { return give_up(format!("no kind of memory fits a buffer with empty parts (it takes {:#b}, the process's is {:#b})", req.memory_type_bits, p.memory_type_bits)) };
            if n % req.alignment != 0 {
                return give_up(format!("parts of such a buffer are {} bytes", req.alignment));
            }
            let mut imp = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(kind).host_pointer(ptr as *mut _);
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let m = match self.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(n).memory_type_index(ty).push_next(&mut imp).push_next(&mut flags), None) {
                Ok(m) => m,
                Err(e) => return give_up(format!("the process's memory ({} MiB) refused: {e}", n >> 20)),
            };
            // (In pieces: some drivers take no more than 2 GiB in one.)
            let binds: Vec<_> = (0..n.div_ceil(1 << 30)).map(|i| vk::SparseMemoryBind::default().resource_offset(i << 30).size((n - (i << 30)).min(1 << 30)).memory(m).memory_offset(i << 30)).collect();
            let buffers = [vk::SparseBufferMemoryBindInfo::default().buffer(raw).binds(&binds)];
            let fence = err("fence", self.dev.create_fence(&Default::default(), None))?;
            let r = self.with_queue(|q| self.dev.queue_bind_sparse(q, &[vk::BindSparseInfo::default().buffer_binds(&buffers)], fence)).and_then(|_| self.dev.wait_for_fences(&[fence], true, 10_000_000_000));
            self.dev.destroy_fence(fence, None);
            if let Err(e) = r {
                self.dev.free_memory(m, None);
                return give_up(format!("the process's memory can't be put into such a buffer: {e}"));
            }
            Ok(self.made(raw, Memory::own(m, n, ptr), size, "the process's memory"))
        }
    }

    /// The table's place of a sampler, made on first use and kept.
    pub fn sampler(&self, d: &SamplerDesc) -> Result<u32, String> {
        let mut g = self.table.samplers.lock();
        if let Some(i) = g.1.get(d) {
            return Ok(i.0);
        }
        if g.0 == MAX_SAMPLERS {
            return Err("the table of samplers is full".into());
        }
        let s = self.make_sampler(d)?;
        let at = g.0;
        g.0 += 1;
        self.put_sampler(at, s);
        g.1.insert(*d, (at, s));
        Ok(at)
    }

    /// Every sampler that filters between texels and levels, those made so far included, does so at least so finely at an angle (0: each as it was asked for).
    /// Waits until the device has done all it was handed: a player's choice, not a frame's.
    pub fn least_anisotropy(&self, n: u32) -> Result<(), String> {
        if self.table.least.swap(n, Relaxed) == n {
            return Ok(());
        }
        let mut g = self.table.samplers.lock();
        let mut made = Vec::new();
        for (d, x) in g.1.iter_mut().filter(|(d, _)| d.finer) {
            let s = self.make_sampler(d)?;
            made.push((x.0, std::mem::replace(&mut x.1, s), s));
        }
        self.alone(|| {
            // SAFETY: nobody hands anything over meanwhile, and all that was handed over is done: no work under way reads the table, and the old samplers are free.
            unsafe {
                err("waiting for the device", self.dev.device_wait_idle())?;
                for (at, old, new) in made {
                    self.put_sampler(at, new);
                    self.dev.destroy_sampler(old, None);
                }
            }
            Ok(())
        })
    }

    fn put_sampler(&self, at: u32, s: vk::Sampler) {
        let ii = [vk::DescriptorImageInfo { sampler: s, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
        let wr = [vk::WriteDescriptorSet::default().dst_set(self.table.set).dst_binding(SAMPLERS).dst_array_element(at).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&ii)];
        // SAFETY: an entry of the table no work under way reads.
        unsafe { self.dev.update_descriptor_sets(&wr, &[]) };
    }

    fn make_sampler(&self, d: &SamplerDesc) -> Result<vk::Sampler, String> {
        let f = |x: Filter| if x == Filter::Linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let w = |x: Wrap| match x {
            Wrap::Repeat => vk::SamplerAddressMode::REPEAT,
            Wrap::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
            Wrap::Clamp | Wrap::MirrorOnce => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            Wrap::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        };
        let least = if d.finer { self.table.least.load(Relaxed) } else { 0 };
        let an = (least.max(d.anisotropy as u32) as f32).min(self.caps.anisotropy);
        let border = d.border.map(f32::from_bits);
        let fixed = match border {
            [0.0, 0.0, 0.0, 0.0] => Some(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
            [0.0, 0.0, 0.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_BLACK),
            [1.0, 1.0, 1.0, 1.0] => Some(vk::BorderColor::FLOAT_OPAQUE_WHITE),
            _ => None,
        };
        let mut custom = vk::SamplerCustomBorderColorCreateInfoEXT::default().custom_border_color(vk::ClearColorValue { float32: border });
        let mut info = vk::SamplerCreateInfo::default()
            .min_filter(f(d.min))
            .mag_filter(f(d.mag))
            .mipmap_mode(if d.mip == Filter::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .address_mode_u(w(d.wrap[0]))
            .address_mode_v(w(d.wrap[1]))
            .address_mode_w(w(d.wrap[2]))
            .mip_lod_bias(f32::from_bits(d.bias).clamp(-15.0, 15.0))
            .anisotropy_enable(an > 1.0)
            .max_anisotropy(an.max(1.0))
            .compare_enable(d.compare.is_some())
            .compare_op(compare(d.compare.unwrap_or(Compare::Never)))
            .min_lod(f32::from_bits(d.min_lod))
            .max_lod(f32::from_bits(d.max_lod))
            .border_color(fixed.unwrap_or(if border[0] + border[1] + border[2] > 1.5 { vk::BorderColor::FLOAT_OPAQUE_WHITE } else { vk::BorderColor::FLOAT_TRANSPARENT_BLACK }));
        if fixed.is_none() && d.wrap.contains(&Wrap::Border) && self.caps.custom_border {
            info = info.border_color(vk::BorderColor::FLOAT_CUSTOM_EXT).push_next(&mut custom);
        }
        // SAFETY: plain object creation; samplers live as long as the device, or until `least_anisotropy` makes them anew.
        unsafe { err("sampler", self.dev.create_sampler(&info, None)) }
    }
}

pub(crate) fn compare(c: Compare) -> vk::CompareOp {
    vk::CompareOp::from_raw(c as i32)
}
