//! What is known when the device is lost: the address its programs reached for, and what lies there or lay there.

use super::Gpu;
use crate::gpu_log;
use ash::vk;
use parking_lot::Mutex;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering::*};

#[derive(Default)]
pub(crate) struct Fault {
    get: Option<vk::PFN_vkGetDeviceFaultInfoEXT>,
    /// Buffers with addresses: where, how long, of which kind.
    there: Mutex<BTreeMap<u64, (u64, &'static str)>>,
    gone: Mutex<VecDeque<(u64, u64, &'static str)>>,
    said: AtomicBool,
    /// Whom to call then (`Gpu::when_lost`).
    then: std::sync::OnceLock<fn()>,
}

impl Fault {
    /// `known`: the device tells (`VK_EXT_device_fault`).
    pub fn new(instance: &ash::Instance, dev: &ash::Device, known: bool) -> Fault {
        // SAFETY: the extension's own function by its name.
        let get = known.then(|| unsafe { instance.get_device_proc_addr(dev.handle(), c"vkGetDeviceFaultInfoEXT".as_ptr()) }).flatten();
        // SAFETY: the name's own type.
        Fault { get: get.map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetDeviceFaultInfoEXT>(f) }), ..Default::default() }
    }
    pub fn made(&self, address: u64, size: u64, what: &'static str) {
        if address != 0 {
            self.there.lock().insert(address, (size, what));
        }
    }
    pub fn freed(&self, address: u64) {
        if address == 0 {
            return;
        }
        if let Some((size, what)) = self.there.lock().remove(&address) {
            let mut g = self.gone.lock();
            g.push_back((address, size, what));
            if g.len() > 2000 {
                g.pop_front();
            }
        }
    }
    fn what(&self, a: u64) -> String {
        let l = self.there.lock();
        let before = l.range(..=a).next_back().map(|(b, (n, w))| (*b, *n, *w));
        if let Some((b, n, w)) = before.filter(|x| a < x.0 + x.1) {
            return format!("byte {} of a buffer of {n} ({w})", a - b);
        }
        if let Some(x) = self.gone.lock().iter().rev().find(|x| (x.0..x.0 + x.1).contains(&a)) {
            return format!("byte {} of a buffer of {} that is gone ({})", a - x.0, x.1, x.2);
        }
        before.map_or("before all buffers".into(), |(b, n, w)| format!("{} bytes behind the end of a buffer of {n} ({w})", a - b - n))
    }
}

impl Gpu {
    /// What to do once the device is lost: whoever notices it says what is known, then `f` is called on a thread of its own (the one that notices it may
    /// hold a queue). Nothing that waits for the device's work would ever go on by itself. (From another port, as `still_there`.)
    pub fn when_lost(&self, f: fn()) {
        let _ = self.fault.then.set(f);
    }
    /// For a test of that: as if it were lost now.
    pub fn as_if_lost(&self) {
        self.lost();
    }
    /// For whoever sees that nothing comes any more, or waits for the device by looking at memory: whether it still answers. A lost one is told as anywhere else.
    pub fn still_there(&self) -> bool {
        for &s in &self.timelines {
            // SAFETY: the device's own semaphore; nothing is waited for.
            let r = unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[s]).values(&[self.submitted.load(Acquire)]), 0) };
            if r == Err(vk::Result::ERROR_DEVICE_LOST) {
                self.lost();
            }
        }
        !self.fault.said.load(Relaxed)
    }
    /// The device is lost: says what it knows of it, once.
    pub(crate) fn lost(&self) {
        if self.fault.said.swap(true, Relaxed) {
            return;
        }
        self.tell_lost();
        if let Some(f) = self.fault.then.get().copied() {
            let _ = std::thread::Builder::new().name("lost".into()).spawn(f);
        }
    }
    fn tell_lost(&self) {
        let Some(get) = self.fault.get else { return gpu_log!(2, "the device is lost; it doesn't say why") };
        let mut n = vk::DeviceFaultCountsEXT::default();
        // SAFETY: the extension's two-step question, with room for as much as it says.
        unsafe {
            let _ = get(self.dev.handle(), &mut n, std::ptr::null_mut());
            let mut at = vec![vk::DeviceFaultAddressInfoEXT::default(); n.address_info_count as usize];
            let mut own = vec![vk::DeviceFaultVendorInfoEXT::default(); n.vendor_info_count as usize];
            n.vendor_binary_size = 0;
            let mut info = vk::DeviceFaultInfoEXT { p_address_infos: at.as_mut_ptr(), p_vendor_infos: own.as_mut_ptr(), ..Default::default() };
            let _ = get(self.dev.handle(), &mut n, &mut info);
            gpu_log!(2, "the device is lost: {}", std::ffi::CStr::from_ptr(info.description.as_ptr()).to_string_lossy());
            for a in at.iter().take(n.address_info_count as usize) {
                gpu_log!(2, "  {:?} at {:#x} (to {:#x}): {}", a.address_type, a.reported_address, a.address_precision, self.fault.what(a.reported_address));
            }
            for v in own.iter().take(n.vendor_info_count as usize) {
                gpu_log!(2, "  {} ({:#x}, {:#x})", std::ffi::CStr::from_ptr(v.description.as_ptr()).to_string_lossy(), v.vendor_fault_code, v.vendor_fault_data);
            }
        }
    }
}
