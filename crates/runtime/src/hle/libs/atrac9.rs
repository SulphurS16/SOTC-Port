//! ATRAC9 decoding through LibAtrac9 (MIT, third_party/libatrac9, compiled by
//! build.rs). One decoder per stream; `decode_frame` decodes one frame
//! (`frame_samples` samples of every channel, interleaved 16-bit).

use parking_lot::Mutex;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CodecInfo {
    pub channels: i32,
    pub channel_config_index: i32,
    pub sampling_rate: i32,
    pub superframe_size: i32,
    pub frames_in_superframe: i32,
    pub frame_samples: i32,
    pub wlength: i32,
    pub config_data: [u8; 4],
}

unsafe extern "C" {
    fn Atrac9GetHandle() -> *mut std::ffi::c_void;
    fn Atrac9ReleaseHandle(handle: *mut std::ffi::c_void);
    fn Atrac9InitDecoder(handle: *mut std::ffi::c_void, config: *mut u8) -> i32;
    fn Atrac9Decode(handle: *mut std::ffi::c_void, data: *const u8, pcm: *mut i16, used: *mut i32) -> i32;
    fn Atrac9GetCodecInfo(handle: *mut std::ffi::c_void, info: *mut CodecInfo) -> i32;
}

/// InitDecoder (re)builds the library's shared tables: one at a time.
static INIT: Mutex<()> = Mutex::new(());

pub struct Decoder {
    handle: *mut std::ffi::c_void,
    pub info: CodecInfo,
}

// The handle is only used by its owner (under the Ngs2 state lock).
unsafe impl Send for Decoder {}

impl Decoder {
    /// `config`: the 4 configuration bytes (first byte 0xFE).
    pub fn new(config: [u8; 4]) -> Result<Decoder, i32> {
        let handle = unsafe { Atrac9GetHandle() };
        if handle.is_null() {
            return Err(-1);
        }
        let mut cfg = config;
        let r = {
            let _g = INIT.lock();
            unsafe { Atrac9InitDecoder(handle, cfg.as_mut_ptr()) }
        };
        if r != 0 {
            unsafe { Atrac9ReleaseHandle(handle) };
            return Err(r);
        }
        let mut info = CodecInfo::default();
        unsafe { Atrac9GetCodecInfo(handle, &mut info) };
        Ok(Decoder { handle, info })
    }

    /// Decodes the frame at the start of `data` into `out` (frame_samples *
    /// channels samples); returns the bytes it used. `data` must hold a whole
    /// frame (the caller passes the rest of its superframe).
    pub fn decode_frame(&mut self, data: &[u8], out: &mut [i16]) -> Result<usize, i32> {
        let need = (self.info.frame_samples * self.info.channels) as usize;
        if out.len() < need || data.is_empty() {
            return Err(-2);
        }
        let mut used = 0i32;
        let r = unsafe { Atrac9Decode(self.handle, data.as_ptr(), out.as_mut_ptr(), &mut used) };
        if r != 0 {
            return Err(r);
        }
        Ok(used.max(0) as usize)
    }
}

impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe { Atrac9ReleaseHandle(self.handle) };
    }
}
