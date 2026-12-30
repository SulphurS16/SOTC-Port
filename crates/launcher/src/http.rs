//! A file from the web by the system's own means, beside `curl` (`update`): on Windows WinHTTP, which goes by the proxy that Windows is set to and its rules for certificates. Some lines let only one of the two
//! through. (From another port, 0.3.1, `crates/launcher/src/http.rs`.)

/// The answer's status, how long it says it is, and for a range the first byte it holds.
pub struct Answer {
    pub status: u32,
    pub long: Option<u64>,
    pub from: Option<u64>,
}

/// Whether there is such a way here.
pub const THERE: bool = cfg!(windows);

/// GET `url` (https, or http to this PC itself for tests), from byte `from` on when that isn't 0: its body goes to `sink` in pieces, with the answer. Its status.
#[cfg(not(windows))]
pub fn get(_url: &str, _from: u64, _accept: &str, _sink: &mut dyn FnMut(&Answer, &[u8]) -> Result<(), String>) -> Result<u32, String> {
    Err("no other way on this system".into())
}

/// The first byte of a `Content-Range: bytes <first>-<last>/<size>` header.
#[cfg(any(windows, test))]
fn first_byte(v: &str) -> Option<u64> {
    v.trim().strip_prefix("bytes ")?.split('-').next()?.trim().parse().ok()
}

#[cfg(windows)]
pub fn get(url: &str, from: u64, accept: &str, sink: &mut dyn FnMut(&Answer, &[u8]) -> Result<(), String>) -> Result<u32, String> {
    use windows_sys::Win32::Networking::WinHttp::*;
    struct H(*mut core::ffi::c_void);
    impl Drop for H {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: a handle WinHTTP gave, closed once.
                unsafe { WinHttpCloseHandle(self.0) };
            }
        }
    }
    let failed = |what: &str| format!("{what} failed, error {}", std::io::Error::last_os_error().raw_os_error().unwrap_or(0));
    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let w = wide(url);
    let (mut host, mut path, mut extra) = (vec![0u16; 256], vec![0u16; 4096], vec![0u16; 4096]);
    let mut uc = URL_COMPONENTS {
        dwStructSize: size_of::<URL_COMPONENTS>() as u32,
        lpszHostName: host.as_mut_ptr(),
        dwHostNameLength: host.len() as u32,
        lpszUrlPath: path.as_mut_ptr(),
        dwUrlPathLength: path.len() as u32,
        lpszExtraInfo: extra.as_mut_ptr(),
        dwExtraInfoLength: extra.len() as u32,
        ..Default::default()
    };
    // SAFETY: an address ending in a zero, and room of ours for its parts, as long as told.
    if unsafe { WinHttpCrackUrl(w.as_ptr(), 0, 0, &mut uc) } == 0 {
        return Err("it is no address".into());
    }
    let host = String::from_utf16_lossy(&host[..uc.dwHostNameLength as usize]);
    let secure = uc.nScheme == WINHTTP_INTERNET_SCHEME_HTTPS;
    if !secure && !matches!(host.as_str(), "127.0.0.1" | "localhost") {
        return Err("it is no secure address".into());
    }
    let object: Vec<u16> = path[..uc.dwUrlPathLength as usize].iter().chain(&extra[..uc.dwExtraInfoLength as usize]).copied().chain([0]).collect();
    // SAFETY: WinHTTP's own rules: texts ending in a zero, handles closed in the order they are left in, numbers of the size told.
    unsafe {
        let s = H(WinHttpOpen(wide("SOTC-Port-launcher").as_ptr(), WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, std::ptr::null(), std::ptr::null(), 0));
        if s.0.is_null() {
            return Err(failed("the start"));
        }
        WinHttpSetTimeouts(s.0, 15_000, 15_000, 30_000, 60_000);
        // (Where the line's IPv6 leads nowhere, IPv4 at once and not after every address of the other kind. Windows before 2019 doesn't know the option.)
        let yes = 1u32;
        WinHttpSetOption(s.0, WINHTTP_OPTION_IPV6_FAST_FALLBACK, (&raw const yes).cast(), 4);
        let c = H(WinHttpConnect(s.0, wide(&host).as_ptr(), uc.nPort, 0));
        if c.0.is_null() {
            return Err(failed("the connection"));
        }
        let r = H(WinHttpOpenRequest(c.0, wide("GET").as_ptr(), object.as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), if secure { WINHTTP_FLAG_SECURE } else { 0 }));
        if r.0.is_null() {
            return Err(failed("the request"));
        }
        let headers = wide(&format!("Accept: {accept}\r\n{}", if from > 0 { format!("Range: bytes={from}-\r\n") } else { String::new() }));
        WinHttpAddRequestHeaders(r.0, headers.as_ptr(), u32::MAX, WINHTTP_ADDREQ_FLAG_ADD);
        if WinHttpSendRequest(r.0, std::ptr::null(), 0, std::ptr::null(), 0, 0, 0) == 0 {
            return Err(failed("the connection"));
        }
        if WinHttpReceiveResponse(r.0, std::ptr::null_mut()) == 0 {
            return Err(failed("the answer"));
        }
        let (mut status, mut len) = (0u32, 4u32);
        if WinHttpQueryHeaders(r.0, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, std::ptr::null(), (&raw mut status).cast(), &mut len, std::ptr::null_mut()) == 0 {
            return Err(failed("the answer"));
        }
        let header = |what: u32| {
            let mut t = [0u16; 128];
            let mut len = size_of_val(&t) as u32;
            (WinHttpQueryHeaders(r.0, what, std::ptr::null(), t.as_mut_ptr().cast(), &mut len, std::ptr::null_mut()) != 0).then(|| String::from_utf16_lossy(&t[..(len / 2) as usize]))
        };
        let answer = Answer { status, long: header(WINHTTP_QUERY_CONTENT_LENGTH).and_then(|t| t.trim().parse().ok()), from: header(WINHTTP_QUERY_CONTENT_RANGE).and_then(|t| first_byte(&t)) };
        let mut b = vec![0u8; 1 << 16];
        loop {
            let mut n = 0u32;
            if WinHttpReadData(r.0, b.as_mut_ptr().cast(), b.len() as u32, &mut n) == 0 {
                return Err(failed("the transfer"));
            }
            if n == 0 {
                return Ok(status);
            }
            sink(&answer, &b[..n as usize])?;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn where_a_range_begins() {
        assert_eq!((super::first_byte("bytes 1000-1999/5000"), super::first_byte("bytes */5000")), (Some(1000), None));
        // (Nothing but https, unless it is this PC.)
        assert!(super::get("http://example.com/x", 0, "*/*", &mut |_, _| Ok(())).is_err());
    }
}
