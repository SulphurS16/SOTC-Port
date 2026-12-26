//! Application services: AppContent (+ param.sfo), UserService, SystemService, PlayGo.

use crate::hle::{Registry, cstr, write_cstr};
use crate::{fixed, reg, sysv};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};

pub use sotc_config::sfo::{SfoValue, parse_sfo};

/// Parses `/app0/sce_sys/param.sfo` once.
pub fn param_sfo() -> &'static HashMap<String, SfoValue> {
    static SFO: OnceLock<HashMap<String, SfoValue>> = OnceLock::new();
    SFO.get_or_init(|| {
        let Some(p) = crate::hle::kernel::fs::host_path_existing("/app0/sce_sys/param.sfo") else {
            crate::warn!("param.sfo not found");
            return HashMap::new();
        };
        // (Its number names the folder of the saves: a file that is refused for a moment is asked for again.)
        let b = match sotc_config::files::read(&p) {
            Ok(b) => b.unwrap_or_default(),
            Err(e) => {
                crate::warn!("param.sfo can't be read: {e}");
                return HashMap::new();
            }
        };
        let Some(m) = parse_sfo(&b) else {
            crate::warn!("param.sfo has a bad header");
            return HashMap::new();
        };
        crate::info!("param.sfo: TITLE_ID={:?} APP_VER={:?} CATEGORY={:?}", m.get("TITLE_ID"), m.get("APP_VER"), m.get("CATEGORY"));
        m
    })
}

fn sfo_int(key: &str) -> Option<u32> {
    match param_sfo().get(key) {
        Some(SfoValue::Int(v)) => Some(*v),
        _ => None,
    }
}

/// The add-ons the player owns, by the game's names for them (`sotc_config::game::add_ons`).
static ADD_ONS: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
pub fn set_add_ons(l: Vec<&'static str>) {
    *ADD_ONS.lock() = l;
}

pub const USER_ID: i32 = 1;
static USER_EVENT_SENT: AtomicBool = AtomicBool::new(false);
static PLAYGO_CHUNKS: Mutex<Option<u32>> = Mutex::new(None);

fn playgo_chunk_count() -> u32 {
    let mut g = PLAYGO_CHUNKS.lock();
    if let Some(n) = *g {
        return n;
    }
    // playgo-chunk.dat: "plgo" header; chunk count at 0x0A (u16).
    let n = crate::hle::kernel::fs::host_path_existing("/app0/sce_sys/playgo-chunk.dat")
        .and_then(|p| std::fs::read(p).ok())
        .filter(|b| b.len() > 0x10 && &b[0..4] == b"plgo")
        .map(|b| u16::from_le_bytes([b[0x0A], b[0x0B]]) as u32)
        .filter(|&n| n > 0)
        .unwrap_or(1);
    crate::info!("PlayGo: {n} chunk(s), all reported installed");
    *g = Some(n);
    n
}

/// The console language (LANG): settings.txt `language` (SOTC_LANGUAGE for a
/// run), as its system code.
pub fn system_language() -> i32 {
    static LANG: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *LANG.get_or_init(|| {
        use sotc_config::settings::Language;
        let mut l = crate::config::settings().language;
        if let Ok(v) = std::env::var("SOTC_LANGUAGE") {
            match Language::ALL.iter().find(|x| x.key() == v.to_ascii_lowercase()) {
                Some(&x) => l = x,
                None => crate::warn!("SOTC_LANGUAGE={v}: not a language key (english, spanish, french, portuguese, german, japanese, ...)"),
            }
        }
        // (This title keeps every language in its pak archives, no
        // per-language archive to choose a variant by: the setting's system
        // language code.)
        let n = l.system_code();
        crate::info!("system language: {} (code {n})", l.key());
        n
    })
}

sysv! {
    // ---- AppContent
    fn sceAppContentInitialize(init: *const u8, boot: *mut u8) -> i32 {
        if !boot.is_null() { std::ptr::write_bytes(boot, 0, 40); }
        param_sfo();
        0
    }
    fn sceAppContentAppParamGetInt(id: i32, value: *mut i32) -> i32 {
        if value.is_null() { return 0x80D9_0002u32 as i32; }
        *value = match id {
            0 => 3, // SKU_FLAG_FULL
            1..=4 => sfo_int(&format!("USER_DEFINED_PARAM_{id}")).unwrap_or(0) as i32,
            _ => return 0x80D9_0002u32 as i32,
        };
        crate::debug!("sceAppContentAppParamGetInt({id}) = {}", *value);
        0
    }
    fn sceAppContentGetAddcontInfoList(label: u32, list: *mut u8, num: u32, hit: *mut u32) -> i32 {
        // (0x18 bytes each: the name, how it stands. The game asks for how many there are first, then for all; it only compares the names: 0xa46640.)
        let l = ADD_ONS.lock();
        if !hit.is_null() { *hit = l.len() as u32; }
        if !list.is_null() {
            for (i, n) in l.iter().take(num as usize).enumerate() {
                let e = list.add(i * 0x18);
                std::ptr::write_bytes(e, 0, 0x18);
                std::ptr::copy_nonoverlapping(n.as_ptr(), e, n.len().min(16));
                // (There is nothing to it but the right to it.)
                *(e.add(0x14) as *mut u32) = 0;
            }
        }
        crate::info!("the game asks for add-ons ({}): told {}", if list.is_null() { "how many" } else { "which" }, if l.is_empty() { "none".to_string() } else { l.join(", ") });
        0
    }

    // ---- UserService
    fn sceUserServiceInitialize(params: *const u8) -> i32 { 0 }
    fn sceUserServiceTerminate() -> i32 { 0 }
    fn sceUserServiceGetInitialUser(user: *mut i32) -> i32 {
        if user.is_null() { return 0x8096_0003u32 as i32; }
        *user = USER_ID;
        0
    }
    fn sceUserServiceGetLoginUserIdList(list: *mut i32) -> i32 {
        if list.is_null() { return 0x8096_0003u32 as i32; }
        *list = USER_ID;
        for i in 1..4 { *list.add(i) = -1; }
        0
    }
    fn sceUserServiceGetUserName(user: i32, name: *mut u8, size: u64) -> i32 {
        write_cstr(name, size as usize, "Hunter");
        0
    }
    fn sceUserServiceGetEvent(ev: *mut i32) -> i32 {
        if !USER_EVENT_SENT.swap(true, Ordering::SeqCst) {
            *ev = 0; // LOGIN
            *ev.add(1) = USER_ID;
            return 0;
        }
        0x8096_0007u32 as i32 // NO_EVENT
    }

    // ---- SystemService
    fn sceSystemServiceGetStatus(status: *mut u8) -> i32 {
        // SceSystemServiceStatus: int32 eventNum + 5 bools (+ reserved, left untouched).
        if !status.is_null() { std::ptr::write_bytes(status, 0, 9); }
        0
    }
    fn sceSystemServiceReceiveEvent(ev: *mut u8) -> i32 { 0x80A1_0003u32 as i32 }
    fn sceSystemServiceParamGetInt(id: i32, value: *mut i32) -> i32 {
        if value.is_null() { return 0x80A1_0002u32 as i32; }
        *value = match id {
            1 => system_language(),
            2 => 0,    // DATE_FORMAT: YYYYMMDD
            3 => 1,    // TIME_FORMAT: 24 hour
            4 => 0,    // TIME_ZONE (minutes)
            5 => 0,    // SUMMERTIME
            7 => 0,    // GAME_PARENTAL_LEVEL: off
            1000 => 1, // ENTER_BUTTON_ASSIGN: cross
            _ => {
                crate::warn!("sceSystemServiceParamGetInt: unknown id {id}");
                return 0x80A1_0002u32 as i32;
            }
        };
        0
    }
    fn sceSystemServiceParamGetString(id: i32, buf: *mut u8, size: u64) -> i32 {
        write_cstr(buf, size as usize, "PS4");
        0
    }
    fn sceSystemServiceHideSplashScreen() -> i32 {
        crate::info!("sceSystemServiceHideSplashScreen");
        0
    }

    // ---- PlayGo
    fn scePlayGoOpen(handle: *mut i32, param: *const u8) -> i32 {
        if !handle.is_null() { *handle = 1; }
        playgo_chunk_count();
        0
    }
    fn scePlayGoGetLocus(handle: i32, ids: *const u16, n: u32, loci: *mut i8) -> i32 {
        for i in 0..n as usize { *loci.add(i) = 3; } // LOCAL_FAST
        0
    }
    fn scePlayGoGetChunkId(handle: i32, out: *mut u16, n: u32, entries: *mut u32) -> i32 {
        let count = playgo_chunk_count();
        if out.is_null() {
            if !entries.is_null() { *entries = count; }
            return 0;
        }
        let k = count.min(n);
        for i in 0..k { *out.add(i as usize) = i as u16; }
        if !entries.is_null() { *entries = k; }
        0
    }
}

fixed! {
    scePlayGoInitialize => 0,
    scePlayGoSetInstallSpeed => 0,
    scePlayGoClose => 0,
    scePlayGoTerminate => 0,
    sceSystemServiceLaunchWebBrowser => 0x80A1_0002u32,
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAppContent", [sceAppContentInitialize, sceAppContentAppParamGetInt, sceAppContentGetAddcontInfoList]);
    reg!(r, "libSceUserService", [
        sceUserServiceInitialize, sceUserServiceTerminate, sceUserServiceGetInitialUser,
        sceUserServiceGetLoginUserIdList, sceUserServiceGetUserName, sceUserServiceGetEvent,
    ]);
    reg!(r, "libSceSystemService", [
        sceSystemServiceGetStatus, sceSystemServiceReceiveEvent, sceSystemServiceParamGetInt,
        sceSystemServiceParamGetString, sceSystemServiceHideSplashScreen, sceSystemServiceLaunchWebBrowser,
    ]);
    reg!(r, "libScePlayGo", [scePlayGoInitialize, scePlayGoOpen, scePlayGoGetLocus, scePlayGoGetChunkId, scePlayGoSetInstallSpeed, scePlayGoClose, scePlayGoTerminate]);
    let _ = cstr; // shared helper import
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds an SFO: header, 16-byte entries, key table, data table.
    fn sfo(entries: &[(&str, u16, Vec<u8>)]) -> Vec<u8> {
        let keys_off = 20 + 16 * entries.len();
        let mut keys = Vec::new();
        let mut data = Vec::new();
        let mut ents = Vec::new();
        for (k, fmt, v) in entries {
            ents.extend_from_slice(&(keys.len() as u16).to_le_bytes());
            ents.extend_from_slice(&fmt.to_le_bytes());
            ents.extend_from_slice(&(v.len() as u32).to_le_bytes());
            ents.extend_from_slice(&(v.len() as u32).to_le_bytes());
            ents.extend_from_slice(&(data.len() as u32).to_le_bytes());
            keys.extend_from_slice(k.as_bytes());
            keys.push(0);
            data.extend_from_slice(v);
        }
        while keys.len() % 4 != 0 {
            keys.push(0);
        }
        let mut b = Vec::new();
        b.extend_from_slice(&0x4653_5000u32.to_le_bytes());
        b.extend_from_slice(&0x0101u32.to_le_bytes());
        b.extend_from_slice(&(keys_off as u32).to_le_bytes());
        b.extend_from_slice(&((keys_off + keys.len()) as u32).to_le_bytes());
        b.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        b.extend(ents);
        b.extend(keys);
        b.extend(data);
        b
    }

    #[test]
    fn sfo_values_and_malformed_files() {
        let b = sfo(&[
            ("MAINTITLE", 0x0204, b"another port\0".to_vec()),
            ("SAVEDATA_LIST_PARAM", 0x0404, 7u32.to_le_bytes().to_vec()),
        ]);
        let m = parse_sfo(&b).unwrap();
        assert!(matches!(m.get("MAINTITLE"), Some(SfoValue::Str(s)) if s == "another port"));
        assert!(matches!(m.get("SAVEDATA_LIST_PARAM"), Some(SfoValue::Int(7))));
        // Truncated files and bad magic are rejected instead of panicking.
        for n in [0, 8, 30, b.len() - 1] {
            assert!(parse_sfo(&b[..n]).is_none(), "truncated at {n}");
        }
        let mut bad = b.clone();
        bad[0] = 1;
        assert!(parse_sfo(&bad).is_none());
    }
}
