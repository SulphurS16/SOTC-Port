//! C++'s streams to the console (`cout` and its kin), as far as games know them: they keep where they are, for messages they don't write. They are there, and take nothing: each says that it
//! is broken, so whatever is written to it is dropped before anything of it is looked at.
//!
//! What streams of a game's own need besides (locales, their facets) is not here. In Shadow of the Colossus only its makers' tools have some, a list of what is loaded and a log for a tool on
//! another machine; nobody calls them in the game. Whoever does ends it with a word (`no_streams`).

pub fn table(l: &mut Vec<(&'static str, u64, bool)>) {
    functions!(l, nothing = "_ZNSt8ios_base4InitC1Ev", nothing = "_ZNSt8ios_base4InitD1Ev", nothing = "_ZNSt6_WinitC1Ev", nothing = "_ZNSt6_WinitD1Ev", locale_names = "_ZNSt8_LocinfoC1EPKc", nothing = "_ZNSt8_LocinfoD1Ev");
    for (i, n) in ["_ZSt3cin", "_ZSt4wcin", "_ZSt4cout", "_ZSt5wcout", "_ZSt4cerr", "_ZSt5wcerr"].into_iter().enumerate() {
        l.push((n, &STREAMS[i] as *const _ as u64, true));
    }
    l.push(("_ZSt7_BADOFF", &BAD_PLACE as *const _ as u64, true));
    // (Marks a program leaves to say that it wants a C library at all.)
    l.push(("Need_sceLibc", &BAD_PLACE as *const _ as u64, true));
    l.push(("Need_sceLibcInternal", &BAD_PLACE as *const _ as u64, true));
    functions!(l, no_streams = "_ZNSt6locale16_GetgloballocaleEv", no_streams = "_ZNSt6locale5_InitEv", no_streams = "_ZNSt6locale7_Locimp7_AddfacEPNS_5facetEm", no_streams = "_ZNSt6locale7_LocimpC1ERKS0_",
        no_streams = "_ZNSt6locale5facet9_RegisterEv", no_streams = "_ZNSt8ios_baseD2Ev", no_streams = "_ZSt17iostream_categoryv", no_streams = "_Getpmbstate", no_streams = "_Getpwcstate");
    for n in ["_ZNSt6locale2id7_Id_cntE", "_ZNSt7codecvtIwc9_MbstatetE2idE", "_ZNSt5ctypeIcE2idE", "_ZNSt7num_putIcSt19ostreambuf_iteratorIcSt11char_traitsIcEEE2idE",
        "_ZTVSt7num_putIcSt19ostreambuf_iteratorIcSt11char_traitsIcEEE", "_ZSt4_Fpz", NO_LOCALE] {
        l.push((n, &NOTHING as *const _ as u64, true));
    }
}

/// A place in a stream that is none.
static BAD_PLACE: i64 = -1;

/// A stream: its functions, then (one word further on for those that are read) what all have in common.
#[repr(C, align(16))]
struct Stream {
    functions: &'static usize,
    rest: [u32; 126],
}
/// (The word three before the functions says where the common part begins.)
static READ: [usize; 8] = [16, 0, 0, 0, 0, 0, 0, 0];
static WRITTEN: [usize; 8] = [8, 0, 0, 0, 0, 0, 0, 0];
const BROKEN: u32 = 4;
const fn stream(read: bool) -> Stream {
    let mut rest = [0; 126];
    // (Its state: 16 bytes into the common part.)
    rest[(if read { 16 } else { 8 } + 16 - 8) / 4] = BROKEN;
    Stream { functions: if read { &READ[3] } else { &WRITTEN[3] }, rest }
}
static STREAMS: [Stream; 6] = [stream(true), stream(true), stream(false), stream(false), stream(false), stream(false)];

/// What a stream's store without a locale of its own points to. (Known by its number alone, as games ask for it: the name hashes to `Qoo175Ig+-k`.)
pub const NO_LOCALE: &str = "#Qoo175Ig+-k";
/// Parts of locales and facets nobody looks at.
#[repr(align(16))]
struct Nothing(#[allow(dead_code)] [u64; 16]);
static NOTHING: Nothing = Nothing([0; 16]);

game! {
fn no_streams() {
    crate::stop("C++ streams of the game's own")
}
fn nothing() {}
/// What a locale is called while its parts are made: an object of 0x70 bytes that only the library looks into.
fn locale_names(at: *mut u8, _name: *const u8) {
    std::ptr::write_bytes(at, 0, 0x70);
}
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_stream_says_it_is_broken() {
        for s in &super::STREAMS {
            let p = s as *const _ as *const u8;
            unsafe {
                let functions = *(p as *const *const usize);
                let common = p.add(*functions.sub(3));
                assert_eq!(*(common.add(16) as *const u32), 4);
            }
        }
    }
}
