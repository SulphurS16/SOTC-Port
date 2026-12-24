//! The port's launcher: the first start step by step, the game's files checked, the display, saves and their backups, and help when something is wrong.
//! It needs no graphics driver (the pages are drawn by the processor), works by mouse, keyboard or controller alone, and leaves when the game starts; it comes back
//! only when the game ends other than it should, to say why.
//!
//!   sotc-launcher                     the window
//!   sotc-launcher --script FILE       for tests, without a window: a line each, `up` `down` `left` `right` `ok` `back` (a key), `at X Y` `click X Y` (the mouse,
//!                                     in units of the page), `folder PATH` (what the folder dialog answers), `wait` (until the work is done), `played` (until the game it started has ended), `rows` (the page in words),
//!                                     `shot FILE [WxH]`, `ended CODE` (as if the game had)

#![cfg_attr(windows, windows_subsystem = "windows")]

mod look;
mod state;
mod sys;
mod work;

use look::{Painter, Place};
use pages::Input;
use state::{Act, State};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use work::{Told, Work};

/// Which device was used last: its buttons are named.
#[derive(Clone, Copy, PartialEq)]
enum Device {
    Keys,
    Pad(sdl::pads::Kind),
}
fn buttons(d: Device) -> Vec<(String, String)> {
    let (ok, back) = match d {
        Device::Keys => ("Enter", "Esc"),
        Device::Pad(sdl::pads::Kind::PlayStation) => ("Cross", "Circle"),
        // (Nintendo's A lies where the others have B; it is A that confirms there.)
        Device::Pad(_) => ("A", "B"),
    };
    vec![(ok.into(), "Select".into()), (back.into(), "Back".into())]
}

fn main() {
    let own = std::env::current_exe().unwrap_or_default();
    let paths = sotc_config::paths::Paths::for_exe(&own);
    let args: Vec<String> = std::env::args().skip(1).collect();
    match &args[..] {
        [how, file] if how == "--script" => return script(paths, own, file),
        // (For the build: the program's picture as a file, `n` points wide and high.)
        [how, n, file] if how == "--icon" => {
            let n = n.parse().unwrap_or(256);
            let _ = std::fs::write(file, look::icon(n).iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, (p >> 24) as u8]).collect::<Vec<u8>>());
            return;
        }
        [how, ..] if matches!(how.as_str(), "--version" | "--help" | "-h" | "/?") => return println!("Shadow of the Colossus, the PC port's launcher, version {}. It takes no options; the game's own: sotc --help", env!("CARGO_PKG_VERSION")),
        _ => {}
    }
    if let Err(e) = window(paths, own.clone()) {
        // (No window at all: the system's own box if SDL is there, else a file beside the program.)
        let t = format!("The launcher can't open its window: {e}.\n\nStart the game itself (sotc{}) beside it.", std::env::consts::EXE_SUFFIX);
        if !sdl::get().is_some_and(|s| s.say("Shadow of the Colossus", &t, true)) {
            let _ = std::fs::write(own.with_file_name("launcher-error.txt"), &t);
        }
        std::process::exit(1);
    }
}

/// USB's numbers for keys, as SDL has them.
mod key {
    pub const OK: [u16; 3] = [40, 88, 44];
    pub const BACK: [u16; 2] = [41, 42];
    pub const UP: [u16; 2] = [82, 26];
    pub const DOWN: [u16; 2] = [81, 22];
    pub const LEFT: [u16; 2] = [80, 4];
    pub const RIGHT: [u16; 2] = [79, 7];
}

fn window(paths: sotc_config::paths::Paths, own: PathBuf) -> Result<(), String> {
    use sdl::window::{Event, Options, Window};
    let beside = own.parent().map(PathBuf::from).unwrap_or_default();
    let sdl = sdl::load(&[beside.clone(), beside.join("lib")])?;
    let quiet = std::env::var_os("SOTC_LAUNCHER_QUIET").is_some();
    sdl.start_video()?;
    // As large as a window should be on this display: two thirds of its height, the design's shape.
    let high = sdl.displays().iter().find(|d| d.primary).map_or(1080, |d| d.size.1);
    let h = (high * 2 / 3).clamp(600, 1600);
    let w = Window::open(sdl, &Options { title: "Shadow of the Colossus", size: (h * 16 / 10, h), quiet, on_top: false, plain: true }, |_, _| {})?;
    w.at_least(800, 500);
    w.icon(&look::icon(64), 64, 64);
    let waker = w.waker();
    let mut work = Work::new(Arc::new(move || waker.wake()));
    work.test = quiet;
    let mut s = State::new(paths, own, &work);
    let mut painter = Painter::new();
    // (Nobody's controllers are read by a test's window.)
    let mut pads = sdl::pads::Pads::start(sdl, !quiet, None).ok();
    let (mut held, mut pointer, mut moved, mut button) = (Vec::<u16>::new(), None::<[f32; 2]>, false, false);
    let mut device = Device::Keys;
    let mut size = w.pixels();
    let (mut last, mut dirty, mut shown) = (Instant::now(), true, false);
    let mut pad_before = sdl::pads::State::default();
    let mut away = false;
    loop {
        let mut i = Input::default();
        // (Still: what happens next is waited for, a controller looked at now and then.)
        let mut next = w.next(if away { 200 } else if dirty { 0 } else { 30 });
        while let Some(e) = next {
            match e {
                Event::Close => return Ok(()),
                Event::Size(..) | Event::Displays => size = w.pixels(),
                Event::Key { key, down: true, again } if !away => {
                    device = Device::Keys;
                    i.ok |= key::OK.contains(&key) && !again;
                    i.back |= key::BACK.contains(&key) && !again;
                    if !held.contains(&key) {
                        held.push(key);
                    }
                }
                Event::Key { key, down: false, .. } => held.retain(|k| *k != key),
                Event::Focus(false) => held.clear(),
                Event::Pointer { x, y } => (pointer, moved) = (Some([x, y]), true),
                Event::Button { button: 1, down, x, y } => {
                    (pointer, moved, button) = (Some([x, y]), true, down);
                    (i.click, device) = (i.click | down, Device::Keys);
                }
                Event::Button { button: 3, down: true, .. } => i.back = true,
                Event::Wheel { y, .. } => i.wheel += y as f32,
                _ => {}
            }
            dirty = true;
            next = w.next(0);
        }
        // Controllers.
        if let Some(p) = pads.as_mut().filter(|_| !away) {
            use sdl::pads::button as b;
            p.poll();
            let mut now = sdl::pads::State::default();
            for (info, st) in p.each() {
                if st.used() {
                    device = Device::Pad(info.kind);
                }
                now.buttons |= st.buttons;
                for (a, v) in now.sticks.iter_mut().zip(st.sticks) {
                    if v.unsigned_abs() > a.unsigned_abs() {
                        *a = v;
                    }
                }
            }
            let hit = |m: u32| now.buttons & !pad_before.buttons & m != 0;
            i.ok |= hit(b::A | b::START);
            i.back |= hit(b::B);
            let far = 18000;
            i.up = now.buttons & b::UP != 0 || now.sticks[1] < -far;
            i.down = now.buttons & b::DOWN != 0 || now.sticks[1] > far;
            i.left = now.buttons & b::LEFT != 0 || now.sticks[0] < -far;
            i.right = now.buttons & b::RIGHT != 0 || now.sticks[0] > far;
            dirty |= now != pad_before;
            pad_before = now;
        }
        let any = |l: &[u16]| held.iter().any(|k| l.contains(k));
        (i.up, i.down, i.left, i.right) = (i.up || any(&key::UP), i.down || any(&key::DOWN), i.left || any(&key::LEFT), i.right || any(&key::RIGHT));
        while let Some(t) = work.next() {
            dirty = true;
            let ended = matches!(t, Told::Ended(_));
            let act = s.told(t, &work);
            if ended {
                if act == Some(Act::Quit) {
                    return Ok(());
                }
                away = false;
                w.raise();
            }
        }
        if away {
            continue;
        }
        if !dirty && !s.busy() && held.is_empty() && !(i.up || i.down || i.left || i.right) {
            last = Instant::now();
            continue;
        }
        let page = s.page();
        let around = look::Around { buttons: buttons(device), ..s.around() };
        let place = Place::new((size.0 as usize, size.1 as usize), &around, &painter.words);
        i.time = last.elapsed().as_secs_f32().min(0.1);
        last = Instant::now();
        i.pointer = pointer.map(|p| place.point(p[0], p[1]));
        (i.moved, i.held) = (std::mem::take(&mut moved), button);
        let before = s.book().clone();
        for d in s.book().work(&page, &place.look, &i) {
            match s.done(d, &work) {
                Some(Act::Quit) => return Ok(()),
                Some(Act::Play) => {
                    away = true;
                    held.clear();
                    w.hide();
                }
                Some(Act::Open(p)) => {
                    sdl.open(&p.to_string_lossy());
                }
                Some(Act::Folder(from)) => {
                    let (to, wake) = (work.to.clone(), work.wake.clone());
                    w.pick_folder(from.as_deref(), move |d| {
                        let _ = to.send(Told::Folder(d));
                        wake();
                    });
                }
                None => {}
            }
        }
        if away {
            continue;
        }
        // (The page may be another one now; what glides comes to its place first.)
        let page = s.page();
        let around = look::Around { buttons: buttons(device), ..s.around() };
        dirty = s.book().glides(&before);
        if size.0 > 0 && size.1 > 0 {
            let c = painter.paint((size.0 as usize, size.1 as usize), &page, s.book(), &around);
            w.picture(&c.px, c.w, c.h);
        }
        if !shown {
            shown = true;
            w.show();
            if quiet {
                sys::behind(w.raw());
            }
        }
        // (No faster than anybody sees.)
        std::thread::sleep(Duration::from_millis(7).saturating_sub(last.elapsed()));
    }
}

/// The same without a window, by a file's lines; what it finds goes to `<file>.out`.
fn script(paths: sotc_config::paths::Paths, own: PathBuf, file: &str) {
    use std::fmt::Write;
    let mut work = Work::new(Arc::new(|| {}));
    work.test = true;
    let mut s = State::new(paths, own, &work);
    let mut painter = Painter::new();
    let mut out = String::new();
    let size = (1152usize, 720usize);
    let (mut folder, mut acts) = (None::<PathBuf>, Vec::new());
    for l in std::fs::read_to_string(file).unwrap_or_default().lines() {
        let (what, rest) = l.trim().split_once(' ').unwrap_or((l.trim(), ""));
        let mut i = Input { time: 0.05, ..Input::default() };
        let numbers: Vec<f32> = rest.split_whitespace().filter_map(|n| n.parse().ok()).collect();
        match what {
            "" | "#" => continue,
            "up" => i.up = true,
            "down" => i.down = true,
            "left" => i.left = true,
            "right" => i.right = true,
            "ok" => i.ok = true,
            "back" => i.back = true,
            "at" | "click" if numbers.len() == 2 => (i.pointer, i.moved, i.click, i.held) = (Some([numbers[0], numbers[1]]), true, what == "click", what == "click"),
            "folder" => folder = Some(PathBuf::from(rest)),
            "ended" => {
                let a = s.told(Told::Ended(rest.trim().parse().unwrap_or(1)), &work);
                acts.extend(a);
            }
            "wait" => {
                // (Until nothing has come for a while.)
                while let Some(t) = work.wait(if rest.is_empty() { 1500 } else { rest.parse().unwrap_or(1500) }) {
                    acts.extend(s.told(t, &work));
                }
            }
            "played" => {
                // (Until the game it started has ended.)
                while let Some(t) = work.wait(rest.parse().unwrap_or(3_600_000)) {
                    let over = matches!(t, Told::Ended(_));
                    acts.extend(s.told(t, &work));
                    if over {
                        break;
                    }
                }
            }
            "rows" => {
                let (p, a) = (s.page(), s.around());
                let _ = writeln!(out, "== {}{}", p.title, a.step.map_or(String::new(), |(k, n)| format!(" ({k} of {n})")));
                if !a.note.is_empty() {
                    let _ = writeln!(out, "   {}{}", if a.wrong { "! " } else { "" }, a.note);
                }
                for (k, r) in p.rows.iter().enumerate() {
                    let v = match &r.what {
                        pages::What::Press(t) | pages::What::Keys(t) => t.clone(),
                        pages::What::Choice { text, .. } => format!("< {text} >"),
                        pages::What::Bar { text, .. } => text.clone(),
                        pages::What::Heading => "---".into(),
                    };
                    let _ = writeln!(out, " {} {}  [{v}]{}", if k == s.book().row { ">" } else { " " }, r.label, r.off.as_ref().map_or(String::new(), |o| format!("  (off: {o})")));
                }
            }
            "shot" => {
                let mut w = rest.split_whitespace();
                let to = w.next().unwrap_or("launcher.png");
                let px = w.next().and_then(|v| v.split_once('x')).and_then(|(a, b)| Some((a.parse().ok()?, b.parse().ok()?))).unwrap_or(size);
                let page = s.page();
                let around = look::Around { buttons: buttons(Device::Keys), ..s.around() };
                let place = Place::new(px, &around, &painter.words);
                s.book().settle(&page, &place.look);
                let c = painter.paint(px, &page, s.book(), &around);
                let _ = std::fs::write(to, canvas::encode(&c));
            }
            o => {
                let _ = writeln!(out, "?? {o}");
            }
        }
        let page = s.page();
        let place = Place::new(size, &s.around(), &painter.words);
        for d in s.book().work(&page, &place.look, &i) {
            let a = s.done(d, &work);
            if let Some(f) = matches!(a, Some(Act::Folder(_))).then(|| folder.take()).flatten() {
                let _ = work.to.send(Told::Folder(Some(f)));
                while let Some(t) = work.wait(300) {
                    s.told(t, &work);
                }
            } else {
                acts.extend(a);
            }
        }
        // (Let go again; the page may be another one now.)
        let page = s.page();
        let place = Place::new(size, &s.around(), &painter.words);
        s.book().work(&page, &place.look, &Input { time: 0.05, ..Input::default() });
        for a in acts.drain(..) {
            let _ = writeln!(out, "-> {a:?}");
        }
    }
    let _ = std::fs::write(format!("{file}.out"), out);
}
