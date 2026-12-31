//! The port's launcher: the game's folder and what may be wrong with it, every PC setting, keys and buttons, saves and their backups, updates, links, and help when the game ended other than
//! it should. A plain window drawn by the processor, so that it opens where the game itself can't; mouse, keyboard or controller each do for all of it. It goes while the game runs.
//!
//!   sotc-launcher                  the window
//!   sotc-launcher --ended CODE     the same, with what is to say about the game's end (for the game's program, when nobody else would tell)
//!   sotc-launcher --play           the same as Play pressed at once (the game's program opens it so when it was started by itself and its shaders aren't prepared yet)
//!   sotc-launcher --fetch-dlss     without a window: fetches NVIDIA's file for DLSS, for the game's own page (how far it is in percent, a line each, then `ready`, or what is wrong)
//!   sotc-launcher --updated        the same as the first, after an update (the launcher before waits for its window)
//!   sotc-launcher --script FILE    for tests, without a window: see `script`
//!   sotc-launcher --icon N FILE    for the build: the programs' picture as a file, N points wide and high
//!
//! For tests: `SOTC_LAUNCHER_QUIET=1` keeps the window behind all others and reads nobody's controllers, `SOTC_LAUNCHER_ENDS=<seconds>` closes it, `SOTC_LAUNCHER_LANGUAGE=<de>`.

#![cfg_attr(windows, windows_subsystem = "windows")]

mod app;
mod dlss;
mod http;
mod icon;
mod letters;
mod remove;
mod sys;
mod ui;
mod update;
mod work;

use app::{Act, App, Opened};
use canvas::Canvas;
use letters::Words;
use sdl::pads::{Pads, State, button};
use sdl::window::{Event, Options, Window, keys};
use sotc_config::bindings::{Input as Bound, PadInput};
use sotc_config::paths::Paths;
use sotc_config::table::Here;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};
use ui::{Input, Key, Stay, Ui};
use work::{For, Told, Work};

pub const NAME: &str = "Shadow of the Colossus";
/// The window's size, in ninety-sixths of an inch.
const SIZE: (f32, f32) = (780.0, 600.0);

fn main() {
    let own = std::env::current_exe().unwrap_or_default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let mut opened = Opened::ByThePlayer;
    match args[..] {
        ["--script", file] => return script(own, Path::new(file)),
        ["--ended", code] => opened = code.parse().map_or(opened, Opened::Ended),
        ["--play"] => opened = Opened::ToPlay,
        ["--fetch-dlss"] => return fetch_dlss(&own),
        ["--icon", n, file] => {
            let px = icon::icon(n.parse().unwrap_or(256));
            return drop(std::fs::write(file, px.iter().flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, *p as u8, (p >> 24) as u8]).collect::<Vec<u8>>()));
        }
        _ => {}
    }
    if let Err(e) = window(&own, opened, args == ["--updated"]) {
        // (No window at all: the system's own box if SDL is there, else a file beside the program.)
        let text = format!("{}\n\n{e}", sotc_config::words::t("The launcher can't open its window. Unzip the whole download again."));
        if !sdl::get().is_some_and(|s| s.say(NAME, &text, true)) {
            let _ = std::fs::write(own.with_file_name("launcher-error.txt"), text);
        }
        std::process::exit(1);
    }
}

/// For the game, which reaches no network itself.
fn fetch_dlss(own: &Path) {
    use std::io::Write;
    let tell = |t: &str| {
        let mut o = std::io::stdout();
        let _ = writeln!(o, "{t}").and_then(|()| o.flush());
    };
    let last = std::cell::Cell::new(u32::MAX);
    let r = dlss::fetch(&dlss::place(&Paths::for_exe(own)), |f| {
        let n = (f * 100.0) as u32;
        if last.replace(n) != n {
            tell(&n.to_string());
        }
    });
    tell(&r.map_or_else(|e| e, |()| "ready".into()));
}

/// The screens' names, the sizes and rates they have, and the size and rate of the first one.
fn screens(s: &sdl::Sdl, app: &mut App) {
    let l = s.displays();
    let mut rates: Vec<u32> = l.iter().flat_map(|d| d.modes.iter().map(|m| m.rate).chain([d.desktop.rate])).map(|r| r.round() as u32).filter(|r| *r >= 50).collect();
    rates.sort_unstable_by(|a, b| b.cmp(a));
    rates.dedup();
    let first = l.iter().find(|d| d.primary).or(l.first());
    let sizes = l.iter().flat_map(|d| d.modes.iter().map(|m| m.size)).collect();
    app.screens(Here { monitors: sdl::window::names(&l), sizes, rates, screen: first.map(|d| d.size), hz: first.map(|d| d.desktop.rate.round() as u32), hdr: first.map(|d| d.hdr), ..Here::default() });
}

/// Waits for the input that a control is to have.
#[derive(Default)]
struct Catch {
    /// What the controller held when it began.
    held: Option<(u32, [bool; 2])>,
}
impl Catch {
    fn pad(&mut self, s: &State) -> Option<PadInput> {
        let now = (s.buttons, s.triggers.map(|t| t > 16000));
        let Some(held) = self.held else {
            self.held = Some(now);
            return None;
        };
        const BUTTONS: [(u32, PadInput); 20] = [
            (button::A, PadInput::A), (button::B, PadInput::B), (button::X, PadInput::X), (button::Y, PadInput::Y), (button::LB, PadInput::LB), (button::RB, PadInput::RB), (button::LS, PadInput::LS),
            (button::RS, PadInput::RS), (button::START, PadInput::Start), (button::BACK, PadInput::Back), (button::UP, PadInput::Up), (button::DOWN, PadInput::Down), (button::LEFT, PadInput::Left),
            (button::RIGHT, PadInput::Right), (button::TOUCHPAD, PadInput::Touchpad), (button::MISC, PadInput::Share), (button::PADDLE1, PadInput::Paddle1), (button::PADDLE2, PadInput::Paddle2),
            (button::PADDLE3, PadInput::Paddle3), (button::PADDLE4, PadInput::Paddle4),
        ];
        let new = now.0 & !held.0;
        let triggers = [PadInput::LT, PadInput::RT];
        let hit = BUTTONS.iter().find(|b| new & b.0 != 0).map(|b| b.1).or_else(|| (0..2).find(|&i| now.1[i] && !held.1[i]).map(|i| triggers[i]));
        self.held = Some((held.0 & now.0, [held.1[0] && now.1[0], held.1[1] && now.1[1]]));
        hit
    }
}

fn window(own: &Path, opened: Opened, updated: bool) -> Result<(), String> {
    let paths = Paths::for_exe(own);
    let quiet = std::env::var_os("SOTC_LAUNCHER_QUIET").is_some();
    let beside = own.parent().map(Path::to_path_buf).unwrap_or_default();
    let s = sdl::load(&[beside.clone(), beside.join("lib")])?;
    let recovered = !updated && update::recover(&paths.exe_dir);
    sotc_config::bindings::SIGN.set(sys::key_sign).ok();
    sotc_config::bindings::PLACE.set(sys::key_there).ok();
    s.hint("SDL_VIDEO_ALLOW_SCREENSAVER", "1");
    let title = format!("{NAME} {}", sotc_config::VERSION);
    let w = Window::open(s, &Options { title: &title, size: (SIZE.0 as u32, SIZE.1 as u32), quiet, on_top: false, plain: true }, |_, _| {})?;
    let mut k = w.scale();
    // (Never larger than the screen.)
    let most = s.displays().iter().find(|d| d.id == w.display()).map_or((1920, 1080), |d| d.size);
    k = k.min(most.0 as f32 * 0.95 / SIZE.0).min(most.1 as f32 * 0.88 / SIZE.1).max(0.7);
    w.resize((SIZE.0 * k) as u32, (SIZE.1 * k) as u32);
    // (On Windows the window has the program's own, which has each size drawn for itself.)
    if cfg!(not(windows)) {
        w.icon(&icon::icon(128), 128, 128);
    }
    sys::light_frame(w.raw());
    let waker = w.waker();
    let mut work = Work::new(Arc::new(move || waker.wake()));
    work.test = quiet;
    let mut app = App::new(paths, own.to_path_buf(), opened, work);
    screens(s, &mut app);
    if !quiet {
        app.sound(s.sound_devices().into_iter().map(|d| d.name).collect());
    }
    if recovered {
        app.recovered();
    }
    let mut pads = if quiet { None } else { Pads::start(s, true, None).ok() };
    let mut fonts = (sotc_config::words::spoken(), app::letters());
    let mut paper = Canvas::new(1, 1);
    let mut stay = Stay::default();
    let (mut pointer, mut held, mut shown, mut hidden, mut writing) = (None, false, false, false, false);
    // Since when the window is to go: once the game's is in front. (Gone before that, another program's would be, and the game's comes up behind it.)
    let mut leaves = None::<Instant>;
    let (mut catch, mut shift, mut ctrl) = (None::<Catch>, false, false);
    let mut before = State::default();
    // When a direction held on a controller goes on.
    let mut goes = Instant::now();
    let mut dirty = true;
    let ends = std::env::var("SOTC_LAUNCHER_ENDS").ok().and_then(|v| v.parse().ok()).map(|s| Instant::now() + Duration::from_secs_f32(s));
    // (Gone from the screen at once: what still prepares the game may take a moment to end.)
    let over = || {
        w.hide();
        Ok(())
    };
    loop {
        if ends.is_some_and(|e| Instant::now() > e) {
            return over();
        }
        let mut inputs = Vec::new();
        let mut next = w.next(if dirty { 0 } else if hidden { 500 } else if pads.as_ref().is_some_and(|p| p.each().next().is_some()) { 16 } else if app.busy() { 50 } else { 250 });
        while let Some(e) = next {
            dirty = true;
            let mut i = Input::default();
            match e {
                Event::Close => {
                    if app.closing() {
                        return over();
                    }
                }
                Event::Key { key, down, again } if catch.is_some() => {
                    // (A key like Shift counts as any other: the game has it alone.)
                    if down && !again {
                        if key == keys::ESCAPE {
                            app.caught(None);
                            catch = None;
                        } else if app.catching() == Some(false)
                            && let Some(vk) = sys::code_of(key)
                        {
                            app.caught(Some(Bound::Key(vk)));
                            catch = None;
                        }
                    }
                }
                Event::Key { key, down, .. } if matches!(key, 224 | 225 | 228 | 229) => *(if matches!(key, 225 | 229) { &mut shift } else { &mut ctrl }) = down,
                Event::Key { key, down: true, .. } => {
                    i.key = match key {
                        keys::ENTER | keys::ENTER2 => Some(Key::Ok),
                        keys::SPACE if !stay.writing() => Some(Key::Ok),
                        keys::ESCAPE => Some(Key::Back),
                        keys::BACKSPACE => Some(Key::Erase),
                        keys::UP => Some(Key::Up),
                        keys::DOWN => Some(Key::Down),
                        keys::LEFT => Some(Key::Left),
                        keys::RIGHT => Some(Key::Right),
                        keys::TAB if ctrl => Some(if shift { Key::PreviousTab } else { Key::NextTab }),
                        keys::TAB => Some(if shift { Key::Previous } else { Key::Next }),
                        75 => Some(Key::PreviousTab),
                        78 => Some(Key::NextTab),
                        // (Ctrl and V.)
                        25 if ctrl && stay.writing() => {
                            i.text = s.clipboard();
                            None
                        }
                        _ => None,
                    }
                }
                Event::Text(t) => i.text = t,
                Event::Pointer { x, y } => (pointer, i.moved) = (Some((x / k, y / k)), true),
                Event::Button { button, down: true, .. } if catch.is_some() => {
                    if app.catching() == Some(false) {
                        // (SDL's 1 left, 2 middle, 3 right; the game's 0 left, 1 right, 2 middle.)
                        app.caught(Some(Bound::Mouse(match button { 2 => 2, 3 => 1, b => b.saturating_sub(1).min(4) })));
                        catch = None;
                    }
                }
                Event::Button { button: 1, down, x, y } => {
                    (pointer, held, i.click) = (Some((x / k, y / k)), down, down);
                }
                Event::Wheel { y, .. } if catch.is_some() => {
                    if app.catching() == Some(false) && y != 0 {
                        app.caught(Some(if y > 0 { Bound::WheelUp } else { Bound::WheelDown }));
                        catch = None;
                    }
                }
                Event::Wheel { y, .. } => i.wheel = y as f32,
                Event::Displays => screens(s, &mut app),
                // (The game may have changed its settings meanwhile.)
                Event::Focus(true) => {
                    app.read_again();
                    app.look_at_program();
                    sys::light_frame(w.raw());
                }
                Event::Focus(false) => {
                    (shift, ctrl) = (false, false);
                    if leaves.take().is_some() {
                        hidden = true;
                        w.hide();
                    }
                }
                _ => {}
            }
            inputs.push(i);
            next = w.next(0);
        }
        if let Some(p) = pads.as_mut().filter(|_| !hidden) {
            p.poll();
            let mut now = State::default();
            for (info, st) in p.each() {
                app.playstation = info.kind == sdl::pads::Kind::PlayStation;
                now.buttons |= st.buttons;
                for (a, b) in now.sticks.iter_mut().zip(st.sticks) {
                    if b.unsigned_abs() > a.unsigned_abs() { *a = b }
                }
                for (a, b) in now.triggers.iter_mut().zip(st.triggers) {
                    *a = (*a).max(b);
                }
            }
            if let Some(c) = catch.as_mut() {
                if app.catching() == Some(true) && let Some(n) = c.pad(&now) {
                    app.caught_button(Some(n));
                    catch = None;
                    dirty = true;
                }
            } else {
                let far = 18000;
                for (n, b) in [(1, button::DOWN), (0, button::RIGHT)] {
                    if now.sticks[n] > far { now.buttons |= b }
                }
                for (n, b) in [(1, button::UP), (0, button::LEFT)] {
                    if now.sticks[n] < -far { now.buttons |= b }
                }
                let new = now.buttons & !before.buttons;
                let ways = [(button::UP, Key::Up), (button::DOWN, Key::Down), (button::LEFT, Key::Left), (button::RIGHT, Key::Right)];
                let goes_on = now.buttons & ways.iter().fold(0, |m, w| m | w.0) != 0 && Instant::now() >= goes;
                if new != 0 {
                    goes = Instant::now() + Duration::from_millis(400);
                } else if goes_on {
                    goes = Instant::now() + Duration::from_millis(90);
                }
                for (b, key) in ways.into_iter().chain([(button::A, Key::Ok), (button::START, Key::Ok), (button::B, Key::Back), (button::LB, Key::PreviousTab), (button::RB, Key::NextTab)]) {
                    if new & b != 0 || goes_on && ways.iter().any(|w| w.0 == b) && now.buttons & b != 0 {
                        inputs.push(Input { key: Some(key), ..Input::default() });
                        dirty = true;
                    }
                }
            }
            before = now;
        }
        while let Some(t) = app.work.next() {
            app.told(t);
            dirty = true;
        }
        dirty |= app.busy();
        if leaves.is_some_and(|l| l.elapsed() > Duration::from_secs(10)) {
            (leaves, hidden) = (None, true);
            w.hide();
        }
        if !dirty && !hidden {
            continue;
        }
        // (Each input has a picture of its own: what one of them opens, the next one is for.)
        if inputs.is_empty() {
            inputs.push(Input::default());
        }
        if !hidden {
            let (pw, ph) = w.pixels();
            for mut i in inputs {
                (i.pointer, i.held) = (pointer, held);
                // (Another language was chosen: it may be written with other letters.)
                if fonts.0 != sotc_config::words::spoken() {
                    fonts = (sotc_config::words::spoken(), app::letters());
                }
                dirty = picture(&mut app, &mut paper, &*fonts.1, (pw, ph), k, i, &mut stay);
            }
            if pw > 0 && ph > 0 {
                w.picture(&paper.px, paper.w, paper.h);
            }
            if app.catching().is_some() && catch.is_none() {
                catch = Some(Catch::default());
            }
            if stay.writing() != writing {
                writing = !writing;
                w.text(writing.then_some((0, 0, 10, 10)));
            }
        }
        if !std::mem::replace(&mut shown, true) {
            w.show();
            if quiet {
                sys::behind(w.raw());
            }
            sys::light_frame(w.raw());
            // (Shown it wants its picture once more.)
            dirty = true;
            if updated {
                app.updated();
            }
        }
        for a in std::mem::take(&mut app.acts) {
            match a {
                Act::Close => return over(),
                // (A test's window is never in front.)
                Act::Hide if quiet => {
                    hidden = true;
                    w.hide();
                }
                Act::Hide => leaves = Some(Instant::now()),
                Act::Show if leaves.take().is_some() && !hidden => {}
                Act::Show if hidden => {
                    (hidden, dirty) = (false, true);
                    if quiet {
                        w.show();
                        sys::behind(w.raw());
                    } else {
                        w.raise();
                    }
                }
                Act::Show => {}
                Act::Open(to) => {
                    s.open(&to);
                }
                Act::File(f) => {
                    if !sys::show(&f) {
                        s.open(&f.parent().unwrap_or(&f).to_string_lossy());
                    }
                }
                Act::Pick(what, from) => {
                    let tell = app.work.tell.clone();
                    w.pick_folder(from.as_deref(), move |p| tell.tell(Told::Picked(what, p)));
                }
            }
        }
    }
}

/// One picture of the window, after one input. Whether another has to follow.
fn picture(app: &mut App, paper: &mut Canvas, fonts: &dyn Words, (w, h): (u32, u32), k: f32, i: Input, stay: &mut Stay) -> bool {
    let (w, h) = (w.max(1) as usize, h.max(1) as usize);
    if (paper.w, paper.h) != (w, h) {
        *paper = Canvas::new(w, h);
    }
    let again = app.draw(Ui::new(paper, fonts, k, i, stay));
    let turned = std::mem::take(&mut app.turned);
    if turned {
        stay.turn();
    }
    again || turned
}

/// The same without a window, by a file's lines, for tests: `opened play|CODE` (why it was opened), `size W H SCALE`, `language NAME`, `at X Y`, `click X Y`, `wheel N`, `key NAME`, `text ...`,
/// `page NAME`, `choose KEY VALUE` (from its list), `catch KEY`, `button NAME` (an input given to the control that waits), `picked game|saves|import PATH`, `wait MS [NAME...]` (what comes until then, or until one of these came,
/// with a picture every twentieth of a second as long as something moves), `ended CODE`, `value KEY`, `said`, `above` (what stands above the buttons, in the player's language), `files`, `shot FILE`. What
/// it finds goes to `FILE.out`.
fn script(own: PathBuf, file: &Path) {
    let text = std::fs::read_to_string(file).unwrap_or_default();
    let paths = Paths::for_exe(&own);
    sotc_config::bindings::SIGN.set(sys::key_sign).ok();
    sotc_config::bindings::PLACE.set(sys::key_there).ok();
    // (Unless the player's settings say another one.)
    // SAFETY: nothing else runs yet.
    unsafe { std::env::set_var("SOTC_LAUNCHER_SYSTEM", text.lines().find_map(|l| l.strip_prefix("language ")).map_or("en", str::trim)) };
    let recovered = update::recover(&paths.exe_dir);
    let mut work = Work::new(Arc::new(|| {}));
    work.test = true;
    let opened = match text.lines().find_map(|l| l.strip_prefix("opened ")).map(str::trim) {
        Some("play") => Opened::ToPlay,
        Some(c) => c.parse().map_or(Opened::ByThePlayer, Opened::Ended),
        None => Opened::ByThePlayer,
    };
    let mut app = App::new(paths, own, opened, work);
    app.screens(Here { monitors: vec!["A Screen".into(), "Another".into()], sizes: vec![(2560, 1440), (1920, 1080)], rates: vec![165, 144, 60], screen: Some((2560, 1440)), hz: Some(165), hdr: Some(false), ..Here::default() });
    app.sound(vec!["Speakers".into(), "Headphones".into()]);
    if recovered {
        app.recovered();
    }
    let mut fonts = (sotc_config::words::spoken(), app::letters());
    let (mut paper, mut stay) = (Canvas::new(1, 1), Stay::default());
    let (mut size, mut k, mut pointer) = ((SIZE.0 as u32, SIZE.1 as u32), 1.0f32, None);
    let mut out = String::new();
    for l in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let (what, rest) = l.split_once(' ').unwrap_or((l, ""));
        let n: Vec<f32> = rest.split_whitespace().filter_map(|v| v.parse().ok()).collect();
        let mut i = Input::default();
        match what {
            "language" | "opened" => continue,
            "size" if n.len() == 3 => (size, k) = (((n[0] * n[2]) as u32, (n[1] * n[2]) as u32), n[2]),
            "at" | "click" if n.len() == 2 => (pointer, i.moved, i.click) = (Some((n[0], n[1])), true, what == "click"),
            "wheel" => i.wheel = n.first().copied().unwrap_or(1.0),
            "key" => {
                i.key = Some(match rest { "up" => Key::Up, "down" => Key::Down, "left" => Key::Left, "right" => Key::Right, "ok" => Key::Ok, "back" => Key::Back, "next" => Key::Next, "previous" => Key::Previous, "tab" => Key::NextTab, _ => Key::Erase });
            }
            "text" => i.text = rest.to_string(),
            "page" => app.turn_to(rest),
            "choose" => {
                let (k, v) = rest.split_once(' ').unwrap_or((rest, ""));
                app.choose(k, v);
            }
            "catch" => app.caught(sotc_config::bindings::parse_input(rest)),
            "button" => app.caught_button(sotc_config::bindings::parse_pad_input(rest)),
            "picked" => {
                let (w, p) = rest.split_once(' ').unwrap_or((rest, ""));
                app.told(Told::Picked(match w { "saves" => For::Saves, "import" => For::Import, _ => For::Game }, Some(p.into())));
            }
            "ended" => app.told(Told::Ended(rest.parse().unwrap_or(1))),
            "updated" => app.updated(),
            "wait" => {
                let (ms, names) = rest.split_once(' ').unwrap_or((rest, "-"));
                let end = Instant::now() + Duration::from_millis(ms.parse().unwrap_or(1000));
                while let left @ 1.. = end.saturating_duration_since(Instant::now()).as_millis() as u64 {
                    if app.busy() {
                        picture(&mut app, &mut paper, &*fonts.1, size, k, Input { pointer, ..Input::default() }, &mut stay);
                    }
                    let Some(t) = app.work.wait(left.min(50)) else { continue };
                    let said = format!("{t:?}");
                    if !matches!(t, Told::Far(_) | Told::Reading(_) | Told::Preparing(..)) {
                        out += &format!("told: {}\n", said.chars().take(160).collect::<String>());
                    }
                    app.told(t);
                    if names.split(' ').any(|n| said.starts_with(n) || said.contains(&format!(", {n}"))) {
                        break;
                    }
                }
            }
            "value" => out += &format!("{rest} = {}\n", app.value(rest)),
            "said" => out += &format!("said: {}\n", app.said()),
            "above" => out += &format!("above: {}\n", app.above),
            "files" => out += &format!("files: {}\n", app.files()),
            "shot" => {
                // (What came of the line before is seen.)
                while picture(&mut app, &mut paper, &*fonts.1, size, k, Input { pointer, ..Input::default() }, &mut stay) {}
                let _ = std::fs::write(rest, canvas::encode(&paper));
                continue;
            }
            o => out += &format!("?? {o}\n"),
        }
        i.pointer = pointer;
        if fonts.0 != sotc_config::words::spoken() {
            fonts = (sotc_config::words::spoken(), app::letters());
        }
        let mut again = picture(&mut app, &mut paper, &*fonts.1, size, k, i, &mut stay);
        for _ in 0..3 {
            if again {
                again = picture(&mut app, &mut paper, &*fonts.1, size, k, Input { pointer, ..Input::default() }, &mut stay);
            }
        }
        for a in app.acts.drain(..) {
            out += &format!("-> {a:?}\n");
        }
    }
    let mut to = file.as_os_str().to_os_string();
    to.push(".out");
    let _ = std::fs::write(to, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_controller_gives_what_it_did_not_hold_before() {
        let mut c = Catch::default();
        let s = |b: u32, r: i16| State { buttons: b, triggers: [0, r], ..State::default() };
        assert_eq!((c.pad(&s(button::A, 0)), c.pad(&s(button::A, 0)), c.pad(&s(0, 0))), (None, None, None));
        assert_eq!(c.pad(&s(button::A, 0)), Some(PadInput::A));
        let mut c = Catch::default();
        assert_eq!((c.pad(&s(0, 0)), c.pad(&s(0, 30000))), (None, Some(PadInput::RT)));
    }
}
