//! With SDL's library (in `local/sdl3/out`; without it there is nothing to test): controllers that aren't there, through all of SDL's way. No window, no sound,
//! no real device is touched.
use sdl::pads::{Kind, Pads, State, Virtual, button};

#[test]
fn controllers_come_are_used_and_go() {
    let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/sdl3/out");
    if !folder.join(sdl::LIBRARY).is_file() {
        eprintln!("no {} in {}: not tested", sdl::LIBRARY, folder.display());
        return;
    }
    let s = sdl::load(&[folder]).unwrap();
    assert!(s.version >= (3, 4, 0));
    let mut pads = Pads::start(s, false, None).unwrap();
    let wait = |pads: &mut Pads| {
        std::thread::sleep(std::time::Duration::from_millis(260));
        pads.poll()
    };
    assert!(!wait(&mut pads) && pads.each().count() == 0, "a real controller was read");

    let xbox = Virtual::new(s, Kind::Xbox).unwrap();
    assert!(wait(&mut pads));
    assert_eq!(pads.each().map(|(i, _)| i.kind).collect::<Vec<_>>(), [Kind::Xbox]);
    // Every button by itself, both triggers, both sticks.
    for b in (0..20).map(|b| 1 << b) {
        xbox.set(&State { buttons: b, ..State::default() });
        pads.poll();
        assert_eq!(pads.each().next().unwrap().1.buttons, b, "button {b:#x}");
    }
    let pushed = State { sticks: [-32768, 32767, 12345, -54], triggers: [32767, 100], ..State::default() };
    xbox.set(&pushed);
    pads.poll();
    let got = *pads.each().next().unwrap().1;
    assert_eq!(got.sticks, pushed.sticks);
    assert!(got.triggers[0] >= 32765 && (got.triggers[1] - 100).abs() <= 2, "{:?}", got.triggers);

    // A second one beside it, with its touch surface.
    let sony = Virtual::new(s, Kind::PlayStation).unwrap();
    assert!(wait(&mut pads));
    sony.set(&State { buttons: button::TOUCHPAD | button::A, touch: [Some((0.25, 0.5)), None], ..State::default() });
    pads.poll();
    let (i, p) = pads.each().find(|(i, _)| i.kind == Kind::PlayStation).unwrap();
    assert!(i.touch && i.motion);
    assert_eq!((p.buttons, p.touch), (button::TOUCHPAD | button::A, [Some((0.25, 0.5)), None]));
    // The one used last vibrates, the other doesn't.
    assert_eq!(pads.last().unwrap().kind, Kind::PlayStation);
    pads.vibrate(0xFFFF, 0x8000);
    assert!(sony.told().contains(&"vibration 65535 32768".to_string()));
    assert!(!xbox.told().iter().any(|t| t.starts_with("vibration 6")));
    pads.vibrate(0, 0);
    assert!(sony.told().contains(&"vibration 0 0".to_string()));
    pads.motion(true);
    sony.set(&State { motion: Some(([0.0, 9.8, 0.0], [0.5, 0.0, 0.0])), ..State::default() });
    pads.poll();
    assert_eq!(pads.each().find(|(i, _)| i.motion).unwrap().1.motion, Some(([0.0, 9.8, 0.0], [0.5, 0.0, 0.0])));

    drop(sony);
    assert!(wait(&mut pads));
    assert_eq!(pads.each().count(), 1);
    drop(xbox);
    assert!(wait(&mut pads));
    assert_eq!(pads.each().count(), 0);
}
