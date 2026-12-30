//! Steps into other makers' parts that may end the game: the graphics device made with what NVIDIA's driver wants for DLSS. A note lies with the prepared shaders while such a step runs, so the next
//! start knows what the last one ended in and goes around it. The game writes them (the runtime's `upscale`); the launcher, which sees how the game ended, takes back those that aren't the driver's
//! fault, says that DLSS didn't start and lets the player try it again. (After another port, 0.3.1, `crates/dsconfig/src/trials.rs`, where two starts in a row have to end in it: here
//! one is enough, for the launcher's own look at the graphics card comes before any the player sees.)

use std::path::PathBuf;
use std::time::Duration;

/// A step that takes longer hangs: whoever ends the program then has a reason to.
const HANGS: Duration = Duration::from_secs(20);
/// So does a shader (the largest take a driver a minute, and a slow processor a few).
const SHADER_HANGS: Duration = Duration::from_secs(600);
/// What the driver compiles just now, beside the prepared shaders (`gpu`'s `guard`): what a program that crashed left there is suspected, and left out after a second time.
const COMPILED_NOW: &str = "native-binaries.now";
/// What the notes' names begin with (`Paths::made` knows them by the first word).
const NOTE: &str = "native-upscaler-";

pub struct Trials(PathBuf);

impl Trials {
    pub fn at(folder: PathBuf) -> Trials {
        Trials(folder)
    }
    fn note(&self, what: &str, who: &str) -> PathBuf {
        self.0.join(format!("{NOTE}{what}-{who}.txt"))
    }

    /// `step` of `who` begins.
    pub fn begin(&self, who: &str, step: &str) {
        let _ = std::fs::write(self.note("trial", who), format!("{} {step}\n", std::process::id()));
    }
    /// It is over, one way or the other.
    pub fn over(&self, who: &str) {
        let _ = std::fs::remove_file(self.note("trial", who));
    }

    /// The step of `who` a start ended in, as long as it is `now` as it was then (its files, the driver, the port). `runs`: whether a program with that number does: one that is at it at this moment, as the
    /// launcher's look at the card, hasn't ended in it, unless it hangs.
    pub fn ended(&self, who: &str, now: &str, runs: impl Fn(u32) -> bool) -> Option<String> {
        let (mark, end) = (self.note("trial", who), self.note("ended", who));
        if let Ok(t) = std::fs::read_to_string(&mark) {
            let (pid, step) = t.trim().split_once(' ').unwrap_or(("", ""));
            if hangs(&mark, HANGS) || !pid.parse().is_ok_and(runs) {
                let _ = std::fs::write(&end, format!("{now}\n{step}\n"));
                let _ = std::fs::remove_file(&mark);
            }
        }
        let t = std::fs::read_to_string(end).unwrap_or_default();
        let mut l = t.lines();
        (l.next() == Some(now)).then(|| l.next().unwrap_or_default().to_string())
    }

    /// Why it can't be had since the last start (None: nothing speaks against it), for whoever asks later.
    pub fn lacks(&self, who: &str, why: Option<&str>) {
        let p = self.note("lacks", who);
        let _ = match why {
            Some(w) => std::fs::write(p, format!("{w}\n")),
            None => std::fs::remove_file(p),
        };
    }
    /// Whether it couldn't be had at the last start.
    pub fn lacked(&self, who: &str) -> bool {
        self.note("lacks", who).is_file()
    }

    /// The player chose it again: the next start tries it as if nothing had been.
    pub fn again(&self, who: &str) {
        for what in ["trial", "ended", "lacks"] {
            let _ = std::fs::remove_file(self.note(what, who));
        }
    }

    /// The program was ended from outside, by the player, the launcher or the system's end: a step under way wasn't what ended it, unless it hung, and neither was a shader.
    pub fn stopped(&self) {
        for e in std::fs::read_dir(&self.0).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let shader = name == COMPILED_NOW;
            if (shader || name.starts_with(&format!("{NOTE}trial-"))) && !hangs(&e.path(), if shader { SHADER_HANGS } else { HANGS }) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
}

/// Whether a note was written so long ago.
fn hangs(note: &std::path::Path, most: Duration) -> bool {
    std::fs::metadata(note).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|t| t > most)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str) -> Trials {
        let d = std::env::temp_dir().join(format!("sotc-trials-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Trials::at(d)
    }
    fn old(t: &Trials, note: PathBuf, by: Duration) {
        let _ = t;
        std::fs::File::options().write(true).open(note).unwrap().set_modified(std::time::SystemTime::now() - by).unwrap();
    }

    #[test]
    fn a_start_that_ended_in_it_is_known_until_it_is_chosen_again() {
        let t = at("known");
        assert_eq!(t.ended("dlss", "a", |_| false), None);
        t.begin("dlss", "the device");
        // (Another program is at it just now.)
        assert_eq!(t.ended("dlss", "a", |p| p == std::process::id()), None);
        assert_eq!(t.ended("dlss", "a", |_| false).as_deref(), Some("the device"));
        // (Known at every start after that, but with another driver or port it is tried anew.)
        assert_eq!((t.ended("dlss", "a", |_| false).as_deref(), t.ended("dlss", "b", |_| false), t.ended("xess", "a", |_| false)), (Some("the device"), None, None));
        t.lacks("dlss", Some("the last start ended in it"));
        assert!(t.lacked("dlss") && !t.lacked("xess"));
        t.again("dlss");
        assert!(t.ended("dlss", "a", |_| false).is_none() && !t.lacked("dlss"));
        // (Over is over.)
        t.begin("dlss", "the device");
        t.over("dlss");
        assert_eq!(t.ended("dlss", "a", |_| false), None);
        std::fs::remove_dir_all(&t.0).unwrap();
    }

    #[test]
    fn a_program_ended_from_outside_is_no_crash_unless_it_hung() {
        let t = at("stopped");
        t.begin("dlss", "the device");
        std::fs::write(t.0.join(COMPILED_NOW), [1; 8]).unwrap();
        std::fs::write(t.0.join("native-binaries.bin"), "x").unwrap();
        t.stopped();
        assert_eq!(t.ended("dlss", "a", |_| false), None);
        assert!(!t.0.join(COMPILED_NOW).exists() && t.0.join("native-binaries.bin").exists());
        t.begin("dlss", "the device");
        old(&t, t.note("trial", "dlss"), 2 * HANGS);
        t.stopped();
        // (Nor does one that still runs help it then.)
        assert!(t.ended("dlss", "a", |_| true).is_some());
        std::fs::remove_dir_all(&t.0).unwrap();
    }
}
