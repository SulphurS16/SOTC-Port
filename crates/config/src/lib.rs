//! Settings shared by the sotc runtime and its launcher: where a build keeps
//! its files (`paths`), display, frame-rate and game-file settings
//! (`settings`, settings.txt) and keyboard/mouse bindings (`bindings`,
//! input.txt). Both files are `name = value` lines with `#` comments (`kv`);
//! rewriting a value keeps the other lines as they are.

pub mod auto;
pub mod bindings;
pub mod carry;
pub mod exit;
pub mod files;
pub mod game;
pub mod kv;
pub mod languages;
pub mod paths;
pub mod places;
pub mod presets;
pub mod saves;
pub mod settings;
pub mod sfo;
pub mod table;
pub mod trials;
pub mod words;

/// The release version (workspace version).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// The version since which preparing the shaders makes the same. A version that changes something of what is made ahead for the graphics card, or how, names itself here, and players prepare once more; one that doesn't
/// leaves it, and what they have stays good. (`tools/build/package.py` holds it against the sources.)
pub const PREPARES: &str = "0.1.0";
