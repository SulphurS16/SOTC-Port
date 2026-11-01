//! The title's data formats the port rewrites on the player's machine (the PC
//! settings menu, docs/PC-SETTINGS.md): archive tables, resource footers, string
//! tables and UI scenes. Pure data: no game files here, the runtime feeds them.

pub mod ctxt;
pub mod md5;
pub mod psarc;
pub mod resource;
pub mod scene;
