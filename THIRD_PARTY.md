# Third-party components

The port's own code is under the GNU General Public License, version 3 or later ([LICENSE](LICENSE)), with an [added permission](docs/license.md) for DLSS and XeSS. What it is built with keeps its own licenses. All of them go together with the GPL version 3, except Intel's for XeSS and NVIDIA's for DLSS. The added permission is there for those two.

## Rust crates

Cargo fetches them. `Cargo.lock` holds their versions.

| Crate | Use | License |
| --- | --- | --- |
| windows-sys, windows | Windows' own functions | MIT OR Apache-2.0 |
| iced-x86 | reading and writing processor code while the game loads | MIT |
| parking_lot, smallvec | locks, short lists | MIT OR Apache-2.0 |
| ash | Vulkan | MIT OR Apache-2.0 |
| rspirv, spirv | shaders for the graphics card | Apache-2.0 |
| miniz_oxide, adler2 | packing and unpacking | MIT OR Zlib OR Apache-2.0, 0BSD OR MIT OR Apache-2.0 |
| sha2 | the check of your game files | MIT OR Apache-2.0 |
| aes | trophy names opened with your own key | MIT OR Apache-2.0 |
| ed25519-compact | the check of an update's signature | MIT |
| serde_json | the answer about the newest release | MIT OR Apache-2.0 |
| libm | maths of the C library | MIT |
| fontdue, ttf-parser | the launcher's letters | MIT OR Apache-2.0 OR Zlib, MIT OR Apache-2.0 |
| cc | compiles the C code below | MIT OR Apache-2.0 |

What these need in turn is MIT, Apache-2.0 or ISC. One crate that is only used while building, unicode-ident, is under Unicode-3.0 too.

## In this repository

| Component | Where | Use | License |
| --- | --- | --- | --- |
| LibAtrac9 by Alex Barney | `third_party/libatrac9` | sound in ATRAC9 | MIT, in its folder |
| ruzstd by Moritz Borcherding | `third_party/ruzstd` | programs the graphics driver hands out packed | MIT, in its folder |
| A table of vgmstream's | `crates/runtime/src/hle/libs/hevag.rs` | sound in HE-VAG | its notice, in the file |
| Inter 4.1 by The Inter Project Authors | `assets/fonts` | the launcher's font | SIL Open Font License 1.1, beside it |
| Licenses of crates that carry none | `third_party/licenses` | the notices in the download | iced-x86 is MIT, rspirv and spirv are Apache-2.0 |

## Beside the programs in the download

These files come unchanged from their makers and stay under their licenses, which lie beside them.

| Component | Files | License |
| --- | --- | --- |
| SDL 3.4.22 by Sam Lantinga | SDL3.dll | zlib, its part hidapi under its BSD license |
| AMD FSR SDK 2.4.0 | amd_fidelityfx_loader_vk.dll, amd_fidelityfx_upscaler_vk.dll | MIT, by AMD's list in LICENSE-FidelityFX.md |
| Intel XeSS SDK 3.0.2 | libxess.dll | Intel Simplified Software License, LICENSE-XeSS.txt. What is in it is named in LICENSE-XeSS-third-party.txt |

NVIDIA's DLSS file isn't included. The launcher fetches it from NVIDIA once you accept NVIDIA's license, or you add your own.

NVIDIA, DLSS and Reflex are trademarks of NVIDIA Corporation. AMD, FSR and Anti-Lag are trademarks of Advanced Micro Devices, Inc. Intel and XeSS are trademarks of Intel Corporation.
