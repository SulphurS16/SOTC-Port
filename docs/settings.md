# Settings and saves

[Back to the main page](../README.md)

All settings are in the launcher and in the game's settings on the page **PC Settings**. Each has a short line that says what it does. They take effect at once. The first start picks what suits your PC.

## Speed

- **Frame Rate Limit** matches your screen at first. Unlimited is there too, and the launcher takes any number.
- **V-Sync** is off at first. Turn it on if you see tearing.
- **Frames In Between** adds frames between the game's own. They come from the game's own movement, not from guessing. With 2x every frame of the game is followed by one, with 3x by two and with 4x by three. Automatic adds them where the graphics card has time. The game keeps at least 30 frames of its own.
- **Low Latency** shows what you do sooner. NVIDIA Reflex and AMD Anti-Lag 2 are choices on cards that have them.
- **Upscaling** offers DLSS, FSR and XeSS. **Upscaling Quality** says how many pixels are rendered. With Native AA it is all of them, and only edges get smoother.
- **Render Scale** is for playing without an upscaler. Below 100 % the game gets faster, above it sharper.
- **Quality Preset** sets textures, shadows and detail together, from Low to Max. Original (PS4) is as on the console.
- **Performance Overlay** shows the FPS with all frames in it. Detailed adds the lowest 1 %, the load and the latency.

What does nothing as things are is grey and says why.

DLSS needs a file from NVIDIA. Choose it and the port offers the download once you accept NVIDIA's license. Later versions of the port find the file again. If DLSS can't start, FSR takes its place and DLSS stays in the list. Choose it again to try it once more.

## LOD and pop-in

- **Detail Distance** is the LOD distance of objects. The higher it is, the farther away they keep their full detail, and the farther away small things such as stones and ivy appear. It goes up to 800 % of the PS4's.
- **Foliage Distance** is the LOD distance of grass and plants. It goes up to 400 %. At 230 % and higher, plants also cast shadows farther, as on a PS4 Pro.
- **Shadow Distance** says how far away shadows are drawn.

The Max preset sets Detail Distance to 200 % and Foliage Distance to 170 %. On a strong graphics card both can go higher by hand. At 800 % things appear when they are only about ten pixels tall on a 2560x1440 screen. The farthest settings cost about a fifth of the FPS on the open plain of the test PC and next to nothing in the forests.

## Beyond a PS4 Pro

There is no Pro mode, because nothing is missing without one. A PS4 Pro draws the game at 2560x1440 instead of 1920x1080, or at 60 FPS, and its plants cast shadows three times as far. The port can do all of that at once and goes further.

- **Resolution** matches the screen, 4K included, and **Render Scale** goes above it.
- **Quality Preset** on Max has sharper shadows and textures and farther detail than a PS4 Pro.
- **Foliage Distance** at 230 % and higher has its shadows of plants.

## Picture and camera

- **Field of View** is in degrees from side to side on a 16:9 screen. The game's own is 68.
- **Auto-Center Camera** turns the camera back behind Wander while he moves, as on the PS4. Off, it stays where you turned it.
- **Cutscene Bars** are the black bars of cutscenes. Automatic hides them on ultrawide screens.

## Language

**Language** on the launcher's first page is the game's language and the launcher's. Automatic is your system's. The game's own language page changes it too.

## Shaders

**Prepare Shaders** on the launcher's first page makes the game's shaders for your graphics card before you play. You can stop it and go on later. Without it the game may stutter.

## Trophies

Trophies are kept as achievements. Their names are locked in the game's files. Enter your own PS4 trophy key on the launcher's first page and the game shows them. Everything works without it.

## Saves

- Settings, saves and their backups are in `%APPDATA%\SOTC`. Prepared shaders, logs and NVIDIA's file for DLSS are in `%LOCALAPPDATA%\SOTC`.
- Saves are backed up as the game writes them. **Backups to Keep** is how many there are. The launcher's page **Saves** brings one back.
- **Import PS4 Save** takes decrypted saves from a PS4 or from another program.

NVIDIA, DLSS and Reflex are trademarks of NVIDIA Corporation. AMD, FSR and Anti-Lag are trademarks of Advanced Micro Devices, Inc. Intel and XeSS are trademarks of Intel Corporation.
