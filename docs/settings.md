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
- **Quality Preset** sets textures, shadows and detail together, from Low to Max. Original (PS4) and Original (PS4 Pro) are as on those consoles.
- **Texture Quality** on Automatic uses what your graphics card has free. Original (PS4) uses as much as the console, as far as the card has room for it.
- **Performance Overlay** shows the FPS with all frames in it. Detailed adds the lowest 1 %, the load and the latency.

What does nothing as things are is grey and says why.

DLSS needs a file from NVIDIA. Choose it and the port offers the download once you accept NVIDIA's license. Later versions of the port find the file again. If DLSS can't start, FSR takes its place and DLSS stays in the list. Choose it again to try it once more.

## LOD and pop-in

- **Detail Distance** is the LOD distance of objects. The higher it is, the farther away they keep their full detail, and the farther away small things such as stones and ivy appear. It goes up to 800 % of the PS4's.
- **Foliage Distance** is the LOD distance of grass and plants. It goes up to 400 %.
- **Shadow Distance** says how far away shadows are drawn.
- **Foliage Shadows** says how far away plants cast shadows. On a PS4 Pro it is three times as far as on a PS4. High and Max have that too.

The Max preset sets Detail Distance to 200 % and Foliage Distance to 170 %. On a strong graphics card both can go higher by hand. At 800 % things appear when they are only about ten pixels tall on a 2560x1440 screen. The farthest settings cost about a fifth of the FPS on the open plain of the test PC and next to nothing in the forests.

## PS4 Pro

On a PS4 Pro the game has a Graphics Mode. Cinematic Mode renders 2560x1440 instead of 1920x1080, and plants cast shadows three times as far. Performance Mode runs at 60 FPS and has one finer texture filter. That is all the game itself does differently there. The game was run here as on a PS4 Pro and its pictures were compared. Wander's cloak, the fur, the textures and the far terrain look the same on both consoles, apart from the resolution.

- **Quality Preset** on Original (PS4 Pro) has the longer shadows of plants and the finer filter.
- **Resolution** matches your screen and **Frame Rate Limit** goes as high as you like, so both modes are possible at once.
- High and Max go further than a PS4 Pro, with sharper shadows and textures and farther detail.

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
