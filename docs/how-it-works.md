# How it works

[Back to the main page](../README.md)

The port isn't built from the game's source code. It runs the game's own program from your copy.

The PS4 has a processor of the same kind as a PC, so the game's code runs directly. What the game expects from the console around it is written anew for PCs. That covers memory, threads, files, sound, saves, controllers and the C library.

The renderer takes over where the game's engine calls the console's graphics library. The engine says what to draw, and the port draws it with Vulkan. The game's shaders are translated on your PC from your files. What your graphics card needs of them is compiled by **Prepare Shaders** in the launcher and kept.

Changes to the game's code are made in memory as it starts. They keep the game's speed right at every frame rate, add the settings pages, the mouse and the free camera, and mend a few crashes of the game's own. A program they don't fit is refused.

Nothing from the game is in this repository.
