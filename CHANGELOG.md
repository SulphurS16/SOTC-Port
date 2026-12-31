# Changelog

Newest first.

## 0.1.3

- Sounds, voices and music no longer come out muffled, very quiet or not at all (issues #8 and #10). Many sounds were played with the tone settings of an earlier one, and it got worse the longer the game ran. Dormin's voice, the falling colossus and the menus had this too.
- Echo and reverb can be heard. Until now the port left them out everywhere.
- Sounds fade in and out as on the PS4. Before, they kept one volume and were cut off when the game ended them.
- The deep bass in fights is as strong as on the PS4. Before, it was much too strong.
- For all this the sound was compared with recordings of the game on a PS4, from Dormin's words, the falling first colossus, a fight, steps in the Shrine and the menus. How loud they are and which side they come from now agrees. No player has confirmed it yet.
- Open Logs opens the folder with the file sotc.log selected, the one a report needs. The folder game-logs, which many sent instead, is gone (issues #6 and #10).
- Shaders prepared for 0.1.1 and 0.1.2 stay good.

## 0.1.2

- Detail Distance goes up to 800 % and Foliage Distance up to 400 %, against the pop-in that is left on the Max preset (issue #1). The presets stay as they are.
- The farthest settings are for strong graphics cards. On the test PC they cost about a fifth of the FPS on the open plain and next to nothing in the forests.
- Both settings now say that they are for LOD and pop-in.
- With Foliage Distance at 230 % and higher, plants cast shadows three times as far, as on a PS4 Pro (issues #2 and #4). That was the only part of a PS4 Pro's picture the port didn't have.
- Auto-Center Camera on the Controls page can be turned off. The camera then stays where it was turned while Wander walks and rides (issue #2).
- Music and other long sounds go on after the PC was too slow to read them for a moment (issue #8). Before, a gap of about three seconds ended the music for the rest of a fight. It is not confirmed yet that this is what the players had.
- The launcher says when the game's program is missing, for example because Windows Defender took it away. Before, Play only stayed grey.
- Shaders prepared for 0.1.1 stay good.

## 0.1.1

- The crash at every start on RX 9070 and RX 9070 XT cards should be gone, and so should the one while the shaders are prepared (issues #5 and #6). Some shaders read memory in a wrong place. Not yet tested on such a card.
- The screen should no longer stay black on Intel Arc graphics, and closing the game should no longer crash there (issue #3). Not yet tested on such a card either.
- The game goes on when a sound device drops out for a moment, and the sound comes back by itself. Before, the game froze.
- The bow's reticle is where the arrow goes on ultrawide screens (issue #7).
- The sun's shadows blend softly from one distance to the next as on the PS4, and reflections are right, on every graphics card.
- Preparing the shaders leaves a third of the processor free and gives way to other programs (issue #5).
- Speaker Setup on Automatic only uses speakers that are there. Before, some sounds could be lost.
- Music that is missing at times (issue #8) isn't explained yet. The log now says which piece plays when.
- The launcher has a button to the Reshelve Launcher, one launcher for all my ports.
- The launcher asks you to prepare the shaders once more after this update. Nearly all of them stay good, so it only takes a moment.

## 0.1.0

- The first release. The whole game runs natively on Windows, with a renderer of its own, every setting in the game's own menus, keyboard, mouse and controllers, any frame rate and DLSS, FSR and XeSS.
