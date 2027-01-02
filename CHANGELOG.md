# Changelog

Newest first.

## 0.1.5

- Buildings are no longer black or missing on GTX 10 cards, and the sword's beam of light shows again (issue #15). Not yet tested on such a card.
- On Linux through Proton buildings, terrain and decals should be drawn (issue #17). Not yet tested there, and the port is still only made for Windows.
- Quality Preset has a new step, Original (PS4 Pro) (issue #4). The game was run as on a PS4 Pro and compared. Plants cast shadows three times as far there, and one texture filter is finer. Apart from the resolution, the cloak, the fur, the textures and the far terrain look the same on both consoles.
- Foliage Shadows is a new setting. High and Max have the longer shadows of plants now, which costs next to no FPS.
- The game leaves other programs the graphics memory they hold, as long as its own textures stay sharp (issue #16). With 6 GB held by others it takes about 9 GB instead of 10.5 at 1440p on Max with ray tracing.
- With Texture Quality on Original (PS4) the FPS no longer drop bit by bit on cards with 6 to 8 GB (issue #22). The textures filled the card, and everything else had to be read from the PC's memory. Now they take as much as the card has room for. Not yet confirmed by the player.
- Ray tracing can no longer crash the game or drop it to a few FPS on cards with 8 GB or less. It happened when models moved in graphics memory at the wrong moment. It was found in a test, no player has reported it.
- The first start picks settings that suit slow graphics cards and graphics inside a processor (issue #12). If the game is slow on such a PC, choose Reset Settings in the launcher once.
- On graphics inside a processor the game takes less of the PC's memory (issue #12). That may also end the standstills there, which isn't confirmed. The log now says what a standstill waits for.
- With Auto-Center Camera off the camera turns with the raised sword again (issue #13).
- The game starts without XeSS if Intel's library never answers.
- Shaders prepared for 0.1.1 and later stay good.

## 0.1.4

- Outside no longer sounds like the Shrine or a cave (issues #10 and #13). Every place has its own reverb, and the port played all of them 7 to 12 dB too loud, the faintest ones outside the most.
- Under water everything is muffled at once, as on the PS4 (issue #13). The same reverb had covered it.
- Introductions, music and Dormin's hints play to their end at every frame rate (issue #13). Above 60 FPS the game took them for over too early. That cut off the last stomps of some colossi and the hint at the fourth one.
- The sound was compared with a PS4 in more places. They are a ride on the plain, the way to the sixth colossus, the cave and the lake of the fifth, a dive there, and the introductions of the first and the sixth. No player has confirmed it yet.
- The black tendrils disappear after a colossus dies (issue #13). Above 75 FPS some of them stayed on Wander.
- Agro's tail is one tail at a gallop. Its strands swung slightly out of step, so it looked like two.
- With Auto-Center Camera off the camera also stays up or down where you left it (issue #11).
- Plants no longer flash onto the water at the twelfth colossus for single frames (issue #14).
- The time played that is kept in a save counts right above 60 FPS. What was counted too fast before stays in it.
- Shaders prepared for 0.1.1 and later stay good.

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
