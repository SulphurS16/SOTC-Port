# System requirements

[Back to the main page](../README.md)

| | At least | Better |
| --- | --- | --- |
| System | Windows 10, 64-bit | Windows 11 |
| Processor | Four cores with AVX, Intel Core from 2013 on or AMD Ryzen | Six cores or more |
| Memory | 16 GB | 16 GB |
| Graphics card | Vulkan 1.3 and 4 GB | 8 GB or more |
| Disk | 14.5 GB for the game, 3.5 GB for the port | An SSD |

## Tested

One PC with a Ryzen 9 5900X, 32 GB of memory, an NVIDIA RTX 4090 and Windows 11. Smaller cards were simulated on it. That shows how much memory the game needs, not how fast a smaller card is.

- The game takes about 6 GB of memory. At 2560x1440 on the Max preset with ray tracing it takes about 10 GB of graphics memory, and less where the card has less or other programs need some.
- With 4 GB of graphics memory the game fits at 1920x1080, with a few softer textures.
- Detail Distance and Foliage Distance above the Max preset are for strong graphics cards.
- Preparing the game's shaders took under 6 minutes on this PC.
- AMD and Intel graphics cards have not been tested with this version. The port uses only what the drivers of AMD's cards and Intel's Arc cards offer too, and AMD's own driver takes all of the game's shaders.
- Intel's built-in graphics from before Arc, such as Iris Xe and UHD 770, can't run the port yet. A newer driver doesn't help there.
- Cards before the GeForce GTX 16 and the Radeon RX 6000, and Intel's Arc A cards, get their picture in a slightly different way. That way was tried here, its speed on such a card was not.
- Intel processors have not been tested. The game ran here with all that they lack switched off.
- Ray tracing needs a card with ray queries. DLSS needs an NVIDIA RTX card. FSR and XeSS need Microsoft's Visual C++ Runtime, which most PCs have.
