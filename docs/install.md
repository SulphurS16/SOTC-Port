# Install, update and uninstall

[Back to the main page](../README.md)

## What you need

- Windows 10 or 11, 64-bit.
- A graphics card with Vulkan 1.3 and at least 4 GB, and a current driver. See [System requirements](requirements.md).
- Your own copy of Shadow of the Colossus for PS4 with update 1.01, with its files decrypted. It takes about 14.5 GB.
- About 3.5 GB of free disk space for prepared shaders, saves and backups.

Every release of the game should work in the same way. The European one was tested.

| Release | Number |
| --- | --- |
| Europe | CUSA08809 |
| America | CUSA08034 |
| Japan | CUSA06648 |
| Asia | CUSA08804 |
| China | CUSA08805 |

The update can be merged into the game's folder or lie beside it in a folder of its own, such as `CUSA08809-patch`. DLC you own is found in the same place, as a folder or as a package.

## Install

The easiest way is the [Reshelve Launcher](https://github.com/SulphurS16/Reshelve-Launcher), one launcher for all my ports. It installs this one and keeps it up to date. By hand it goes like this.

1. Download `SOTC-Port-<version>.zip` from the [latest release](https://github.com/SulphurS16/SOTC-Port/releases/latest).
2. Unzip it into a folder of its own, for example `C:\Games\Shadow of the Colossus`.
3. Start `sotc-launcher.exe`. If Windows says "Windows protected your PC", click **More info**, then **Run anyway**. The programs are not signed.
4. Choose your game folder. The launcher checks it and says what is missing.
5. Click **Prepare Shaders** and wait until it says **Ready**. This takes a few minutes. You can play without it, but the game may stutter then.
6. Click **Play**.

If the launcher says that `sotc.exe` is missing, an antivirus program such as Windows Defender probably took it away by mistake. Get it back there or unzip the download again.

DLSS needs a file from NVIDIA. Choose **NVIDIA DLSS** under **Upscaling** and the port offers the download.

## Update

The launcher offers a new version when there is one. You can also unzip the new version over the old one. Settings and saves stay.

## Uninstall

Click **Uninstall** in the launcher. It asks about your saves. Your game is never touched.

## Where things are

Settings, saves and their backups are in `%APPDATA%\SOTC`. Prepared shaders, logs and NVIDIA's file for DLSS are in `%LOCALAPPDATA%\SOTC`.

To keep everything in one place, put an empty file named `portable.txt` beside `sotc.exe`. All of it then goes into the folder `user` there.
