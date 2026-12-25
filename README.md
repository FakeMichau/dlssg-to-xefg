# dlssg-to-xefg

Lets games with DLSS Frame Generation use Intel's XeSS Frame Generation (XeFG) instead, so you get frame generation
on AMD, Intel and older Nvidia cards. Inspired by Nukem9's [dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

## What you get

- Up to 6x frame generation. XeFG normally stops at 4x, and at 2x on non-Intel cards.
- Works in DirectX 12 and Vulkan games.
- Optional tweaks for all GPUs: sharper motion, a cleaner UI and lower res MVs/depth (read about them below).
- RDNA3 and RDNA4 get the biggest boost thanks to reimplementing some shaders on INT8 matrices (WMMA or LinAlg on DX12,
  cooperative matrices on Vulkan) and optimizing the kernels to take advantage of that. LinAlg can be considered WIP.
- RDNA2 runs those kernels on INT8 dot products instead, on DX12 and on Vulkan with RADV.
- Nvidia RTX cards run them as CUDA kernels on their tensor cores, on DX12 and Vulkan with any driver, vkd3d-proton
  included. LinAlg takes over on DX12 where the CUDA kernels can't run.
- vkd3d-proton doesn't expose INT8 WMMA, so on RADV XeFG runs on vkd3d-proton's Vulkan device through its
  interop instead. On RDNA3 and RDNA4 that needs ``VK_EXT_cooperative_matrix_maintenance1``, RDNA2 runs the dot
  products there too, or on vkd3d-proton's D3D12 with the switch below off.
- Its own tab in the OptiScaler menu with a few settings.

## Installing

You need [OptiScaler](https://github.com/optiscaler/OptiScaler).

1. Download the zip from the latest release.
2. Extract it into your OptiScaler folder (the one with `OptiScaler.ini`). It adds a `custom` folder.
3. The OptiScaler folder also needs `libxess_fg.dll` from XeFG 1.3.1 or 1.3.4, unless the game already comes with
   one.
4. Start the game, open the OptiScaler menu and set up frame generation in one of these two ways:

   **The game has DLSS Frame Generation**

   - **FG Input**: `DLSSG via Nvngx`
   - **FG Nvngx**: `dlssg-to-xefg`
   - Turn on DLSS Frame Generation in the game's settings.

   **The game doesn't have it, or you want another input**

   - **FG Input**: any other one, for example `OptiFG (Upscaler)` or `FSR 3.1 FG`
   - **FG Output**: `DLSSG`
   - **FG Nvngx Replacement**: `dlssg-to-xefg`
   - This way also needs the Streamline dlls in OptiScaler's `streamline` folder.

5. Click **Save Settings** and restart the game.

After that you'll find a **dlssg-to-xefg** tab under Plugins in the OptiScaler menu.

## Settings

The tab shows whether XeFG is running and how much GPU time it takes. Settings are saved in `OptiScaler.ini`.

- **Model** (Auto): which of XeFG's networks runs. It's there on Intel GPUs, and on any other GPU with the file for `16`. It
  replaces the XMX network checkbox. Changing it recreates XeFG.
  - `18`: the default network, for every GPU and with all the speedups below.
  - `17`: the same network on XMX, or on Intel's own kernels on Intel GPUs without it. Intel and DX12 only.
  - `15`: made for several fake frames per real one. Intel and DX12 only.
  - `16`: the same as `15` for any GPU, on DX12 and Vulkan. It has none of the speedups below, so expect it to be slower. You have
    to provide `igxess_fg.dll` from Intel's driver 101.8531 or 101.8626 yourself, no other version has it: take it from the
    `Graphics` folder of the extracted driver installer and put it next to this dll. Without it `18` runs.
  - Auto takes `17` on Intel GPUs that can run it and `18` on all others. Only Intel GPUs without XMX that can't run `17` take
    `16` at 3x and up, if the file is there.
- **Variant**: which kernels run model `18`, the image is the same with all of them. Leave it on Auto.
  - `Stock`: XeFG's own shaders.
  - `DP4a (AMD)`: INT8 dot products, Auto's pick on RDNA2.
  - `WMMA (AMD)`, or `Coop matrix` on Vulkan: INT8 matrices, Auto's pick on RDNA3 and RDNA4.
  - `Cuda (Nvidia)`: the tensor cores of RTX cards, Auto's pick there.
  - `LinAlg (SM 6.10)`: INT8 matrices on DX12 with the 1.621 Agility SDK, Auto's pick where none of the above run.
- **Quality tweaks** (on): only for model `18`.
  - Sharper motion: keeps the detail of moving textures that XeFG blurs, most visible on roads in racing games. Slightly
    slower on its own, but the motion map below needs it, and with that it's 1-11% faster on an RX 9070 XT.
  - Cleaner UI: removes the faint copies of the UI that move along with the scene in fake frames, while the UI stays
    interpolated, and numbers that change are never a mix of two. Only in games that give a HUD-less image, and only with
    motion vectors smaller than the output, which in many games takes **Performance tweaks**. 10-18% more GPU time where it
    runs. It turns itself off while that image is wrong or a menu covers the screen, the tooltip and the log say so.
- **Performance tweaks** (on): lower res MVs and depth, for models `15`, `17` and `18`. Half the output resolution, where the
  game upscales by less than 2x (up to 1.9x). 6-24% faster on an RX 9070 XT, most where the game gives them at the output's
  size, but edges of moving things are a little less accurate.
- **UI interpolation** (on): turn it off if UI glitching is distracting to you. Only available in games that give a
  HUD-less image.
- **Run on vkd3d-proton's Vulkan device** (on): Linux only, shows up where XeFG can run there. Leave it on.

The fake frames between two real ones also share XeFG's flow nets on models `17` and `18`, which makes 3x and up faster and has
no setting. On `18` objects that left the screen between the two real frames may show artifacts.

Under **Please test**, only for model `18`. Compare the image and the GPU time at the top of the tab with each of them on and
off, and tell me the numbers with your GPU:

- **Motion map** (Auto): the image stays the same but for rounding. 10-16% faster on RDNA4 and RDNA3 cards, where Auto turns
  it on. Not measured on other GPUs yet. Needs **Quality tweaks**.
- **RDNA4 shaders** (Auto): two more shaders tuned on RDNA4, the image stays the same. Slower on RDNA2 and RDNA3, not measured
  on the others.
- **UI by alpha** (off): Cleaner UI in games that give no HUD-less image. The UI is found by the back buffer's alpha, where
  the engine leaves it there: Unreal Engine games and Crimson Desert do. The tab says when the alpha doesn't tell. About 20%
  more GPU time at 4X. Look at the UI while the camera moves, and at anything in the scene that stops moving smoothly.
- **Gliding UI** (on, with UI by alpha): UI that moves on its own, like a compass or a marker, is put where it is at each fake
  frame's time. Off, it is as in the nearer real frame, or as XeFG made it. It can leave specks where it passes other UI.

## Something's wrong?

Check `dlssg_to_xefg_intel_is_better.log` next to the dll, and include it if you open an issue.

## Without OptiScaler

The dll works as a drop-in for `nvngx_dlssg.dll` with any loader that calls it directly. Put `libxess_fg.dll` next to
it.

## Building

Visual Studio 2026 (v145 toolset) and CMake on PATH. Clone with `--recursive` (or run
`git submodule update --init --recursive`), open `dlssg-to-xefg.sln` and build Release x64. The output lands in
`bin\Release`.

## License

GPLv3, see [LICENSE](LICENSE).
