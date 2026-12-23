# dlssg-to-xefg

Lets games with DLSS Frame Generation use Intel's XeSS Frame Generation (XeFG) instead, so you get frame generation
on AMD, Intel and older Nvidia cards. Inspired by Nukem9's [dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

## What you get

- Up to 6x frame generation. XeFG normally stops at 4x, and at 2x on non-Intel cards.
- Works in DirectX 12 and Vulkan games.
- Optional optimizations for all GPUs, namely shared flow nets and lower res MVs/depth (read about them below).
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
- **Share flow nets between fake frames** (on): faster at 3x and 4x, but objects that left the screen between the two
  real frames may show artifacts. Always on at 5x, 6x and in constant fps mode. Models 17 and 18; on 17 off only makes it
  slower, the image stays the same.
- **Lower res MVs and depth** (off): gives XeFG motion vectors and depth at half the output resolution. Works where the game
  renders at up to 1.9x below the output resolution, so native, native AA and upscaler presets like Quality and Balanced.
  From Performance (2x) on they're already that small. Around 10% faster at native and 3% at Quality, but edges of moving
  things are a little less accurate.
- **Sharper motion** (off): keeps the detail of moving textures that XeFG blurs, most visible on roads in racing games.
- **UI interpolation** (on): turn it off if UI glitching is distracting to you. Only available in games that give a
  HUD-less image.
- **Run on vkd3d-proton's Vulkan device** (on): Linux only, shows up where XeFG can run there. Leave it on.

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
