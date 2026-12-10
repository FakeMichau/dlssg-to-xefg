# dlssg-to-xefg

Lets games with DLSS Frame Generation use Intel's XeSS Frame Generation (XeFG) instead, so you get frame generation
on AMD, Intel and older Nvidia cards. Inspired by Nukem9's [dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

## What you get

- Up to 6x frame generation. XeFG normally stops at 4x, and at 2x on non-Intel cards.
- Works in DirectX 12 and Vulkan games.
- Optional optimizations for all GPUs, namely shared flow nets (XMX network already does that) and half-res MVs/depth
  (read about them below).
- RDNA3 and RDNA4 get the biggest boost thanks to reimplementing some shaders on INT8 matrices (WMMA or LinAlg on DX12,
  cooperative matrices on Vulkan) and optimizing the kernels to take advantage of that. LinAlg can be considered WIP.
- vkd3d-proton doesn't expose INT8 WMMA, so on RADV XeFG runs on vkd3d-proton's Vulkan device through its
  interop instead. That needs ``VK_EXT_cooperative_matrix_maintenance1``.
- Its own tab in the OptiScaler menu with a few settings.

## Installing

You need [OptiScaler](https://github.com/optiscaler/OptiScaler).

1. Download the zip from the latest release.
2. Extract it into your OptiScaler folder (the one with `OptiScaler.ini`). It adds a `custom` folder.
3. The OptiScaler folder also needs `libxess_fg.dll` from XeFG 1.3.1 or 1.3.4, unless the game already comes with
   one.
4. Start the game and turn on DLSS Frame Generation.

Open the OptiScaler menu and you'll find a **dlssg-to-xefg** tab under Plugins.

## Settings

The tab shows whether XeFG is running and how much GPU time it takes. Settings are saved in `OptiScaler.ini`.

- **Wave matrices**: the INT8 matrix speedup, WMMA or LinAlg on DX12 and cooperative matrices on Vulkan. Leave it on
  Auto.
- **Share flow nets between fake frames** (on): faster at 3x and 4x, but objects that left the screen between the two
  real frames may show artifacts. Always on at 5x, 6x and in constant fps mode.
- **Half-res MVs and depth** (off): for games running without an upscaler, or for native AA. Around 10% faster, but edges of moving
  things are a little less accurate.
- **UI interpolation** (on): turn it off if UI glitching is distracting to you. Only available in games that give a
  HUD-less image.
- **Run on vkd3d-proton's Vulkan device** (on): Linux only, and only shows up when there's a choice to make. Leave it
  on.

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
