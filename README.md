# dlssg-to-xefg

Lets games with DLSS Frame Generation use Intel's XeSS Frame Generation (XeFG) instead, so you get frame generation
on AMD, Intel and older Nvidia cards. Inspired by Nukem9's [dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

## What you get

- Up to 6x frame generation. XeFG normally stops at 4x, and at 2x on non-Intel cards.
- Works in DirectX 12 and Vulkan games.
- Quality and performance tweaks for all GPUs, always on. Quality and performance don't represent original XeFG.
- RDNA3 and RDNA4 get the biggest boost thanks to reimplementing some shaders on INT8 matrices (WMMA on DX12, cooperative
  matrices on Vulkan) and optimizing the kernels to take advantage of that.
- RDNA2 runs those kernels on INT8 dot products instead, on DX12 and Vulkan. With RADV seven of
  the U-Net's twelve layers take kernels with fewer products, which are Valarck's, from a
  [fork](https://github.com/Valarck82/xefg-FakeMichau-tuned-by-Valarck) of this mod: about 6% less GPU time on an RX 6700M.
- Nvidia RTX cards run them as CUDA kernels on their tensor cores, on DX12 and Vulkan with any driver, vkd3d-proton
  included.
- vkd3d-proton doesn't expose INT8 WMMA, so on RADV XeFG runs on vkd3d-proton's Vulkan device through its
  interop instead. On RDNA3 and RDNA4 that needs ``VK_EXT_cooperative_matrix_maintenance1``, RDNA2 runs the dot
  products there too, or on vkd3d-proton's D3D12 with the switch below off. Where RDNA3 and RDNA4 end up on that D3D12
  they run the dot products as well.
- Its own tab in the OptiScaler menu with a few settings.

## Installing

You need OptiScaler v10, for now only out as a [nightly build](https://github.com/optiscaler/OptiScaler-nightly/releases).
The 0.9 releases don't support this mod.

1. Download the zip from the [latest release](https://github.com/FakeMichau/dlssg-to-xefg/releases/latest).
2. Go to where `OptiScaler.ini` is, open the `OptiScaler` **subfolder** there and extract the zip inside it. It has to look
   like this:

   ```
   OptiScaler.ini
   OptiScaler\
     libxess_fg.dll
     custom\
       dlssg-to-xefg\
         dlssg\
           dlssg_to_xefg_intel_is_better.dll
   ```

3. Leave OptiScaler's `libxess_fg.dll` where it is, this mod uses it. If it's missing, put one from XeFG 1.3.1 or 1.3.4 there.
4. Start the game, open the OptiScaler menu (Insert) and set up frame generation in one of these two ways:

   **The game has DLSS Frame Generation**

   - **FG Input**: `DLSSG via Nvngx`
   - **FG Nvngx**: `dlssg-to-xefg`

   **The game doesn't have it, or you want another input**

   - **FG Input**: any other one, for example `OptiFG (Upscaler)` or `FSR 3.1 FG`
   - **FG Output**: `DLSSG`
   - **FG Nvngx Replacement**: `dlssg-to-xefg`
   - This way also needs the Streamline dlls in `OptiScaler\streamline`. `Streamlined_fetcher_windows.bat` in the
     `OptiScaler` folder downloads them there.

5. Click **Save Settings** and restart the game.
6. Turn frame generation on: DLSS Frame Generation in the game's settings for the first way, which many games only offer after
   that restart. For the second way set **Frame Gen** to `2X` or more in the OptiScaler menu, and with an input like
   `FSR 3.1 FG` turn on that frame generation in the game too.

After that you'll find a **dlssg-to-xefg** tab in the OptiScaler menu, after its own tabs.

## Settings

The tab shows whether XeFG is running and how much GPU time it takes. When fake frames can't be generated and the real ones are
repeated, it says so in yellow, with the reason.

A change in the tab works at once, but it's gone when you close the game unless you press **Save Settings** (**Save INI**) in
OptiScaler's menu, which writes it to `OptiScaler.ini`.

- **Model** (Auto): which of XeFG's networks runs. Only there on Intel GPUs. It replaces the XMX network checkbox. Changing
  it recreates XeFG.
  - `18`: the default network, for every GPU and with all of this mod's speedups.
  - `17`: the same network on XMX, or on Intel's own kernels on Intel GPUs without it. Intel and DX12 only. A third faster
    than `18` on an Arc B580.
  - Auto takes `17` on Intel GPUs that can run it and `18` on all others.
- **Variant**: which kernels run model `18`, the image is the same with all of them. Leave it on Auto.
  - `Stock`: XeFG's own shaders.
  - `DP4a (AMD)`: INT8 dot products, Auto's pick on RDNA2, and on RDNA3 and RDNA4 where the matrices can't run, but not
    in DX12 games on Windows.
  - `WMMA (AMD)`, or `Coop matrix` on Vulkan: INT8 matrices, Auto's pick on RDNA3 and RDNA4.
  - `Cuda (Nvidia)`: the tensor cores of RTX cards, Auto's pick there.
- **Cleaner UI strength** (100%), only for model `18`: UI that stands still over a moving scene no longer fades or flickers in
  fake frames. 0% turns it off. Higher finds more UI, but may take parts of the scene for UI. **Show**, next to it, colors what
  it finds in the fake frames: green is held, purple is a see-through panel, yellow is marked but left to XeFG, blue is scene
  that a copy of the UI is kept out of.
- **Sharper edge** (on), only for model `18`: less blur near the edges of the screen in fake frames. Clearer in motion, but the
  line where the detail ends can be easier to see.
- **UI interpolation** (on): turn it off if UI glitching is distracting to you. Only available in games that give a
  HUD-less image.
- **Run on vkd3d-proton's Vulkan device** (on): Linux only, shows up where XeFG can run there. Leave it on.

The fake frames between two real ones also share XeFG's flow nets, which makes 3x and up faster and has no setting. On `18`
objects that left the screen between the two real frames may show artifacts.

## Please test

Nearly all of this was only measured on an RX 9070 XT. **Run test** at the end of the tab measures it on your GPU: press it,
close the menu and play on, in a scene that stays about the same. The tab says how long it still takes, usually a bit over a
minute. The test switches parts of the mod off and on every few frames, so the image may change a little, times the GPU, and
gives you two lines to copy. Your settings stay as they are.

Please post both lines with the game's name in an [issue](https://github.com/FakeMichau/dlssg-to-xefg/issues) or on Discord.
The numbers decide what gets turned on for GPUs like yours.

- The first line compares. `XeFG alone` is Intel's XeFG without anything of this mod, and a plus means that much slower than your
  settings. `new passes` (Nvidia before RTX 50, Intel and AMD before RDNA2) is a newer way to do the same work that is off until
  someone measured it on such a GPU. Where the newer way is on already the row is what it replaced: `old passes` (RTX 50, RDNA2,
  RDNA3 and RDNA4), `no early loads` (RX 9000 on Windows), `old kernels` and the step between, `RDNA2 kernels` (RDNA2 on
  Linux). Rows that wouldn't change anything on your GPU or in your game are left out, and `not created` names what your driver didn't take.
- The second line says where the time of a fake frame goes with your settings. It's measured at the end with a time stamp around
  every pass, which costs a little itself, so its sum is above the first line's time. On model `17` there is none.

If a setting changes or the game stops generating frames, the test stops too. Run it again then.

To play a whole session on plain XeFG as a baseline, set the environment variable `DLSSG_TO_XEFG_STOCK=1`, on Linux in Steam's
launch options as `DLSSG_TO_XEFG_STOCK=1 %command%`. It turns everything of this mod's own off, whatever is saved, and the tab
says so. Settings that such a variable holds are gray in the tab.

On Intel GPUs run it once with **Model** on `17` and once on `18`, and post both lines. If the game crashes during the test,
start it again: the tab then has a line about that to copy, which helps the most.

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
