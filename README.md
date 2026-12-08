# dlssg-to-xefg

Replaces DLSS Frame Generation with Intel XeSS Frame Generation (XeFG), up to 6x. Inspired by Nukem9's
[dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

`libxess_fg.dll` only exports XeFG's proxy swap chain. Internally that swap chain drives an unexported
`xefgD3D12CreateContext / Init / Execute` API, which this dll locates and calls directly with the DLSSG inputs. That's
what makes it work as an `nvngx_dlssg` replacement, and it lifts XeFG's 4x cap and its non-Intel 2x clamp without
patching any code.

Intel GPUs with XMX get XeFG's XMX network, decided by XeFG's own check. Every other GPU gets the default one.

On D3D12 with int8 wave matrices, the default network's two heaviest convolutions run on the dll's own shaders instead
of XeFG's, with the same output bits. They replace XeFG's shaders when libxess_fg creates them, nothing of XeFG's is
shipped. There are two ways to the matrix units:

- AMD's driver extension, where it has int8 16x16x16 wave matrices (RDNA4). The faster one on AMD.
- Shader Model 6.10 LinAlg, any GPU whose driver has int8 16x16x16 wave32 matrices. It needs the 1.621 Agility SDK
  or newer in the game: the game's own, or OptiScaler's `FsrAgilitySDKUpgrade=true` with its `D3D12_OptiScaler`
  folder. Its 64-channel layer only replaces XeFG's up to 1920x1200, above that XeFG's is faster.

The OptiScaler tab's **Wave matrices** dropdown picks Off, Auto (AMD's extension where it's there, else LinAlg) or
either one (XeFG's context is recreated), `DLSSG_TO_XEFG_WMMA=0` turns both off for good.

XeFG has no Vulkan API out of the box. On Vulkan XeFG runs on a small D3D12 layer on top of the game's Vulkan device, 
which translates XeFG's compute shaders from DXIL to SPIR-V with
[dxil-spirv](https://github.com/HansKristian-Work/dxil-spirv) when they're created. Nothing modified is shipped.
The XMX network isn't available there.

On Vulkan with int8 cooperative matrices (`VK_KHR_cooperative_matrix` with the element coordinates of
`VK_EXT_cooperative_matrix_maintenance1`; RDNA4 and RDNA3, each with its own register layout), the default network's
flow nets and fusion U-Net run on the dll's own
SPIR-V kernels instead of XeFG's translated shaders, with the same output bits. The game's device must have cooperative
matrices enabled, which OptiScaler does, and a self-test on the GPU must find the matrix layout the kernels are written
for. **Wave matrices** on Auto turns it on, `DLSSG_TO_XEFG_COOPERATIVE_MATRIX=0` off for good.

On Linux a D3D12 game runs on vkd3d-proton, whose D3D12 has no int8 wave matrices. Where its Vulkan device can run
those cooperative matrix kernels (RADV on RDNA4 or RDNA3), XeFG runs on the same D3D12 layer over that device instead
of on vkd3d-proton's D3D12, through vkd3d-proton's own interop interface: the command buffer behind the game's command list
and the images behind its resources. Nothing of vkd3d-proton is modified and OptiScaler calls the D3D12 exports as
ever. Same output bits as on vkd3d-proton's D3D12, and on an RX 9070 XT with 3 generated frames 31% less GPU time at
720p, about 25% at 1440p and 28% at 4K. vkd3d-proton enables the element coordinates on its device from 3.2 on; RADV
compiles the kernels without that too. Should vkd3d-proton's D3D12 have int8 wave matrices of its own as well, the
tab's **Run on vkd3d-proton's Vulkan device** picks between the two; with matrices on neither side XeFG stays on
vkd3d-proton's D3D12. `DLSSG_TO_XEFG_VKD3D_INTEROP=0` keeps it there for good.

## Usage

`dlssg_to_xefg_intel_is_better.dll` exports the same `NVSDK_NGX_D3D12_*` and `NVSDK_NGX_VULKAN_*` functions as
`nvngx_dlssg.dll`, for a loader that calls those directly. Put `libxess_fg.dll` (XeFG 1.3.1 or 1.3.4) next to it, unless
the game loads a compatible one itself.

`FrameInterpolation.SupportsInterpolationTime` = 1 from `PopulateParameters` means
`FrameInterpolation.InterpolationTime` (0 to 1) places a generated frame anywhere between the two real frames, instead
of `MultiFrameIndex / (MultiFrameCount + 1)`, the same as DLSS Enabler. Index 1 still starts the pair and index
`MultiFrameCount` ends it. It patches the 22 bytes where XeFG computes the time, on first use.

XeFG's flow networks take the time as an input, but only place fast, detailed content well at the times its own 2X to
4X use. With the default network they run at 0.5 for any other time, a chosen one or those of 5X and 6X, and the
flows they give are scaled to the frame's time, which assumes motion that is linear between the two real frames. With
the XMX network they get the time as it is.

## Which libxess_fg.dll is used

1. Every `libxess_fg.dll` already loaded in the process, the first compatible one wins
2. The `libxess_fg.dll` next to this dll
3. When this dll is in `<folder with dlls>\custom\<any name>\dlssg`, the `libxess_fg.dll` in `<folder with dlls>`

Compatible means a build with known function addresses (XeFG 1.3.1 from XeSS SDK 3.0.2, XeFG 1.3.4), or any XeFG
1.3.x where the functions can be found by scanning and the settings match one of the known layouts. The struct layouts
were only verified for 1.3.1 and 1.3.4.

`dlssg_to_xefg_intel_is_better.log` next to the dll says which one was picked.

## OptiScaler menu

Loaded by OptiScaler from `custom\<name>\dlssg`, the dll adds a **dlssg-to-xefg** tab under PLUGINS with XeFG's status
and its settings, kept in `[Plugin.<name>]` of `OptiScaler.ini`.

While the menu is open, the status shows the GPU time frame generation takes, per fake frame and per real frame.

**Run on vkd3d-proton's Vulkan device** (on by default): only shown on vkd3d-proton where both its D3D12 has int8
wave matrices (AMD's intrinsics or LinAlg) and its Vulkan device int8 cooperative matrices. XeFG then runs on the
picked one, and **Wave matrices** offers that one's. Where only one of the two has matrices XeFG runs there, with
neither on vkd3d-proton's D3D12. XeFG's context is recreated.

**Share flow nets between fake frames** (on by default, default network): XeFG's flow networks run once per
pair of real frames, at 0.5, and every generated frame scales their flows to its own time, instead of once per
generated frame. Faster at 3X and 4X, whose image then differs a little from XeFG's own, which runs the networks at
each frame's time. 5X, 6X and chosen times always work this way.

**Half-res MVs and depth** (off by default): where the game gives motion vectors and depth at the
output's size (no upscaler, or one at native resolution), XeFG gets them at half the size per axis, one pixel of
each 2x2 block. That is what it gets from any game with an upscaler, and its motion vector pass then covers a quarter
of the pixels: about 9% less GPU time at 1440p and 14% at 4K on an RX 9070 XT (7% at 1440p on Vulkan), for edges of
moving objects that are a little less exact.

**UI interpolation** (on by default): the UI is interpolated together with the scene. Off takes it from the game's
HUDless image where the game gives one.

With motion vectors smaller than the output, an upscaler's or the halved ones, XeFG loses up to two pixels along
every edge that uncovers background. With the default network the dll runs its own motion vector pass there, which
pads those edges (`DLSSG_TO_XEFG_PADDED_SPLAT=0` keeps XeFG's).

## Build

Visual Studio 2026 (v145 toolset) and CMake on PATH. Clone with `--recursive` (or run
`git submodule update --init --recursive`), open `dlssg-to-xefg.sln` and build Release x64. The output lands in
`bin\Release`.

## License

GPLv3, see [LICENSE](LICENSE).
