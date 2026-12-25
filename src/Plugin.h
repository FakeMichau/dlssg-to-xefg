// The dlssg-to-xefg tab of OptiScaler's menu. Its settings are kept in [Plugin.<name>] of OptiScaler.ini when this dll
// is in OptiScaler's custom\<name>\dlssg, without OptiScaler the defaults are used
#pragma once

#include "WaveMatrix.h"

#include <atomic>
#include <cstdint>

namespace Plugin
{
	// The tab's Variant: what the network port's kernels run on
	enum class WaveMatrices : int32_t
	{
		Off, // Stock: XeFG's own shaders
		Auto, // int8 dot products where the device prefers them (D3D12OnVk::IntegerDotProducts, WaveMatrix::Support::dots),
		      // else the CUDA kernels where they run, else AMD intrinsics where there, else LinAlg; on Vulkan cooperative
		      // matrices, which an NVIDIA GPU only runs when they're picked (FrameGenerator.cpp PickWaveMatrix)
		AmdIntrinsics,
		LinAlg,
		CooperativeMatrix, // Vulkan
		DotProduct,        // int8 dot products, both APIs
		Cuda,              // CUDA kernels on NVIDIA's tensor cores, both APIs
	};

	// One setting for both APIs: a pick that is the other API's counts as Auto
	constexpr WaveMatrices ForApi(WaveMatrices picked, bool vulkan)
	{
		const bool vulkanPick = picked == WaveMatrices::CooperativeMatrix;
		const bool d3d12Pick = picked == WaveMatrices::AmdIntrinsics || picked == WaveMatrices::LinAlg;
		return (vulkan ? d3d12Pick : vulkanPick) ? WaveMatrices::Auto : picked;
	}

	struct Options
	{
		// What the dll's own kernels for whole parts of the default network (NetworkPort) run on, where the GPU has it
		std::atomic<WaveMatrices> waveMatrices = WaveMatrices::Auto;
		// XeFG's number of the network (XeFGModels), 0: Auto. 17 and 15 count as Auto where they can't run, 16 as 18
		// (FrameGenerator::PickModel)
		std::atomic<int32_t> model = 0;
		// XeFG interpolates the UI with the scene. Off lets it composite the UI from the game's HUDless color, where
		// the game gives one
		std::atomic_bool uiInterpolation = true;
		// The tab's two switches for tweaks that have no setting of their own: sharpBlend and cleanUi, and halfInputs
		// (Plugin.cpp's SetQualityTweaks and SetPerformanceTweaks)
		std::atomic_bool qualityTweaks = true;
		std::atomic_bool performanceTweaks = true;
		// 3X and 4X: XeFG's flow nets run at 0.5 like they do above 4X and at chosen times, so that the generated frames of
		// a pair share them (NetworkPort::Pair). Default network. Always on, there's only a variable to compare (Plugin.cpp)
		std::atomic_bool shareFlows = true;
		// Depth and motion vectors that come at the back buffer's size, or up to 1.9 times smaller, go to XeFG at half of
		// it per axis (FrameGenerator::CaptureInputs)
		std::atomic_bool halfInputs = true;
		// The final blend is the dll's own, which samples moving textures sharper (shaders/SharpBlend.hlsl). Default network
		std::atomic_bool sharpBlend = true;
		// Shaders of the dll's that replace XeFG's or its own for the same image: Auto runs them on the GPUs where they were
		// measured to be faster (NetworkPort.cpp's OwnShaders). The motion map (shaders/XeFGMotionMap.hlsl) needs sharpBlend
		enum : int32_t { Auto = -1, Off = 0, On = 1 };
		std::atomic<int32_t> motionMap = Auto;
		std::atomic<int32_t> rdna4Shaders = Auto; // XeFGStem.hlsl and PortUNetUp's QUAD kernels
		// While the UI is interpolated and the game gives a HUDless color: no copies of the UI carried along with the scene, and
		// the UI that doesn't change stays in its place (shaders/SharpBlend.hlsl's CLEAN). Goes with the motion map
		std::atomic_bool cleanUi = true;
		// In a game that gives no HUDless color Cleaner UI finds the UI by the back buffer's alpha, where the engine leaves
		// it there (FrameGenerator::MakeBare). The tab's UI by alpha, DLSSG_TO_XEFG_UI_ALPHA
		std::atomic_bool uiByAlpha = false;
		// and UI that moves on its own there, as a compass that turns, is put where it is at a fake frame's time, not shown
		// as in the nearer real frame (shaders/XeFGUiMask.hlsl's Glides). The tab's Gliding UI, DLSSG_TO_XEFG_UI_GLIDE
		std::atomic_bool uiGlide = true;
		// Model 17: its flow nets run at 0.5 and may be shared, as model 18's (NetworkPort::BeginCm). Not in the tab, for
		// testers: CmFlows in the ini, DLSSG_TO_XEFG_CM_FLOWS=0
		std::atomic_bool cmFlows = true;
		// On vkd3d-proton, where its D3D12 has int8 wave matrices or the port's dot products and its Vulkan device the
		// network port's cooperative matrices, or where the Vulkan device runs the port's int8 dot products, or its
		// CUDA kernels and those are picked or Auto's: XeFG runs on a D3D12OnVk device over the Vulkan device (Exports.cpp). Off:
		// on vkd3d-proton's D3D12. Otherwise XeFG runs where the matrices are
		std::atomic_bool vkd3dVulkan = true;
		// Not in the tab, for testers: how the XMX networks' constants get to the GPU (XmxUploads::Mode), and another
		// interpolation time in every pair, which gives those networks new ones each time
		std::atomic<int32_t> xmxUploads = 2;
		std::atomic_bool xmxTimeTest = false;
		// Not saved
		std::atomic_bool debugLines = false;
	};

	inline Options options;

	enum class Xmx : int32_t
	{
		Unknown, // XeFG hasn't looked at a GPU yet
		Supported,
		Unsupported,
	};

	// The GPU is Intel's, known from the first real frame on like the ones below
	inline std::atomic_bool intel = false;
	// The GPU has XMX. Models 15 and 17 don't need it
	inline std::atomic_bool hasXmx = false;
	// The GPU runs models 15 and 17
	inline std::atomic_bool cmModels = false;
	// Model 16 can run: libxess_fg.dll takes it and Intel's file with its shaders is there
	inline std::atomic_bool model16 = false;
	// Models XeFG couldn't start where another one could, a bit each
	inline std::atomic<uint32_t> failedModels = 0;
	inline bool ModelFailed(int32_t model) { return failedModels >> model & 1; }
	inline void SetModelFailed(int32_t model) { failedModels |= 1u << model; }

	// The two ways to int8 wave matrices (WaveMatrix)
	inline std::atomic<Xmx> amdIntrinsics = Xmx::Unknown;
	inline std::atomic<Xmx> linAlg = Xmx::Unknown;
	// and for Vulkan's int8 cooperative matrices and either API's dot products, which the network port's kernels use
	inline std::atomic<Xmx> cooperativeMatrices = Xmx::Unknown;
	inline std::atomic<Xmx> dotProducts = Xmx::Unknown;
	// and for the CUDA kernels of NVIDIA GPUs with tensor cores (NvCuda)
	inline std::atomic<Xmx> cuda = Xmx::Unknown;
	// What Auto picks for Options::motionMap and rdna4Shaders on the GPU that XeFG ran on last
	inline std::atomic_bool motionMapAuto = false, rdna4 = false;
	// The last generated frame went by the motion map
	inline std::atomic_bool motionMapRan = false;
	// and Cleaner UI's pass
	inline std::atomic_bool cleanUiRan = false;
	// It found the game's HUDless color to be of no use, and how much of what moves differs there from the shown frame, in %. -1:
	// nothing has moved yet
	inline std::atomic_bool hudlessRejected = false;
	inline std::atomic<int32_t> hudlessShare = -1;
	// The game gave a HUDless color with its last real frame
	inline std::atomic_bool hudlessProvided = false;
	// Without one: the back buffer's alpha where there's no UI, of 255. -1: it doesn't tell the UI, or not yet
	inline std::atomic<int32_t> uiAlpha = -1;
	// The game's device is vkd3d-proton's and Options::vkd3dVulkan decides where XeFG runs
	inline std::atomic_bool vkd3dVulkanAvailable = false;
	// and its Vulkan device runs the CUDA kernels, which XeFG moves there for while they are the pick or Auto's
	inline std::atomic_bool vkd3dCuda = false;
	// The frame generator that ran last is on Vulkan: the tab offers that API's variants
	inline std::atomic_bool vulkan = false;

	// One real frame of the frame generator that ran last
	struct Status
	{
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t generatedFrames = 0; // between two real frames
		bool hudless = false;
		int32_t model = 0; // XeFG's number (XeFGModels)
		WaveMatrix::Path waveMatrix = WaveMatrix::Path::None;
		bool failed = false; // no XeFG context
		bool hdr16 = false;  // 16-bit HDR (scRGB) back buffer, XeFG gets it as HDR10
	};

	void Report(const Status& status);
} // namespace Plugin
