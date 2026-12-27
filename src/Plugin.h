// The dlssg-to-xefg tab of OptiScaler's menu. Its settings are kept in [Plugin.<name>] of OptiScaler.ini when this dll
// is in OptiScaler's custom\<name>\dlssg, without OptiScaler the defaults are used
#pragma once

#include "WaveMatrix.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace Plugin
{
	// The tab's Variant: what the network port's kernels run on
	enum class WaveMatrices : int32_t
	{
		Off, // Stock: XeFG's own shaders
		Auto, // int8 dot products where the device prefers them (D3D12OnVk::IntegerDotProducts, WaveMatrix::Support::dots),
		      // else the CUDA kernels where they run, else AMD intrinsics where there; on Vulkan cooperative
		      // matrices, which an NVIDIA GPU only runs when they're picked. Last the dot products where they're
		      // known to beat XeFG's shaders (FrameGenerator.cpp PickWaveMatrix)
		AmdIntrinsics,
		CooperativeMatrix = 4, // Vulkan. 3 was LinAlg's, a saved one counts as Auto
		DotProduct,        // int8 dot products, both APIs
		Cuda,              // CUDA kernels on NVIDIA's tensor cores, both APIs
	};

	// One setting for both APIs: a pick that is the other API's counts as Auto
	constexpr WaveMatrices ForApi(WaveMatrices picked, bool vulkan)
	{
		const bool vulkanPick = picked == WaveMatrices::CooperativeMatrix;
		const bool d3d12Pick = picked == WaveMatrices::AmdIntrinsics;
		return (vulkan ? d3d12Pick : vulkanPick) ? WaveMatrices::Auto : picked;
	}

	// Each starts with its environment variable, else OptiScaler.ini's key, else the default here (Settings.h, Plugin.cpp's Load)
	struct Options
	{
		// What the dll's own kernels for whole parts of the default network (NetworkPort) run on, where the GPU has it
		std::atomic<WaveMatrices> waveMatrices = WaveMatrices::Auto;
		// XeFG's number of the network (XeFGModels), 0: Auto. 17 counts as Auto where it can't run (FrameGenerator::PickModel)
		std::atomic<int32_t> model = 0;
		// XeFG interpolates the UI with the scene. Off lets it composite the UI from the game's HUDless color, where
		// the game gives one
		std::atomic_bool uiInterpolation = true;
		// The tab's two switches for tweaks that have no setting of their own: sharpBlend and cleanUi, and halfInputs
		// and motionMap (Plugin.cpp's SetQualityTweaks and SetPerformanceTweaks)
		std::atomic_bool qualityTweaks = true;
		std::atomic_bool performanceTweaks = true;
		// 3X and 4X: XeFG's flow nets run at 0.5 like they do above 4X and at chosen times, so that the generated frames of
		// a pair share them (NetworkPort::Pair). Default network. Always on, there's only a variable to compare (Settings.h)
		std::atomic_bool shareFlows = true;
		// Depth and motion vectors that come at the back buffer's size, or up to 1.9 times smaller, go to XeFG at half of
		// it per axis (FrameGenerator::CaptureInputs). Ones of its size keep their edges by quarters of a cell, where the
		// motion map runs (shaders/HalfInputs.hlsl)
		std::atomic_bool halfInputs = true;
		// The final blend is the dll's own, which samples moving textures sharper (shaders/SharpBlend.hlsl). Default network
		std::atomic_bool sharpBlend = true;
		// Motion is looked up once per motion vector, for the same image but for rounding (shaders/XeFGMotionMap.hlsl). Needs
		// sharpBlend, and motion vectors smaller than the output. 10 to 16% faster on RDNA4, 15% on RDNA3 (RX 7900 XTX), 26%
		// on Pascal (GTX 1080, XeFG's own shaders), not measured on other GPUs
		std::atomic_bool motionMap = true;
		// While the UI is interpolated and the game gives a HUDless color: no copies of the UI carried along with the scene, and
		// the UI that doesn't change stays in its place (shaders/SharpBlend.hlsl's CLEAN). Goes with the motion map
		std::atomic_bool cleanUi = true;
		// Model 17: its flow nets run at 0.5 and may be shared, as model 18's (NetworkPort::BeginCm). Not in the tab, for
		// testers: CmFlows in the ini
		std::atomic_bool cmFlows = true;
		// and its stem and blend may be the dll's, as model 18's: sharpBlend and motionMap apply (NetworkPort::CmBlend). The same
		// way: CmSharpBlend, DLSSG_TO_XEFG_CM_SHARP=0
		std::atomic_bool cmSharpBlend = true;		// On vkd3d-proton, where its D3D12 has int8 wave matrices or the port's dot products and its Vulkan device the
		// network port's cooperative matrices, or where the Vulkan device runs the port's int8 dot products, or its
		// CUDA kernels and those are picked or Auto's: XeFG runs on a D3D12OnVk device over the Vulkan device (Exports.cpp). Off:
		// on vkd3d-proton's D3D12. Otherwise XeFG runs where the matrices are
		std::atomic_bool vkd3dVulkan = true;
		// Not in the tab, for testers: how the XMX network's constants get to the GPU (XmxUploads::Mode), and another
		// interpolation time in every pair, which gives that network new ones each time
		std::atomic<int32_t> xmxUploads = 2;
		std::atomic_bool xmxTimeTest = false;
		// DLSSG_TO_XEFG_STOCK=1: plain XeFG, the tweaks above are off and with them what has no setting (SpeedTest::XeFGAlone)
		std::atomic_bool stock = false;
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
	// The GPU has XMX. Model 17 doesn't need it
	inline std::atomic_bool hasXmx = false;
	// The GPU runs model 17
	inline std::atomic_bool cmModel = false;
	// XeFG couldn't start it where 18 could
	inline std::atomic_bool cmFailed = false;

	// The same for AMD's int8 wave matrices (WaveMatrix)
	inline std::atomic<Xmx> amdIntrinsics = Xmx::Unknown;
	// and for Vulkan's int8 cooperative matrices and either API's dot products, which the network port's kernels use
	inline std::atomic<Xmx> cooperativeMatrices = Xmx::Unknown;
	inline std::atomic<Xmx> dotProducts = Xmx::Unknown;
	// and for the CUDA kernels of NVIDIA GPUs with tensor cores (NvCuda)
	inline std::atomic<Xmx> cuda = Xmx::Unknown;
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
		// Why the last real frame's generated ones aren't all there, the real frame is shown in their place. Empty: they are
		std::string problem;
	};

	void Report(const Status& status);
} // namespace Plugin
