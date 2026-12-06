// The dlssg-to-xefg tab of OptiScaler's menu. Its settings are kept in [Plugin.<name>] of OptiScaler.ini when this dll
// is in OptiScaler's custom\<name>\dlssg, without OptiScaler the defaults are used
#pragma once

#include "WaveMatrix.h"

#include <atomic>
#include <cstdint>

namespace Plugin
{
	enum class WaveMatrices : int32_t
	{
		Off,
		Auto, // AMD intrinsics where there, else LinAlg; on Vulkan cooperative matrices
		AmdIntrinsics,
		LinAlg,
		CooperativeMatrix, // Vulkan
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
		// Only matters where XeFG would pick the XMX network itself
		std::atomic_bool xmxNetwork = true;
		// Which int8 wave matrices run the default network's heaviest layers, where the GPU has them
		std::atomic<WaveMatrices> waveMatrices = WaveMatrices::Auto;
		// The dll's own kernels for whole parts of the default network (NetworkPort), on those wave matrices
		std::atomic_bool networkPort = true;
		// XeFG interpolates the UI with the scene. Off lets it composite the UI from the game's HUDless color, where
		// the game gives one
		std::atomic_bool uiInterpolation = true;
		// 3X and 4X: XeFG's flow nets run at 0.5 like they do above 4X and at chosen times, so that the generated
		// frames of a pair share them (NetworkPort::Pair). Default network on native D3D12
		std::atomic_bool shareFlows = true;
		// Depth and motion vectors that come at the back buffer's size go to XeFG at half of it per axis
		// (FrameGenerator::CaptureHalf). Native D3D12
		std::atomic_bool halfInputs = false;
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

	inline std::atomic<Xmx> xmx = Xmx::Unknown;

	// The same for the two ways to int8 wave matrices (WaveMatrix)
	inline std::atomic<Xmx> amdIntrinsics = Xmx::Unknown;
	inline std::atomic<Xmx> linAlg = Xmx::Unknown;
	// and for Vulkan's int8 cooperative matrices, which the network port's kernels use there
	inline std::atomic<Xmx> cooperativeMatrices = Xmx::Unknown;
	// Depth and motion vectors of the last real frame are ones Options::halfInputs applies to
	inline std::atomic_bool halfInputsUsable = false;
	// The game gave a HUDless color with its last real frame
	inline std::atomic_bool hudlessProvided = false;
	// The frame generator that ran last is on Vulkan: the tab offers that API's wave matrices
	inline std::atomic_bool vulkan = false;

	// One real frame of the frame generator that ran last
	struct Status
	{
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t generatedFrames = 0; // between two real frames
		bool hudless = false;
		bool xmxNetwork = false;
		WaveMatrix::Path waveMatrix = WaveMatrix::Path::None;
		bool failed = false; // no XeFG context
		bool fp16 = false;   // 16-bit float (scRGB) back buffer, XeFG only takes 8-bit and HDR10
	};

	void Report(const Status& status);
} // namespace Plugin
