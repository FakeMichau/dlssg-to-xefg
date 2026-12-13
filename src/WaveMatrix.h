#pragma once

#include "D3D12OnVk.h"

#include <d3d12.h>

#include <cstdint>

// Runs the two hottest layers of XeFG's default network on int8 wave matrices on native D3D12: XeFG's shaders for
// them are replaced by the dll's own when libxess_fg creates them, same output bits. Two ways to reach the matrix units:
// - AMD's driver extension (shader intrinsics), where it reports int8 16x16x16 wave matrices and a one-time
//   multiply-accumulate on the game's device gives the register layout the kernels assume (RDNA4). DLSSG_TO_XEFG_WMMA_SELFTEST=0
//   skips that test and trusts the reported properties
// - Shader Model 6.10 LinAlg, where the D3D12 runtime (Agility SDK 1.621+) and driver have int8 16x16x16 wave
//   matrices, any vendor
// DLSSG_TO_XEFG_WMMA=0 turns both off for good. Without wave matrices the network port can run on int8 dot products
// (Shader Model 6.6), see Support::dots
namespace WaveMatrix
{
	enum class Path : int32_t
	{
		None, // XeFG's own shaders
		AmdIntrinsics,
		LinAlg,
		CooperativeMatrix, // VK_KHR_cooperative_matrix, D3D12OnVk devices: the network port's kernels only
		DotProduct,        // int8 dot products: the network port's kernels only, SPIR-V on D3D12OnVk devices, DXIL on others
	};

	// How AMD's int8 16x16x16 wave32 matrices (the driver extension's intrinsics) fill the lanes' registers:
	// - Rdna4: lane l holds row / column l % 16 of A / B with K bytes (l / 16) * 8 .. + 7, and accumulator rows
	//   (l / 16) * 8 + r in dword r
	// - Rdna3: lane l holds row / column l % 16 with all 16 K bytes (the other half of the wave repeats it), and
	//   accumulator rows 2 * r + l / 16 in dword r
	// - Rdna3Emulated: the Rdna3 kernels with the multiply computed by wave reads, on any GPU (dev builds)
	enum class AmdLayout : int32_t
	{
		None,
		Rdna4,
		Rdna3,
		Rdna3Emulated,
	};

	struct Support
	{
		bool amdIntrinsics = false;
		bool linAlg = false;
		// The network port's DXIL dot product kernels (dot4add_i8packed, [WaveSize]): Shader Model 6.6 and waves of
		// their size. D3D12 doesn't say whether the GPU accelerates the dot products, so they're Preferred (what Auto
		// runs) only on RDNA2, where they were made for: on vkd3d-proton found as on Vulkan from the Vulkan device
		// behind it (D3D12OnVk::GpuDotProducts, RADV only), else by the PCI device id the kernel-mode driver reports,
		// which adapter spoofers don't change. Waves of 32 there (64 on GFX11 on vkd3d-proton). DLSSG_TO_XEFG_DOT and
		// DLSSG_TO_XEFG_DOT_WAVE as on Vulkan (D3D12OnVk::DotSettings)
		D3D12OnVk::DotSupport dots;
	};

	// What device can, checked once per process. The first time it can do either, enables AMD's shader intrinsics on
	// it where those work and hooks its root signature and compute pipeline creation
	Support Prepare(ID3D12Device* device);

	// The register layout the AMD intrinsics were found to have (None: not usable), after Prepare
	AmdLayout Layout();

	// The wave size of the DXIL dot product kernels, after Prepare
	uint32_t DotWaveSize();

	// Whether AMD's driver extension answers for device, which spoofing the DXGI adapter doesn't change
	bool HasAmdExtension(ID3D12Device* device);

	// Which shaders the pipelines XeFG creates from now on get, for frames of width x height: some LinAlg layers are
	// only faster than XeFG's up to a size
	void Use(Path path, uint32_t width, uint32_t height);
} // namespace WaveMatrix
