#pragma once

#include <d3d12.h>

#include <cstdint>

// Runs the two hottest layers of XeFG's default network on int8 wave matrices on native D3D12: XeFG's shaders for
// them are replaced by the dll's own when libxess_fg creates them, same output bits. Two ways to reach the matrix units:
// - AMD's driver extension (shader intrinsics), where it reports int8 16x16x16 wave matrices (RDNA4)
// - Shader Model 6.10 LinAlg, where the D3D12 runtime (Agility SDK 1.621+) and driver have int8 16x16x16 wave
//   matrices, any vendor
// DLSSG_TO_XEFG_WMMA=0 turns both off for good
namespace WaveMatrix
{
	enum class Path : int32_t
	{
		None, // XeFG's own shaders
		AmdIntrinsics,
		LinAlg,
	};

	struct Support
	{
		bool amdIntrinsics = false;
		bool linAlg = false;
	};

	// What device can, checked once per process. The first time it can do either, enables AMD's shader intrinsics on
	// it where those work and hooks its root signature and compute pipeline creation
	Support Prepare(ID3D12Device* device);

	// Whether AMD's driver extension answers for device, which spoofing the DXGI adapter doesn't change
	bool HasAmdExtension(ID3D12Device* device);

	// Which shaders the pipelines XeFG creates from now on get, for frames of width x height: some LinAlg layers are
	// only faster than XeFG's up to a size
	void Use(Path path, uint32_t width, uint32_t height);
} // namespace WaveMatrix
