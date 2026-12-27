#pragma once

#include "D3D12OnVk.h"

#include <d3d12.h>

#include <cstdint>

// Finds the int8 matrix units and dot products the network port's kernels (NetworkPort) can run on, and hooks the
// creation of XeFG's pipelines for it. On native D3D12 AMD's matrix units are reached through its driver extension (shader
// intrinsics), where that reports int8 16x16x16 wave matrices and a one-time multiply-accumulate on the game's device gives
// a register layout there are kernels for (AmdLayout). DLSSG_TO_XEFG_WMMA_SELFTEST=0 skips that test and trusts the
// reported properties, DLSSG_TO_XEFG_WMMA=0 turns AMD's off for good. Without wave matrices the network port can run on int8
// dot products (Shader Model 6.6), see Support::dots
namespace WaveMatrix
{
	// AMD's RDNA2 GPUs by PCI device id
	bool IsRdna2(uint32_t device);

	enum class Path : int32_t
	{
		None, // XeFG's own shaders
		AmdIntrinsics,
		CooperativeMatrix, // VK_KHR_cooperative_matrix, D3D12OnVk devices
		DotProduct,        // int8 dot products, SPIR-V on D3D12OnVk devices, DXIL on others
		Cuda,              // NVIDIA's tensor cores through CUDA kernels in the command list (NvCuda.h), native D3D12 and
		                   // D3D12OnVk devices: the network port's convolutions, the rest of it as DotProduct's DXIL kernels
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
		// The network port's DXIL dot product kernels (dot4add_i8packed, [WaveSize]): Shader Model 6.6 and waves of
		// their size. D3D12 doesn't say whether the GPU accelerates the dot products, so they're Preferred (what Auto
		// runs) only on RDNA2, where they were made for: on vkd3d-proton found as on Vulkan from the Vulkan device
		// behind it (D3D12OnVk::GpuDotProducts, RADV only, which also has them as RDNA3's and RDNA4's Fallback), else by the PCI device id the kernel-mode driver reports,
		// which adapter spoofers don't change. Waves of 32 there (64 on GFX11 on vkd3d-proton). DLSSG_TO_XEFG_DOT and
		// DLSSG_TO_XEFG_DOT_WAVE as on Vulkan (D3D12OnVk::DotSettings)
		D3D12OnVk::DotSupport dots;
		// The network port's CUDA kernels: an NVIDIA GPU with tensor cores and a driver with NVAPI's cubin calls
		// (NvCuda::Supported). What Auto runs where they are there
		bool cuda = false;
	};

	// Hooks device's compute pipeline creation, once per process: for Scope
	bool HookPipelines(ID3D12Device* device);

	// What device can, checked once per device. The first time enables AMD's shader intrinsics on it where those work.
	// HookPipelines too
	Support Prepare(ID3D12Device* device);

	// The register layout the AMD intrinsics were found to have (None: not usable), after Prepare
	AmdLayout Layout();

	// The wave size of the DXIL dot product kernels, after Prepare
	uint32_t DotWaveSize();

	// Whether AMD's driver extension answers for device, which spoofing the DXGI adapter doesn't change
	bool HasAmdExtension(ID3D12Device* device);

	// Around XeFG's init, which creates its pipelines on threads of its own and waits for them: the network port learns
	// them. The hook leaves the pipelines of every other XeFG context alone: another copy of the dll can share
	// libxess_fg and the device with this one, and has to see XeFG's own shaders to know them
	class Scope
	{
	public:
		Scope();
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;
	};

	// A Scope is alive on any thread
	bool InScope();

	// Descriptor index of the ones that XeFG's heaps have for the dll, in the heap that table, one of XeFG's, is in: a list only
	// reads from one heap. False: not a heap of XeFG's that was made larger
	constexpr uint32_t RoomSize = 128;
	bool Room(D3D12_GPU_DESCRIPTOR_HANDLE table, uint32_t index, D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu);
	// Lets go of the heaps XeFG released
	void DropReleased();
	// Where the CPU writes the descriptor that table, one of XeFG's, points to. False as above
	bool Cpu(D3D12_GPU_DESCRIPTOR_HANDLE table, D3D12_CPU_DESCRIPTOR_HANDLE& cpu);
} // namespace WaveMatrix
