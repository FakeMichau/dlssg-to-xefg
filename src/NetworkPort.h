#pragma once

#include "WaveMatrix.h"

#include <d3d12.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// Runs whole parts of XeFG's default network with the dll's own kernels on int8 wave matrices (native D3D12, and
// Vulkan's cooperative matrices through D3D12OnVk, once a self-test on the GPU found the layout the kernels need), or on
// int8 dot products (DXIL kernels on D3D12, SPIR-V ones through D3D12OnVk), or with its convolutions on NVIDIA's tensor
// cores through CUDA kernels in the command list (NvCuda.h, after a self-test too; the rest as on dot products): while
// XeFG records a frame into the game's command list, the dispatches of a ported part are captured instead of recorded
// (their bindings and root constants), and at the part's last one the port records its own chain, which reads XeFG's
// inputs and writes XeFG's output of that part through XeFG's own descriptors, same bits. XeFG's weights are repacked
// into the port's layouts on the GPU the first time. Ported: the coarse flow net (6468, 11764, 12068 x6, 6972) and
// the refinement flow net (16432, 20336, 20832 x6, 5860) and the fusion U-Net (47728 .. 35852, 12 dispatches).
// The kernels are created on a worker thread, a part runs XeFG's own shaders until all of its kernels are there.
// DLSSG_TO_XEFG_PORT=0 turns the port off for good
namespace NetworkPort
{
	// libxess_fg created pipeline state pso from shader blob (its own bytecode, before any replacement) and rootSignature,
	// the one it sets for it. replaced: it was created from Replacement's instead
	void OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const void* blob, size_t size, bool replaced);

	// The dll's shader for one of XeFG's (blob) that is replaced whatever the path, empty for every other: the flow
	// upsample, which then scales its flows (XeFGFlowUp.hlsl)
	std::span<const uint8_t> Replacement(ID3D12Device* device, const void* blob, size_t size);

	// The pipeline of the shader Replacement gave couldn't be created on device, where XeFG's own runs from now on and
	// flows aren't scaled. why: for the log
	void ReplacementFailed(ID3D12Device* device, const char* why);

	// XeFG records into list between Begin and End on this thread; path: the wave matrices or dot products the port's
	// kernels use, None records XeFG's own dispatches. time: the generated frame's interpolation time when it isn't one of those
	// XeFG's 2X to 4X use, 0 when it is. XeFG's flow nets are only accurate at those, so for any other time they run
	// at 0.5 and the flow upsample scales their flows to it. DLSSG_TO_XEFG_FLOW_TIME=0 gives them the frame's time
	// instead
	//
	// pair: with a key, the generated frames of a pair share the flow nets when those run at 0.5 (time above 0): the
	// evaluation with first set runs them, the ones after it with the same key leave their dispatches out and scale the
	// flows XeFG's buffers still hold. They must be evaluations of the same two real frames on the same XeFG context
	struct Pair
	{
		const void* key = nullptr; // null: every evaluation runs the flow nets
		bool first = true;
	};

	//
	// paddedSplat: XeFG's motion vector splat is recorded as the dll's own (shaders/XeFGSplatPadded.hlsl), for depth
	// and motion vectors smaller than the output. DLSSG_TO_XEFG_PADDED_SPLAT=0 keeps XeFG's
	//
	// sharp: the generated frame's final blend is the dll's (shaders/SharpBlend.hlsl), which keeps the detail of moving
	// textures
	//
	// motionMap: with sharp, motion is looked up in a map where that can run. Cleaner UI needs it, with bare it does whatever
	// this says
	//
	// quarters: the depth says which quarters of a cell its pixels cover (shaders/HalfInputs.hlsl), for the padded splat and the
	// motion map. Only where QuartersUsable says so
	//
	// xefgUpsample: XeFG's flow upsample is its own shader, not the dll's (Replacement). For flows that aren't scaled
	//
	// bare: the two real frames without interface, for Cleaner UI
	struct Bare
	{
		ID3D12Resource* older = nullptr;
		ID3D12Resource* newer = nullptr;
		bool first = true; // of the pair's evaluations
	};
	void Begin(ID3D12GraphicsCommandList* list, WaveMatrix::Path path, float time, Pair pair = {}, bool paddedSplat = false,
		bool sharp = false, bool motionMap = true, bool quarters = false, bool xefgUpsample = false, Bare bare = {});
	// Begin for XeFG's model 17, whose flow nets are Intel's CM kernels. flows: they run at 0.5 for every frame, the flows are
	// scaled to time (the generated frame's, always given) and with a key shared like above. Returns the time XeFG has to
	// be given for it, 0 where it has to run as it is. DLSSG_TO_XEFG_FLOW_TIME=0 turns this off too
	//
	// blend: the stem and the blend are the dll's as with Begin's sharp and motionMap. What the blend's constants would tell comes
	// from the caller. Not for UI modes but 0. The same for all evaluations of a pair
	struct BufferView
	{
		SIZE_T descriptor; // where XeFG wrote it
		D3D12_GPU_VIRTUAL_ADDRESS address;
		uint64_t size;
	};
	struct CmBlend
	{
		ID3D12Device* device = nullptr; // the one XeFG's context was created with, null: XeFG's own passes
		std::vector<BufferView>* views = nullptr; // the context's, kept from a pair's first evaluation to its last
		uint32_t width = 0;  // the output's, which the context was created for
		uint32_t height = 0;
		struct { uint32_t x = 0, y = 0; } base; // of the picture in it
		bool motionMap = true;
	};
	float BeginCm(ID3D12GraphicsCommandList* list, float time, Pair pair, bool paddedSplat, bool flows, const CmBlend& blend);

	// The last generated frame of the sharp blend had the padded splat and the motion map, which can both take quarters
	bool QuartersUsable();

	// What of the dll's ran between Begin and End, which says it
	enum Ran : uint32_t
	{
		RanPart = 1u << 0, // the port's kernels for the network's first part, the next bits for the others
		RanSharp = 1u << 3,
		RanMap = 1u << 4,
		RanClean = 1u << 5, // Cleaner UI's passes, whether or not they found the game's image of use
		RanSplat = 1u << 6, // the padded one
		RanScaled = 1u << 7, // flows of nets that ran at 0.5
		RanShared = 1u << 8, // those of the pair's first evaluation, the nets were left out
		RanQuarters = 1u << 9, // the splat and the map by quarters of a cell
	};
	uint32_t End();

	// BarrierHook got a call. True: it's recorded later
	bool TakeBarriers(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers);

	// DLSSG_TO_XEFG_CM_FLOWS=18, for development: model 18's evaluations go through BeginCm too, which has to give the
	// images its own scaling gives
	bool CmFlowsOnHlsl();

	// Why model 17's flows aren't scaled or shared any more on device, empty while nothing went wrong
	std::string CmFailure(ID3D12Device* device);
	// and why its stem and blend are XeFG's own again
	std::string CmSharpFailure(ID3D12Device* device);

	// The caller is done with the dll for now: what the port has on its device goes to DeferredDestroy. DropReleased, once
	// that is through and XeFG's contexts are gone with it, lets go of XeFG's pipelines. A device the game releases then ends,
	// D3D12 gives the same one out again as long as anything holds it
	void Shutdown();
	void DropReleased();

	// Drops everything the port holds of device (kernels, buffers, XeFG's pipelines, what failed on it) and waits for the
	// worker to be done with it: for a device whose owner is about to destroy what it stands on (D3D12OnVk)
	void Release(ID3D12Device* device);

	// The subgroup size one of the port's SPIR-V kernels (blob) is built for: the dot product kernels' own, 32 for the
	// others, whose 16x16x16 cooperative matrices are spread over 32 invocations
	uint32_t SubgroupSize(const void* blob);

	// The cooperative matrix self-test found another layout than the kernels' on device, or never answered: they stay off
	// there. Remembered for as long as the device is there, wherever XeFG runs meanwhile, and so is CudaFailed
	bool MatricesFailed(ID3D12Device* device);

	// Something of the CUDA kernels failed on device (a kernel's creation, a launch, the self-test): XeFG's shaders run
	// there while they stay the path, so Auto goes on to what it has after them
	bool CudaFailed(ID3D12Device* device);

	// How many of the network's 3 parts (coarse flow net, refinement flow net, fusion U-Net) the port's kernels ran
	// when XeFG last recorded them
	uint32_t PortedParts();
	constexpr uint32_t Parts = 3;

	constexpr const char* PathName(WaveMatrix::Path path)
	{
		using enum WaveMatrix::Path;
		return path == CooperativeMatrix ? "cooperative matrices" : path == DotProduct ? "int8 dot products"
			: path == Cuda ? "CUDA kernels" : "AMD intrinsics";
	}

	// Kernels created of the ones queued since the queue was last empty, 0 of 0 when idle
	struct KernelProgress
	{
		uint32_t done = 0;
		uint32_t total = 0;
	};

	KernelProgress Progress();
} // namespace NetworkPort
