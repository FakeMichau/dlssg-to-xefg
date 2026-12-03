#pragma once

#include "WaveMatrix.h"

#include <d3d12.h>

#include <cstddef>
#include <cstdint>

// Runs whole parts of XeFG's default network with the dll's own kernels on int8 wave matrices (native D3D12): while
// XeFG records a frame into the game's command list, the dispatches of a ported part are captured instead of recorded
// (their bindings and root constants), and at the part's last one the port records its own chain, which reads XeFG's
// inputs and writes XeFG's output of that part through XeFG's own descriptors, same bits. XeFG's weights are repacked
// into the port's layouts on the GPU the first time. Ported: the coarse flow net (6468, 11764, 12068 x6, 6972) and
// the refinement flow net (16432, 20336, 20832 x6, 5860) and the fusion U-Net (47728 .. 35852, 12 dispatches).
// The kernels are created on a worker thread, a part runs XeFG's own shaders until all of its kernels are there.
// DLSSG_TO_XEFG_PORT=0 turns the port off for good
namespace NetworkPort
{
	// libxess_fg created pipeline state pso from shader blob (its own bytecode, before any replacement)
	void OnPipeline(ID3D12PipelineState* pso, const void* blob, size_t size);

	// XeFG records into list between Begin and End on this thread; path: the wave matrices the port's kernels use,
	// None records XeFG's own dispatches
	void Begin(ID3D12GraphicsCommandList* list, WaveMatrix::Path path);
	void End();

	// Kernels created of the ones queued since the queue was last empty, 0 of 0 when idle
	struct KernelProgress
	{
		uint32_t done = 0;
		uint32_t total = 0;
	};

	KernelProgress Progress();
} // namespace NetworkPort
