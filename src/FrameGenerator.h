#pragma once

#include "NGX.h"
#include "Timing.h"
#include "WaveMatrix.h"
#include "XmxUploads.h"
#include "XeFG.h"

#include <wrl/client.h>

#include <memory>
#include <optional>

using Microsoft::WRL::ComPtr;

// One DLSSG feature instance, driving one XeFG context
class FrameGenerator
{
public:
	// 6x
	static constexpr uint32_t MaxFrames = 5;

	explicit FrameGenerator(ID3D12Device* device) : device(device) {}

	// Called once per generated frame, DLSSG.MultiFrameIndex 1 starts a new real frame.
	//
	// OptiScaler's cooperative capture (Exports.cpp's CooperativeCapture), at a set's first evaluation: captureList is
	// a command list of the caller's that runs right before cmdList, with the game's resources in the same states, and
	// takes every read of them for the whole set. cooperative: the caller asks whether the set's later evaluations read
	// none of them (NotCaptured), they then read the dll's copies instead. Neither changes anything for other callers
	NGXResult Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
		ID3D12GraphicsCommandList* captureList = nullptr, bool cooperative = false);

	// After a set's first evaluation, until the next one: why something after captureList (or without one, after that
	// evaluation's list) may still read a resource of the game's, nullptr where nothing does
	const char* NotCaptured() const { return notCaptured; }

	// Destroys generator once the GPU is done with what it recorded (DeferredDestroy)
	static void Retire(std::shared_ptr<FrameGenerator> generator);

private:
	// What the context was created for, it's recreated when any of it changes
	struct Settings
	{
		uint32_t width = 0;
		uint32_t height = 0;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		uint32_t initFlags = 0;
		uint32_t uiMode = XEFGD_UI_MODE_AUTO;
		int32_t model = 0;
		WaveMatrix::Path waveMatrix = WaveMatrix::Path::None; // int8 wave matrices for the default network
		int32_t rdna4Shaders = -1; // the setting: the stem is picked when XeFG creates its pipelines

		bool operator==(const Settings&) const = default;
	};

	// Copies of a real frame's inputs, XeFG reads them after the game moved on
	struct Frame
	{
		ComPtr<ID3D12Resource> backbuffer;
		ComPtr<ID3D12Resource> hudless;
		ComPtr<ID3D12Resource> depth;
		ComPtr<ID3D12Resource> mvecs;
		// The HUDless color for Cleaner UI, while the UI is interpolated and XeFG doesn't get it
		ComPtr<ID3D12Resource> bare;
		bool bareValid = false;
		bool bareMade = false; // it isn't the game's: MakeBare's, where the game gives none
		// The game's own 16-bit HDR colors where the two above are HDR10 ones, only where they're needed (CaptureColor)
		ComPtr<ID3D12Resource> exactBackbuffer;
		ComPtr<ID3D12Resource> exactHudless;
		xefgd_frame_t data{};
		bool valid = false;
		bool resized = false;   // depth and mvecs are ones CaptureInputs wrote
		bool padSplat = false;  // XeFG's motion vector splat is recorded as the dll's padded one
	};

	struct Context
	{
		xefgd_handle_t handle = nullptr;
		ComPtr<ID3D12Resource> outputs[MaxFrames];
		xefgd_2d_t outputBases[MaxFrames]{};
		ComPtr<ID3D12Resource> converted; // a 16-bit HDR output on its way to one of the game's no shader can write

		// The previous and the current real frame, ping-ponged between the first two. A capture into a capture list goes
		// to the one neither is in: it may run beside the last set's evaluations, which read both (OptiScaler's capture
		// list on the game's queue, its evaluations on another)
		Frame frames[3];
		uint32_t current = 0;
		uint32_t previous = 1;

		// The previous and the current real frame can be interpolated
		bool pairValid = false;

		// XMX networks only: their constants' way to the GPU
		std::unique_ptr<XmxUploads::Context> uploads;

		~Context();
	};

	enum class InterpolateResult
	{
		Interpolated,
		Skipped, // no usable pair, the real frame is shown instead
		Failed,
	};

	// A compute pass of the dll's, created at its first use
	struct Pass
	{
		// Descriptor sets handed out in turn: command lists recorded a few frames back still use theirs
		uint32_t sets;

		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		uint32_t next = 0;
		bool failed = false;
	};

	// What MakeBare keeps: the back buffer's alpha where there's no interface, found by UiBare.hlsl's counts some frames
	// after the GPU made them, and what its cells are believed
	struct UiAlpha
	{
		ComPtr<ID3D12Resource> counts, countsRead, scores;
		const volatile uint32_t* counted = nullptr; // countsRead, mapped
		uint32_t seen[256]{};  // the counts last read
		int32_t base = -1;     // in 8 bits. -1: not known yet, or the alpha doesn't tell
		int32_t found = -1;    // what the last counts said, and how many in a row
		uint32_t agreed = 0;
		bool fresh = false;    // base has changed since the last image
		uint32_t frame = 0;    // images made
		uint32_t width = 0, height = 0;
	};

	// Progress of the network port's kernels in the real and generated frames, see DrawProgressBar
	struct Bar
	{
		ComPtr<ID3D12Resource> strip; // the filled half on top of the empty one, in the outputs' format
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		uint32_t width = 0;
		uint32_t thickness = 0;
	};

	// 16-bit HDR, which XeFG doesn't take: it gets and gives HDR10 colors, converted at both ends
	bool Hdr16() const { return settings.format == DXGI_FORMAT_R16G16B16A16_FLOAT; }
	DXGI_FORMAT XeFGFormat() const { return Hdr16() ? DXGI_FORMAT_R10G10B10A2_UNORM : settings.format; }

	int32_t PickModel(uint32_t frameCount);
	bool CreateContext();
	void DrawProgressBar(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, uint32_t done, uint32_t total);
	void CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params, uint32_t frameCount,
		bool besideLastSet, bool cooperative);
	HRESULT CreatePass(Pass& pass, D3D12_SHADER_BYTECODE shader, uint32_t views);
	void ConvertHdr(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, D3D12_RESOURCE_STATES targetState,
		ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, bool toPq, bool alpha = false);
	bool CaptureColor(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState,
		xefgd_2d_t base, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& exact, bool keepExact, bool alpha = false);
	void ReadAlpha();
	bool MakeBare(ID3D12GraphicsCommandList* cmdList, Frame& frame, const Frame& previous, bool history, const uint32_t rendered[2]);
	bool WriteOutput(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output, ID3D12Resource* generated);
	Pass& InputsPass(ID3D12Resource* depth);
	bool HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs, const xefgd_frame_t& data);
	bool CaptureInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs, bool depthInverted,
		xefgd_2d_t size, Frame& frame);
	InterpolateResult Interpolate(ID3D12GraphicsCommandList* cmdList, D3D12_RESOURCE_DESC outputDesc,
		uint32_t frameIndex, uint32_t frameCount, float time);

	ComPtr<ID3D12Device> device;
	Settings settings;
	std::shared_ptr<Context> context;
	Bar bar;
	// Depth and motion vectors to half the output's size (shaders/HalfInputs.hlsl), once per real frame
	Pass halfPass{ 16 };
	Pass halfUintPass{ 16 }; // for a depth of integers that are the floats' bits
	// 16-bit HDR to HDR10 and back (shaders/HdrConvert.hlsl), up to 7 times per real frame
	Pass hdrPass{ 128 };
	// Cleaner UI's image without interface where the game gives none, and the count of alphas it goes by
	// (shaders/UiBare.hlsl), once per real frame
	Pass barePass{ 16 };
	Pass countPass{ 16 };
	UiAlpha uiAlpha;
	GpuTimer timer;
	std::shared_ptr<GpuProgress> progress = std::make_shared<GpuProgress>();
	bool createFailed = false; // retried when the settings change
	std::optional<bool> autoMultiFrame; // Auto takes model 16 above 2x on the device's GPU, unset until the first real frame
	int32_t pickedModel = 0; // Plugin::options.model at the last real frame
	uint32_t otherNetwork = 0; // real frames in a row whose frame count asked for the other network

	// Fixed at a set's first evaluation for a cooperative caller: the later ones read the back buffer from the dll's
	// copy of it, the game may be writing its own already. And what NotCaptured says
	bool copiesOnly = false;
	const char* notCaptured = "no set evaluated yet";
};
