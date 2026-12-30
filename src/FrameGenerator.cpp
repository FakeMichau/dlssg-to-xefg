#include "FrameGenerator.h"
#include "Diagnostics.h"
#include "RealVendor.h"
#include "WaveMatrix.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "NetworkPort.h"
#include "NvCuda.h"
#include "Plugin.h"
#include "Util.h"
#include "XeFGModels.h"
#include "shaders/Distort.h"
#include "shaders/HalfInputs.h"
#include "shaders/HdrConvert.h"

#include <DirectXMath.h>

#include <cmath>
#include <mutex>
#include <numbers>
#include <string>
#include <utility>

using namespace DirectX;

// States of the DLSSG resources when EvaluateFeature is called (same as dlssg-to-fsr3 assumes)
constexpr auto BackbufferState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto InputState = D3D12_RESOURCE_STATE_COPY_DEST; // depth, mvecs, hudless
constexpr auto OutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// What XeFG wants for its inputs, our copies always rest in this state
constexpr auto XeFGInputState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// XeFG's model override is one for the process: one creation at a time
static std::mutex creation;

FrameGenerator::Context::~Context()
{
	if (handle)
	{
		if (auto result = XeFG::Destroy(handle); result != XEFGD_RESULT_SUCCESS)
			Log::Warn("XeFG Destroy error: {}", result);
	}
}

static void XeFGLogCallback(const char* message, xefgd_logging_level_t level, void*)
{
	switch (level)
	{
	// These can come with every frame
	case XEFGD_LOGGING_LEVEL_ERROR:
		Log::Counted("error", std::format("XeFG: {}", message));
		break;
	case XEFGD_LOGGING_LEVEL_WARNING:
		Log::Counted("warn", std::format("XeFG: {}", message));
		break;
	default:
		Log::Info("XeFG: {}", message);
		break;
	}
}

static ComPtr<ID3D12Resource> CreateTexture(ID3D12Device* device, D3D12_RESOURCE_DESC desc,
	D3D12_RESOURCE_STATES state, const wchar_t* name)
{
	ComPtr<ID3D12Resource> texture;
	D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };

	// desc tends to come from a texture of the game's, whose alignment and layout describe how that one was placed:
	// a committed texture can be refused them
	desc.Alignment = 0;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

	if (HRESULT hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
		IID_PPV_ARGS(&texture));
		FAILED(hr))
	{
		Log::ErrorCounted("CreateCommittedResource error: {:X} ({}x{}, format: {}, flags: {:X}, mips: {}, array: {}, samples: {})",
			(uint32_t)hr, desc.Width, desc.Height, (uint32_t)desc.Format, (uint32_t)desc.Flags, desc.MipLevels,
			desc.DepthOrArraySize, desc.SampleDesc.Count);
		return nullptr;
	}

	texture->SetName(name);
	return texture;
}

// Depth copies become plain color textures where the format allows, anything can read those through SRVs
static void MakeReadableDepth(D3D12_RESOURCE_DESC& desc)
{
	switch (desc.Format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
		desc.Format = TypedFormat(desc.Format);
		desc.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		break;
	// Streamline's copy of the game's depth (kBufferTypeDepth, as in Cyberpunk 2077): the floats' bits. XeFG would read them
	// through a view of integers
	case DXGI_FORMAT_R32_UINT:
		desc.Format = DXGI_FORMAT_R32_FLOAT;
		break;
	default:
		break;
	}
}

// The flags a copy keeps from its source. The rest say how the game made and shares its texture (tight alignment,
// cross adapter, video...), and can make a committed texture invalid
constexpr D3D12_RESOURCE_FLAGS CopyFlags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
	D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

// A texture of desc in XeFGInputState: texture when it is one, else a fresh one
static bool Ensure(ID3D12Device* device, ComPtr<ID3D12Resource>& texture, const D3D12_RESOURCE_DESC& desc)
{
	if (texture)
	{
		auto current = texture->GetDesc();

		// The old one can still be in use by the GPU
		if (current.Width != desc.Width || current.Height != desc.Height || current.Format != desc.Format ||
			(current.Flags & CopyFlags) != desc.Flags)
		{
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(texture)));
		}
	}

	if (!texture)
		texture = CreateTexture(device, desc, XeFGInputState, L"dlssg-to-xefg input copy");

	return texture != nullptr;
}

// The format of a color's or motion vectors' copy. XeFG and Cleaner UI read the copies through views of their own format:
// - an sRGB one would give XeFG linear values, which it writes to its UNORM outputs as they are, darkening the generated
//   frames;
// - a view of a typeless one is invalid, for which Windows removes the device (887A0001).
static DXGI_FORMAT StoredFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
		return DXGI_FORMAT_B8G8R8X8_UNORM;
	default:
		return TypedFormat(format);
	}
}

// Copies source into copy, (re)created when the source changes, the copy is left in XeFGInputState
static bool Capture(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, ComPtr<ID3D12Resource>& copy, bool isDepth = false)
{
	if (!source)
	{
		copy.Reset();
		return false;
	}

	auto desc = source->GetDesc();
	desc.Flags &= CopyFlags;

	if (isDepth)
		MakeReadableDepth(desc);
	else
		desc.Format = StoredFormat(desc.Format);

	if (!Ensure(device, copy, desc))
		return false;

	Copy(cmdList, copy.Get(), XeFGInputState, source, sourceState);
	return true;
}

// The format a shader reads a depth buffer's depth through, UNKNOWN for what isn't one
static DXGI_FORMAT DepthViewFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R32_FLOAT:
		return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R32_UINT: // the floats' bits, see MakeReadableDepth
		return DXGI_FORMAT_R32_UINT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
	case DXGI_FORMAT_R16_UNORM:
		return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT:
		return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
		return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// The same for motion vectors: float formats with x and y in the first two channels
static DXGI_FORMAT VectorViewFormat(DXGI_FORMAT format)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R16G16_FLOAT:
	case DXGI_FORMAT_R32G32_FLOAT:
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
		return TypedFormat(format);
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// The same for distortion fields, which come in low precision formats too
static DXGI_FORMAT FieldViewFormat(DXGI_FORMAT format)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R16G16B16A16_UNORM:
	case DXGI_FORMAT_R16G16B16A16_SNORM:
	case DXGI_FORMAT_R16G16_UNORM:
	case DXGI_FORMAT_R16G16_SNORM:
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_SNORM:
	case DXGI_FORMAT_R8G8_UNORM:
	case DXGI_FORMAT_R8G8_SNORM:
		return TypedFormat(format);
	default:
		return VectorViewFormat(format);
	}
}

// Whether a shader can read a texture of the game's, in a format with a view: a plain 2D one
// ponytail: on Vulkan the game's images are taken to allow sampling, a Vulkan image can't be asked for its usage
static bool Readable(const D3D12_RESOURCE_DESC& desc)
{
	return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 &&
		!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
}

// Whether CaptureInputs' and DistortInputs' passes can read this depth and these motion vectors
static bool InputsReadable(ID3D12Resource* depth, ID3D12Resource* mvecs)
{
	const auto depthDesc = depth->GetDesc(), vectorDesc = mvecs->GetDesc();

	return Readable(depthDesc) && Readable(vectorDesc) && DepthViewFormat(depthDesc.Format) != DXGI_FORMAT_UNKNOWN &&
		VectorViewFormat(vectorDesc.Format) != DXGI_FORMAT_UNKNOWN;
}

// Whether CaptureInputs can lower this depth and these motion vectors, their regions in data, to half the back buffer's
// size: ones it can read, each between the back buffer's size and 1.9 times smaller per axis. At 2 there is nothing left to
// lower, and just below it too little to pay for the pass.
bool FrameGenerator::HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs, const xefgd_frame_t& data)
{
	const auto size = data.backBuffer.size;
	// Output / input is between 1.0 and 1.9
	const auto inRange = [](uint32_t input, uint32_t output)
		{
			return input <= output && uint64_t(output) * 10 <= uint64_t(input) * 19;
		};
	const auto lowerable = [&](xefgd_2d_t input) { return inRange(input.x, size.x) && inRange(input.y, size.y); };

	if (InputsPass(depth).failed || !lowerable(data.depth.size) || !lowerable(data.motionVectors.size) || size.x < 2 || size.y < 2)
		return false;

	const bool usable = InputsReadable(depth, mvecs);
	static bool logged = false;
	if (!usable && !std::exchange(logged, true))
	{
		const auto d = depth->GetDesc(), v = mvecs->GetDesc();
		Log::Info("Lower res MVs and depth: not here, a shader can't read depth {} (flags {:X}) or motion vectors {} (flags {:X})",
			(uint32_t)d.Format, (uint32_t)d.Flags, (uint32_t)v.Format, (uint32_t)v.Flags);
	}
	return usable;
}

// A view can't make floats of a texture of integers, the shader does then
FrameGenerator::Pass& FrameGenerator::InputsPass(ID3D12Resource* depth)
{
	const auto passes = halfPasses + (depth->GetDesc().Format == DXGI_FORMAT_R32_UINT ? 2 : 0);
	return passes[tweaks.choice.newPasses && !passes[1].failed];
}

// Creates pass from a shader with its root signature in it, for sets of so many views
HRESULT FrameGenerator::CreatePass(Pass& pass, D3D12_SHADER_BYTECODE shader, uint32_t views)
{
	D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
	pipelineDesc.CS = shader;
	const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, pass.sets * views,
		D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };

	HRESULT hr = device->CreateRootSignature(0, shader.pShaderBytecode, shader.BytecodeLength,
		IID_PPV_ARGS(&pass.rootSignature));
	pipelineDesc.pRootSignature = pass.rootSignature.Get();

	if (SUCCEEDED(hr))
		hr = device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&pass.heap));

	if (SUCCEEDED(hr))
		hr = device->CreateComputePipelineState(&pipelineDesc, IID_PPV_ARGS(&pass.pipeline));

	pass.failed = FAILED(hr);
	return hr;
}

// Writes source's colors into target, 16-bit HDR ones as HDR10 (toPq) or the other way around, for a target a shader can
// write and textures of the same size (shaders/HdrConvert.hlsl). base: the frame's top left in both. Both are back in their
// states afterwards
void FrameGenerator::ConvertHdr(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target,
	D3D12_RESOURCE_STATES targetState, ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, bool toPq)
{
	// Not a shader's state alone: the game's back buffer is in that one already, and D3D12OnVk only learns from a
	// transition which layout an image of the game's is in
	constexpr auto ReadState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;

	const auto targetDesc = target->GetDesc();
	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (hdrPass.next++ % hdrPass.sets) * 2;
	auto cpu = hdrPass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = hdrPass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	D3D12_SHADER_RESOURCE_VIEW_DESC read{ TypedFormat(source->GetDesc().Format), D3D12_SRV_DIMENSION_TEXTURE2D,
		D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
	read.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(source, &read, cpu);
	cpu.ptr += increment;
	const D3D12_UNORDERED_ACCESS_VIEW_DESC written{ TypedFormat(targetDesc.Format), D3D12_UAV_DIMENSION_TEXTURE2D };
	device->CreateUnorderedAccessView(target, nullptr, &written, cpu);

	const uint32_t constants[5] = { (uint32_t)targetDesc.Width, targetDesc.Height, base.x, base.y, toPq };
	ID3D12DescriptorHeap* heaps[] = { hdrPass.heap.Get() };

	Barrier(cmdList, source, sourceState, ReadState);
	Barrier(cmdList, target, targetState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(hdrPass.rootSignature.Get());
	cmdList->SetPipelineState(hdrPass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, (UINT)std::size(constants), constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((constants[0] + 7) / 8, (constants[1] + 7) / 8, 1);
	Barrier(cmdList, source, ReadState, sourceState);

	if (targetState != D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
		Barrier(cmdList, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, targetState);
	else
	{
		D3D12_RESOURCE_BARRIER uav{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		uav.UAV.pResource = target;
		cmdList->ResourceBarrier(1, &uav);
	}
}

// Whether ConvertHdr can read a texture's colors as 16-bit HDR ones. What else a game with such a back buffer hands over
// isn't scRGB
static bool IsHdr16Color(const D3D12_RESOURCE_DESC& desc)
{
	switch (TypedFormat(desc.Format))
	{
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
	case DXGI_FORMAT_R11G11B10_FLOAT:
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1;
	default:
		return false;
	}
}

// Capture for the back buffer and the HUDless color: copy is what XeFG reads, 16-bit HDR colors become HDR10 ones in it.
// Those are read straight from the game's texture, or from exact, a copy of it as it is, where that is wanted for more
// (keepExact) or a shader can't read the game's.
// On Vulkan the HUDless image is taken to allow sampling, like depth and motion vectors (HalfUsable)
bool FrameGenerator::CaptureColor(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& exact,
	bool keepExact)
{
	if (!source || !Hdr16())
		return Capture(device.Get(), cmdList, source, sourceState, copy);

	const auto sourceDesc = source->GetDesc();
	if (!IsHdr16Color(sourceDesc))
		return false;

	if (keepExact || (sourceDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
	{
		if (!Capture(device.Get(), cmdList, source, sourceState, exact))
			return false;

		source = exact.Get();
		sourceState = XeFGInputState;
	}

	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, sourceDesc.Width, sourceDesc.Height, 1, 1,
		XeFGFormat(), { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), copy, desc))
		return false;

	ConvertHdr(cmdList, copy.Get(), XeFGInputState, source, sourceState, base, true);
	return true;
}

// The middle of the game's HUDless color for Cleaner UI, which XeFG doesn't get while it interpolates the UI. In a buffer: the port
// has no descriptors of its own. Only of whole frames in formats that have the back buffer's values
static void CaptureCentre(ID3D12Device* device, ID3D12GraphicsCommandList* cmdList, ID3D12Resource* hudless,
	const xefgd_resource_t& region, ID3D12Resource* backbuffer, const xefgd_resource_t& shown, ComPtr<ID3D12Resource>& copy, NetworkPort::Centre& centre)
{
	centre = {};
	const auto desc = hudless->GetDesc(), shownDesc = backbuffer->GetDesc();
	const DXGI_FORMAT format = TypedFormat(StoredFormat(desc.Format));
	const bool ten = format == DXGI_FORMAT_R10G10B10A2_UNORM, blue = format == DXGI_FORMAT_B8G8R8A8_UNORM || format == DXGI_FORMAT_B8G8R8X8_UNORM;

	if ((!ten && !blue && format != DXGI_FORMAT_R8G8B8A8_UNORM) || desc.SampleDesc.Count != 1 ||
		ten != (TypedFormat(StoredFormat(shownDesc.Format)) == DXGI_FORMAT_R10G10B10A2_UNORM) || shown.base.x || shown.base.y ||
		region.size.x != shown.size.x || region.size.y != shown.size.y || region.base.x + region.size.x > desc.Width ||
		region.base.y + region.size.y > desc.Height)
		return;

	const uint32_t side = NetworkPort::CentreSide(shown.size.x, shown.size.y);
	const D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, uint64_t(side) * side * 4, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
		{ 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
	if (copy && copy->GetDesc().Width != bufferDesc.Width)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(copy)));

	const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
	if (!side || (!copy && FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bufferDesc, D3D12_RESOURCE_STATE_COMMON,
		nullptr, IID_PPV_ARGS(&copy)))))
		return;

	// On whole quads, and in the middle: XeFGCentre.hlsl looks for what is on both sides of it
	centre = { nullptr, nullptr, { (shown.size.x - side) / 2 & ~1u, (shown.size.y - side) / 2 & ~1u }, side, ten ? 2u : blue ? 1u : 0u };
	const uint32_t left = region.base.x + centre.from[0], top = region.base.y + centre.from[1];
	const D3D12_BOX box{ left, top, 0, left + side, top + side, 1 };
	D3D12_TEXTURE_COPY_LOCATION to{ copy.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
	to.PlacedFootprint = { 0, { format, side, side, 1, side * 4 } };
	const D3D12_TEXTURE_COPY_LOCATION from{ hudless, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };

	// A buffer is in no state at the start of a command list, and becomes a copy's destination by being one
	Barrier(cmdList, hudless, InputState, D3D12_RESOURCE_STATE_COPY_SOURCE);
	cmdList->CopyTextureRegion(&to, 0, 0, 0, &from, &box);
	Barrier(cmdList, hudless, D3D12_RESOURCE_STATE_COPY_SOURCE, InputState);
	Barrier(cmdList, copy.Get(), D3D12_RESOURCE_STATE_COPY_DEST, XeFGInputState);
}

// A generated frame of XeFG's into the game's output, false when a texture it takes can't be created. real: the real frame,
// for a letterboxed game: XeFG writes nothing outside of the back buffer's region, there its texture has whatever it had
bool FrameGenerator::WriteOutput(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output, ID3D12Resource* generated,
	ID3D12Resource* real, D3D12_RESOURCE_STATES realState)
{
	auto desc = output->GetDesc();
	const auto realDesc = real->GetDesc();
	const auto& region = context->frames[context->current].data.backBuffer;
	// A real frame of another size can't be copied over, a game that has one gets the whole texture as ever
	const bool whole = (!region.base.x && !region.base.y && region.size.x >= desc.Width && region.size.y >= desc.Height) ||
		realDesc.Width != desc.Width || realDesc.Height != desc.Height;

	// XeFG's region, or all of it
	const auto write = [&](ID3D12Resource* source)
		{
			if (whole)
				return Copy(cmdList, output, OutputState, source, OutputState);

			Copy(cmdList, output, OutputState, real, realState);
			CopyRegion(cmdList, output, OutputState, source, OutputState, { region.base.x, region.base.y, 0,
				(std::min)(region.base.x + region.size.x, (uint32_t)desc.Width), (std::min)(region.base.y + region.size.y, desc.Height), 1 });
		};

	if (!Hdr16())
	{
		write(generated);
		return true;
	}

	if (whole && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
	{
		ConvertHdr(cmdList, output, OutputState, generated, OutputState, {}, false);
		return true;
	}

	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	if (!context->converted)
		context->converted = CreateTexture(device.Get(), desc, OutputState, L"dlssg-to-xefg 16-bit output");

	if (!context->converted)
		return false;

	ConvertHdr(cmdList, context->converted.Get(), OutputState, generated, OutputState, {}, false);
	write(context->converted.Get());
	return true;
}

// Gives frame depth and motion vectors of a size, from half the depth's per axis to all of it, written by a pass that reads
// the game's own (shaders/HalfInputs.hlsl), and their regions in frame.data. For two reasons:
// - XeFG's motion vector splat is the costliest of its passes at the output's size, and it runs over the motion vectors'
//   pixels: half the back buffer's size, for inputs HalfUsable accepts;
// - XeFG turns down depth and motion vectors of different sizes.
//
// False when the pass or its textures can't be created: the caller copies them
bool FrameGenerator::CaptureInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs,
	bool depthInverted, xefgd_2d_t size, Frame& frame)
{
	auto& data = frame.data;
	auto& pass = InputsPass(depth);
	static constexpr D3D12_SHADER_BYTECODE Shaders[] = { { HalfInputs, sizeof(HalfInputs) },
		{ HalfInputsGrouped, sizeof(HalfInputsGrouped) }, { HalfInputsUint, sizeof(HalfInputsUint) },
		{ HalfInputsUintGrouped, sizeof(HalfInputsUintGrouped) } };
	const auto depthSize = data.depth.size, vectorSize = data.motionVectors.size;
	const DXGI_FORMAT depthFormat = DepthViewFormat(depth->GetDesc().Format);
	const DXGI_FORMAT vectorFormat = VectorViewFormat(mvecs->GetDesc().Format);

	if (!pass.pipeline)
	{
		if (HRESULT hr = CreatePass(pass, Shaders[&pass - halfPasses], 4); FAILED(hr))
		{
			// The other variant, if that was the grouped one
			if (&InputsPass(depth) != &pass)
			{
				NetworkPort::Lost(device.Get(), "new inputs pass");
				return CaptureInputs(cmdList, depth, mvecs, depthInverted, size, frame);
			}
			NetworkPort::Lost(device.Get(), "inputs pass");
			Log::Warn("Resized depth and motion vectors: the pass couldn't be created ({:X}), copying them", (uint32_t)hr);
			return false;
		}
	}

	D3D12_RESOURCE_DESC halfDesc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size.x, size.y, 1, 1, DXGI_FORMAT_R32_FLOAT, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), frame.depth, halfDesc))
		return false;

	// XeFG stores the vectors it splats as halves itself
	halfDesc.Format = DXGI_FORMAT_R16G16_FLOAT;

	if (!Ensure(device.Get(), frame.mvecs, halfDesc))
		return false;

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (pass.next++ % pass.sets) * 4;
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	const auto view = [&](ID3D12Resource* resource, DXGI_FORMAT format, bool write)
		{
			if (write)
			{
				D3D12_UNORDERED_ACCESS_VIEW_DESC desc{ format, D3D12_UAV_DIMENSION_TEXTURE2D };
				device->CreateUnorderedAccessView(resource, nullptr, &desc, cpu);
			}
			else
			{
				D3D12_SHADER_RESOURCE_VIEW_DESC desc{ format, D3D12_SRV_DIMENSION_TEXTURE2D,
					D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
				desc.Texture2D.MipLevels = 1;
				device->CreateShaderResourceView(resource, &desc, cpu);
			}

			cpu.ptr += increment;
		};

	if ((&pass - halfPasses) & 1)
		ran |= NetworkPort::RanGroupedInputs;

	view(depth, depthFormat, false);
	view(mvecs, vectorFormat, false);
	view(frame.depth.Get(), DXGI_FORMAT_R32_FLOAT, true);
	view(frame.mvecs.Get(), DXGI_FORMAT_R16G16_FLOAT, true);

	const uint32_t constants[12] = { data.depth.base.x, data.depth.base.y, data.motionVectors.base.x,
		data.motionVectors.base.y, depthSize.x, depthSize.y, vectorSize.x, vectorSize.y, size.x, size.y, depthInverted,
		frame.quarters };
	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };

	Barrier(cmdList, depth, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	Barrier(cmdList, mvecs, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	Barrier(cmdList, frame.depth.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	Barrier(cmdList, frame.mvecs.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(pass.rootSignature.Get());
	cmdList->SetPipelineState(pass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, (UINT)std::size(constants), constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((size.x + 7) / 8, (size.y + 7) / 8, 1);
	Barrier(cmdList, depth, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	Barrier(cmdList, mvecs, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	Barrier(cmdList, frame.depth.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);
	Barrier(cmdList, frame.mvecs.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);

	// The vectors are still in pixels of their source
	data.motionVectorScale[0] *= (float)size.x / (float)vectorSize.x;
	data.motionVectorScale[1] *= (float)size.y / (float)vectorSize.y;
	data.depth = { nullptr, {}, size };
	data.motionVectors = { nullptr, {}, size };
	return true;
}

static xefgd_resource_t Subrect(const NGXParameter& params, const char* name, ID3D12Resource* resource)
{
	auto key = [name](const char* field) { return std::format("DLSSG.{}Subrect{}", name, field); };

	xefgd_resource_t subrect{};
	subrect.base = { params.GetOr<uint32_t>(key("BaseX").c_str(), 0), params.GetOr<uint32_t>(key("BaseY").c_str(), 0) };
	subrect.size = { params.GetOr<uint32_t>(key("Width").c_str(), 0), params.GetOr<uint32_t>(key("Height").c_str(), 0) };

	if (subrect.size.x == 0 || subrect.size.y == 0)
	{
		auto desc = resource->GetDesc();
		subrect.base = {};
		subrect.size = { (uint32_t)desc.Width, desc.Height };
	}

	return subrect;
}

// Distorts depth and motion vectors like the game's image, by the field it gives (shaders/Distort.hlsl): into
// frame.distortedDepth and distortedMvecs, both of the depth's size and left in InputState like the game's own, and their
// regions in frame.data. XeFG has no input for such a field, the two don't fit the image otherwise.
//
// False when that can't be done: they are used undistorted
bool FrameGenerator::DistortInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* field, const NGXParameter& params,
	ID3D12Resource* depth, ID3D12Resource* mvecs, Frame& frame)
{
	auto& data = frame.data;
	const auto depthDesc = depth->GetDesc(), vectorDesc = mvecs->GetDesc(), fieldDesc = field->GetDesc();
	const DXGI_FORMAT fieldFormat = FieldViewFormat(fieldDesc.Format);
	const bool integers = depthDesc.Format == DXGI_FORMAT_R32_UINT;
	auto& pass = distortPasses[integers];

	static bool logged = false;
	if (!std::exchange(logged, true))
		Log::Info("The game gives a distortion field: {}x{}, format {}, for depth {}x{} and motion vectors {}x{}", fieldDesc.Width,
			fieldDesc.Height, (uint32_t)fieldDesc.Format, data.depth.size.x, data.depth.size.y, data.motionVectors.size.x,
			data.motionVectors.size.y);

	if (pass.failed)
		return false;

	if (!InputsReadable(depth, mvecs) || !Readable(fieldDesc) || fieldFormat == DXGI_FORMAT_UNKNOWN)
	{
		static bool warned = false;
		if (!std::exchange(warned, true))
			Log::Warn("Distortion field: a shader can't read it (format {}, flags {:X}), depth {} ({:X}) or motion vectors {} ({:X}), "
				"going without it", (uint32_t)fieldDesc.Format, (uint32_t)fieldDesc.Flags, (uint32_t)depthDesc.Format,
				(uint32_t)depthDesc.Flags, (uint32_t)vectorDesc.Format, (uint32_t)vectorDesc.Flags);
		return false;
	}

	if (!pass.pipeline)
	{
		const auto shader = integers ? D3D12_SHADER_BYTECODE{ DistortUint, sizeof(DistortUint) }
			: D3D12_SHADER_BYTECODE{ Distort, sizeof(Distort) };
		if (HRESULT hr = CreatePass(pass, shader, 5); FAILED(hr))
		{
			Log::Warn("Distortion field: the pass couldn't be created ({:X}), going without it", (uint32_t)hr);
			return false;
		}
	}

	const auto size = data.depth.size, vectorSize = data.motionVectors.size;
	D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size.x, size.y, 1, 1, DXGI_FORMAT_R32_FLOAT, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), frame.distortedDepth, desc))
		return false;

	desc.Format = DXGI_FORMAT_R16G16_FLOAT;

	if (!Ensure(device.Get(), frame.distortedMvecs, desc))
		return false;

	auto region = Subrect(params, "BidirectionalDistortionField", field);
	if (uint64_t(region.base.x) + region.size.x > fieldDesc.Width || uint64_t(region.base.y) + region.size.y > fieldDesc.Height)
		region = { nullptr, {}, { (uint32_t)fieldDesc.Width, fieldDesc.Height } };

	// Low precision formats come with a formula to convert them
	float scale = 1.0f, bias = 0.0f;
	if (params.GetOr<uint32_t>("DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision", 0))
	{
		scale = params.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 1.0f);
		bias = params.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Bias", 0.0f);
	}

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (pass.next++ % pass.sets) * 5;
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	const auto read = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC view{ format, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			view.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(resource, &view, cpu);
			cpu.ptr += increment;
		};
	const auto write = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			const D3D12_UNORDERED_ACCESS_VIEW_DESC view{ format, D3D12_UAV_DIMENSION_TEXTURE2D };
			device->CreateUnorderedAccessView(resource, nullptr, &view, cpu);
			cpu.ptr += increment;
		};

	read(depth, DepthViewFormat(depthDesc.Format));
	read(mvecs, VectorViewFormat(vectorDesc.Format));
	read(field, fieldFormat);
	write(frame.distortedDepth.Get(), DXGI_FORMAT_R32_FLOAT);
	write(frame.distortedMvecs.Get(), DXGI_FORMAT_R16G16_FLOAT);

	// The field is in the units of the motion vectors, the shader wants both in UVs
	const float toUv[2] = { data.motionVectorScale[0] / vectorSize.x, data.motionVectorScale[1] / vectorSize.y };
	const struct
	{
		xefgd_2d_t depthBase, depthSize, vectorBase, vectorSize, fieldBase, fieldSize;
		float fieldScale[2], fieldBias[2], vectorScale[2];
	} constants{ data.depth.base, size, data.motionVectors.base, vectorSize, region.base, region.size,
		{ scale * toUv[0], scale * toUv[1] }, { bias * toUv[0], bias * toUv[1] }, { toUv[0], toUv[1] } };
	static_assert(sizeof(constants) == 18 * 4);

	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };
	ID3D12Resource* const sources[] = { depth, mvecs, field };
	ID3D12Resource* const targets[] = { frame.distortedDepth.Get(), frame.distortedMvecs.Get() };

	for (auto source : sources)
		Barrier(cmdList, source, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	for (auto target : targets)
		Barrier(cmdList, target, XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(pass.rootSignature.Get());
	cmdList->SetPipelineState(pass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, sizeof(constants) / 4, &constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((size.x + 7) / 8, (size.y + 7) / 8, 1);
	for (auto source : sources)
		Barrier(cmdList, source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	for (auto target : targets)
		Barrier(cmdList, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, InputState);

	// The vectors are in pixels of the depth's size now
	data.motionVectorScale[0] = data.motionVectorScale[1] = 1.0f;
	data.depth = { nullptr, {}, size };
	data.motionVectors = { nullptr, {}, size };
	return true;
}

static XMFLOAT3 GetVector(const NGXParameter& params, const char* name)
{
	auto key = [name](const char* axis) { return std::format("DLSSG.{}{}", name, axis); };
	return { params.GetOr(key("X").c_str(), 0.0f), params.GetOr(key("Y").c_str(), 0.0f),
			 params.GetOr(key("Z").c_str(), 0.0f) };
}

// XeFG's scene change detection uses the forward axis
static void GetViewMatrix(const NGXParameter& params, float* out)
{
	const XMFLOAT3 pos = GetVector(params, "CameraPos");
	const XMFLOAT3 right = GetVector(params, "CameraRight");
	const XMFLOAT3 up = GetVector(params, "CameraUp");
	const XMFLOAT3 forward = GetVector(params, "CameraFwd");

	// All zero disables XeFG's scene change detection
	if (forward.x == 0.0f && forward.y == 0.0f && forward.z == 0.0f)
		return;

	XMVECTOR p = XMLoadFloat3(&pos);
	XMMATRIX view = { XMVectorSet(right.x, up.x, forward.x, 0.0f), XMVectorSet(right.y, up.y, forward.y, 0.0f),
					  XMVectorSet(right.z, up.z, forward.z, 0.0f),
					  XMVectorSet(-XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&right))),
								  -XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&up))),
								  -XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&forward))), 1.0f) };

	memcpy(out, view.r, sizeof(view));
}

// Near/far/fov from a perspective view to clip matrix, dlssg-to-fsr3's approach. Near and far come out in depth
// buffer order
static bool CameraFromViewToClip(const NGXParameter& params, float& cameraNear, float& cameraFar, float& fov)
{
	float(*viewToClip)[4] = nullptr;
	params.Get("DLSSG.CameraViewToClip", reinterpret_cast<void**>(&viewToClip));

	if (params.GetOr<uint32_t>("DLSSG.OrthoProjection", 0) || !viewToClip)
		return false;

	// Some games (RTX Remix ones) pass zero or identity
	float m[4][4] = {};
	if (memcmp(viewToClip, m, sizeof(m)) == 0)
		return false;

	m[0][0] = m[1][1] = m[2][2] = m[3][3] = 1.0f;
	if (memcmp(viewToClip, m, sizeof(m)) == 0)
		return false;

	const double b = viewToClip[1][1];
	const double c = viewToClip[2][2];
	const double d = viewToClip[3][2];
	const double e = viewToClip[2][3];

	if (e < 0.0)
	{
		cameraNear = (float)(c == 0.0 ? 0.0 : d / c);
		cameraFar = (float)(d / (c + 1.0));
	}
	else
	{
		cameraNear = (float)(c == 0.0 ? 0.0 : -d / c);
		cameraFar = (float)(-d / (c - 1.0));
	}

	// Exactly infinite: the division above is by 0
	if (!std::isfinite(cameraFar))
		cameraFar = 0.0f;

	// Negative where the matrix flips Y
	fov = (float)(2.0 * std::atan(1.0 / std::abs(b)));

	return cameraNear >= 0.0f && cameraFar >= 0.0f;
}

// Unreal's executables live in Binaries\<platform> and end with -Shipping
static bool IsUnrealEngine()
{
	static const bool isUnreal = []
		{
			wchar_t path[MAX_PATH]{};
			GetModuleFileNameW(nullptr, path, MAX_PATH);
			_wcslwr_s(path);

			std::wstring_view exe = path;
			return exe.find(L"\\binaries\\win64\\") != exe.npos || exe.find(L"\\binaries\\wingdk\\") != exe.npos ||
				exe.ends_with(L"-shipping.exe");
		}();

	return isUnreal;
}

// XeFG's default network does nothing with it: the right one, a zero one and one of NaNs give the same frames, also over a cut of
// the camera (1.3.4). What model 17 does isn't known, so it gets sane values.
// Left handed perspective matrix (row vectors) matching the depth buffer: inverted depth swaps near and far,
// cameraFar == 0 means an infinite far plane
static void GetProjectionMatrix(const NGXParameter& params, bool depthInverted, float aspectRatio, float* out)
{
	float cameraNear = 0.0f;
	float cameraFar = 0.0f;
	float fov = 0.0f;

	// Unreal doesn't pass a correct CameraViewToClip, its separate camera values are fine
	if (!IsUnrealEngine() && CameraFromViewToClip(params, cameraNear, cameraFar, fov))
	{
		if (depthInverted)
			std::swap(cameraNear, cameraFar);
	}
	else
	{
		cameraNear = params.GetOr("DLSSG.CameraNear", 0.0f);
		cameraFar = params.GetOr("DLSSG.CameraFar", 0.0f);
		fov = params.GetOr("DLSSG.CameraFOV", 0.0f);

		// Some games pass degrees, some radians
		if (fov > 10.0f)
			fov *= std::numbers::pi_v<float> / 180.0f;
	}

	if (float paramAspectRatio = params.GetOr("DLSSG.CameraAspectRatio", 0.0f); paramAspectRatio > 0.0f)
		aspectRatio = paramAspectRatio;

	if (!(cameraNear > 0.0f && cameraFar >= 0.0f && fov > 0.0f && aspectRatio > 0.0f))
		return;

	const bool infinite = cameraFar == 0.0f || std::isinf(cameraFar);
	const float h = 1.0f / std::tan(fov * 0.5f);
	const float w = h / aspectRatio;

	// z_ndc = (a * z + b) / z
	float a;
	float b;

	if (infinite)
	{
		a = depthInverted ? 0.0f : 1.0f;
		b = depthInverted ? cameraNear : -cameraNear;
	}
	else
	{
		if (XMScalarNearEqual(cameraNear, cameraFar, 0.00001f))
			cameraFar++;

		const float range = cameraFar - cameraNear;
		a = depthInverted ? -cameraNear / range : cameraFar / range;
		b = depthInverted ? cameraNear * cameraFar / range : -cameraNear * cameraFar / range;
	}

	const float projection[16] = { w, 0, 0, 0, 0, h, 0, 0, 0, 0, a, 1, 0, 0, b, 0 };
	memcpy(out, projection, sizeof(projection));
}

// Whether an Intel GPU has XMX, by PCI device id (Mesa's iris_pci_ids.h and intel_device_info.c). cm: XeFG would run its CM
// kernels on it, which takes no more than LSC: Meteor Lake and Arrow Lake S and U have that without XMX, everything
// newer than this list surely has both. Without cm (Vulkan) the list decides
static bool HasXmx(uint32_t device, bool cm)
{
	switch (device)
	{
	case 0x7D40: case 0x7D41: case 0x7D45: case 0x7D55: case 0x7D60: case 0x7D67: case 0x7DD5:
		return false;
	case 0x7D51: case 0x7DD1:                       // Arrow Lake H
	case 0x6420: case 0x64A0: case 0x64B0:          // Lunar Lake
	case 0xFD80: case 0xFD81:                       // Wildcat Lake
		return true;
	default:
		return cm || (device >= 0x5690 && device <= 0x56C2) || // Alchemist
			(device >= 0xE200 && device <= 0xE2FF) ||          // Battlemage
			(device >= 0xB080 && device <= 0xB0BF) ||          // Panther Lake
			(device >= 0xD740 && device <= 0xD75F);            // Nova Lake
	}
}

// XeFG's own check: whether it would run its CM kernels, model 17, on device
static bool RunsCm(ID3D12Device* device)
{
	// They need Intel's D3D12 driver extension, which Vulkan doesn't have. The probe creates an XeFG context: not on GPUs that
	// are known to be another vendor's
	const uint32_t vendor = RealVendor::PciIds(device) >> 16;
	if (D3D12OnVk::IsDevice(device) || (vendor && vendor != RealVendor::Intel))
		return false;

	static const bool runs = [device]
		{
			// The probe goes by the adapter's vendor before it looks for Intel's extension
			RealVendor::Scope realVendor(device);
			std::scoped_lock lock(creation);
			const bool supported = XeFG::AutoModel(device) == XeFGModels::Cm;
			Log::Info("Model 17 (Intel's CM kernels) supported: {}", supported);
			return supported;
		}();
	return runs;
}

// The tab's choice as far as it can run here. Auto: 17 where XeFG runs CM kernels, else 18
int32_t FrameGenerator::PickModel()
{
	const bool cm = RunsCm(device.Get());

	if (!std::exchange(gpuKnown, true))
	{
		const uint32_t gpu = RealVendor::PciIds(device.Get());
		const bool intel = gpu >> 16 == RealVendor::Intel;
		Plugin::intel = intel;
		Plugin::hasXmx = intel && HasXmx(gpu & 0xFFFF, cm);
	}

	Plugin::cmModel = cm;

	return cm && !Plugin::cmFailed && Plugin::options.model != XeFGModels::Hlsl ? XeFGModels::Cm : XeFGModels::Hlsl;
}

// int8 wave matrices only run the default network: on native D3D12 AMD's intrinsics, on Vulkan the network
// port's cooperative matrix kernels; or on both the port's int8 dot product kernels, ahead of those where the device
// prefers them, or its CUDA kernels.
// Auto on an NVIDIA GPU, on either API: the CUDA kernels where they run and haven't failed, else XeFG's own
// shaders. Only DLSSG_TO_XEFG_DOT=1 puts the dot products ahead of them, as on any GPU
static WaveMatrix::Path PickWaveMatrix(ID3D12Device* device, int32_t model)
{
	using Plugin::Xmx;
	using enum WaveMatrix::Path;

	const bool kernels = XeFGModels::Get(model).ownKernels;
	const bool cooperative = kernels && D3D12OnVk::CooperativeMatrices(device);
	const auto dot = kernels ? D3D12OnVk::IntegerDotProducts(device) : D3D12OnVk::DotProducts::None;
	const auto picked = Plugin::ForApi(Plugin::options.waveMatrices, D3D12OnVk::IsDevice(device));
	Plugin::vulkan = D3D12OnVk::IsDevice(device);
	Plugin::cooperativeMatrices = cooperative ? Xmx::Supported : Xmx::Unsupported;
	Plugin::dotProducts = dot != D3D12OnVk::DotProducts::None ? Xmx::Supported : Xmx::Unsupported;

	if (!kernels || D3D12OnVk::IsDevice(device))
	{
		// A D3D12OnVk device's CUDA kernels go through VK_NVX_binary_import
		const bool cuda = kernels && D3D12OnVk::IsDevice(device) && NvCuda::Supported(device, 0);
		// An NVIDIA GPU's cooperative matrices only run when they're picked: its kernels are the CUDA ones
		const bool nvidia = D3D12OnVk::VendorId(device) == 0x10DE;
		Plugin::amdIntrinsics = Xmx::Unsupported;
		Plugin::cuda = cuda ? Xmx::Supported : Xmx::Unsupported;
		switch (picked)
		{
		case Plugin::WaveMatrices::Auto:
			return dot == D3D12OnVk::DotProducts::Preferred ? DotProduct : cuda && !NetworkPort::CudaFailed(device) ? Cuda
				: cooperative && !nvidia && !NetworkPort::MatricesFailed(device) ? CooperativeMatrix
				: dot == D3D12OnVk::DotProducts::Fallback ? DotProduct : None;
		case Plugin::WaveMatrices::Cuda:
			return cuda ? Cuda : None;
		case Plugin::WaveMatrices::CooperativeMatrix:
			return cooperative ? CooperativeMatrix : None;
		case Plugin::WaveMatrices::DotProduct:
			return dot != D3D12OnVk::DotProducts::None ? DotProduct : None;
		default:
			return None;
		}
	}

	const auto support = WaveMatrix::Prepare(device);
	const auto dots = support.dots.dots;
	Plugin::amdIntrinsics = support.amdIntrinsics ? Xmx::Supported : Xmx::Unsupported;
	Plugin::dotProducts = dots != D3D12OnVk::DotProducts::None ? Xmx::Supported : Xmx::Unsupported;
	// On vkd3d-proton also where its Vulkan device runs them: picking them moves XeFG there (Exports.cpp)
	Plugin::cuda = support.cuda || Plugin::vkd3dCuda ? Xmx::Supported : Xmx::Unsupported;

	switch (picked)
	{
	case Plugin::WaveMatrices::Auto:
		// The dot products are only preferred on RDNA2, unless DLSSG_TO_XEFG_DOT=1 says so. On RDNA3 and RDNA4 on vkd3d-proton
		// they come last: here is where XeFG runs with the interop off or given up
		return dots == D3D12OnVk::DotProducts::Preferred ? DotProduct : support.cuda && !NetworkPort::CudaFailed(device) ? Cuda
			: support.amdIntrinsics ? AmdIntrinsics : dots == D3D12OnVk::DotProducts::Fallback ? DotProduct : None;
	case Plugin::WaveMatrices::Cuda:
		return support.cuda ? Cuda : None;
	case Plugin::WaveMatrices::AmdIntrinsics:
		return support.amdIntrinsics ? AmdIntrinsics : None;
	case Plugin::WaveMatrices::DotProduct:
		return dots != D3D12OnVk::DotProducts::None ? DotProduct : None;
	default:
		return None;
	}
}

bool FrameGenerator::CreateContext()
{
	auto newContext = std::make_shared<Context>();

	if (Hdr16() && !hdrPass.pipeline)
	{
		if (HRESULT hr = CreatePass(hdrPass, { HdrConvert, sizeof(HdrConvert) }, 2); FAILED(hr))
		{
			createError = std::format("16-bit HDR: the pass that converts it for XeFG couldn't be created ({:X})", (uint32_t)hr);
			Log::Error("{}", createError);
			return false;
		}
	}

	// XeFG reads the adapter's vendor while creating its context and pipelines
	RealVendor::Scope realVendor(device.Get());
	std::scoped_lock lock(creation);

	// Process wide, they also affect other XeFG contexts. Must happen before the context picks its model
	XeFG::SetMaxInterpolatedFrames(MaxFrames);
	XeFG::OverrideModel(settings.model);

	if (auto result = XeFG::CreateContext(device.Get(), &newContext->handle); result != XEFGD_RESULT_SUCCESS)
	{
		createError = std::format("XeFG CreateContext error: {}", result);
		Log::Error("{}", createError);
		return false;
	}

	XeFG::SetLoggingCallback(newContext->handle, XEFGD_LOGGING_LEVEL_INFO, XeFGLogCallback);

	xefgd_init_params_t initParams{};
	initParams.outputResolution = { settings.width, settings.height };
	initParams.backBufferFormat = XeFGFormat();
	initParams.initFlags = settings.initFlags;
	initParams.maxInterpolatedFrames = MaxFrames;
	initParams.uiMode = settings.uiMode;

	Log::Info("Creating XeFG context: {}x{}, format: {}{}, flags: {:X}, ui mode: {}, model: {}", settings.width,
		settings.height, (uint32_t)XeFGFormat(), Hdr16() ? " (HDR10, converted from and to 16-bit HDR)" : "",
		settings.initFlags, settings.uiMode, settings.model);

	const auto uploads = static_cast<XmxUploads::Mode>(Plugin::options.xmxUploads.load());
	const bool cm = XeFGModels::Get(settings.model).cm;
	Diagnostics::ContextCreated(settings.model, cm, uploads);
	if (cm)
		newContext->uploads = std::make_unique<XmxUploads::Context>(device.Get(), uploads);

	// Of the CM network only the HLSL passes come by the hooks
	if (XeFGModels::Get(settings.model).cm)
		WaveMatrix::HookPipelines(device.Get());

	// Init creates the network's pipelines
	WaveMatrix::Scope ownPipelines;

	if (auto result = XeFG::Init(newContext->handle, initParams); result != XEFGD_RESULT_SUCCESS)
	{
		createError = std::format("XeFG Init error: {}", result);
		Log::Error("{}", createError);
		return false;
	}

	context = std::move(newContext);
	return true;
}

// besideLastSet: cmdList is a capture list that may run on the GPU beside the last set's evaluations. cooperative: the
// set's later evaluations read the real frame from the dll's copy
void FrameGenerator::CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
	bool besideLastSet, bool cooperative)
{
	static bool warnedCameraMotion = false;
	if (params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) == 0 && !std::exchange(warnedCameraMotion, true))
		Log::Warn("DLSSG.CameraMotionIncluded is 0, the camera's motion is missing from the motion vectors");

	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto hudless = params.GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr);
	Plugin::hudlessProvided = hudless != nullptr;

	const bool cleanUi = Plugin::options.uiInterpolation && tweaks.cleanUi && tweaks.sharpBlend && Plugin::options.cleanUiStrength > 0;

	// XeFG doesn't get it while it interpolates the UI, only Cleaner UI some of it
	const auto bare = cleanUi ? hudless : nullptr;
	if (Plugin::options.uiInterpolation)
		hudless = nullptr;

	auto depth = params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr);
	auto mvecs = params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);

	const bool depthInverted = params.GetOr<uint32_t>("DLSSG.DepthInverted", 0) != 0;

	Settings wanted;
	auto outputDesc = output->GetDesc();
	wanted.width = (uint32_t)outputDesc.Width;
	wanted.height = outputDesc.Height;
	wanted.format = TypedFormat(outputDesc.Format);

	// XeFG tells the UI by comparing the two colors, in the same encoding
	if (hudless && wanted.format == DXGI_FORMAT_R16G16B16A16_FLOAT && !IsHdr16Color(hudless->GetDesc()))
	{
		static const bool logged = (Log::Warn("The HUDless color's format {} isn't 16-bit HDR like the back buffer's, it's "
			"left out", (uint32_t)hudless->GetDesc().Format), true);
		(void)logged;
		hudless = nullptr;
	}

	wanted.initFlags = (depthInverted ? XEFGD_INIT_FLAG_INVERTED_DEPTH : 0) |
		(params.GetOr<uint32_t>("DLSSG.MvecJittered", 0) ? XEFGD_INIT_FLAG_JITTERED_MV : 0);
	wanted.uiMode = hudless ? XEFGD_UI_MODE_BACKBUFFER_HUDLESS : XEFGD_UI_MODE_AUTO;
	wanted.model = PickModel();
	wanted.waveMatrix = PickWaveMatrix(device.Get(), wanted.model);

	if (wanted != settings)
	{
		settings = wanted;
		createFailed = false;

		if (context)
			DeferredDestroy::Add(std::move(context));
	}

	if (!context && !createFailed)
	{
		createFailed = !CreateContext();

		// Where only Intel's kernels can't start the default network runs from now on
		if (createFailed && settings.model != XeFGModels::Hlsl)
		{
			settings.model = XeFGModels::Hlsl;
			settings.waveMatrix = PickWaveMatrix(device.Get(), settings.model);
			createFailed = !CreateContext();

			if (createFailed)
				settings = wanted;
			else
			{
				Log::Warn("Model {} couldn't start, model {} runs instead from now on", wanted.model, settings.model);
				Plugin::cmFailed = true;
			}
		}
	}

	if (!context)
		return;

	XeFG::SetDebugLines(Plugin::options.debugLines);

	// The real frame goes where the last set's evaluations don't read: not the current one, and beside them not the
	// previous one either. Otherwise the first two take turns
	uint32_t next = 0;
	while (next == context->current || (besideLastSet && next == context->previous))
		next++;

	context->previous = std::exchange(context->current, next);
	auto& frame = context->frames[context->current];
	auto& previous = context->frames[context->previous];

	auto& data = frame.data;
	data = {};
	data.backBuffer = Subrect(params, "Backbuffer", backbuffer);
	data.depth = Subrect(params, "Depth", depth);
	data.motionVectors = Subrect(params, "MVecs", mvecs);

	// Unlike Streamline's constant, the NGX parameter already converts to pixels
	data.motionVectorScale[0] = params.GetOr("DLSSG.MvecScaleX", 1.0f);
	data.motionVectorScale[1] = params.GetOr("DLSSG.MvecScaleY", 1.0f);

	if (data.motionVectorScale[0] == 0.0f || data.motionVectorScale[1] == 0.0f)
		data.motionVectorScale[0] = data.motionVectorScale[1] = 1.0f;

	bool captured = CaptureColor(cmdList, backbuffer, BackbufferState, data.backBuffer.base, frame.backbuffer,
		frame.exactBackbuffer, cooperative);

	const auto sameSize = [&data]
		{
			return data.depth.size.x == data.motionVectors.size.x && data.depth.size.y == data.motionVectors.size.y;
		};

	if (!sameSize())
	{
		// One of them may be said to be larger than its texture
		const auto clamp = [](xefgd_resource_t& region, const D3D12_RESOURCE_DESC& desc)
			{
				if (region.base.x < desc.Width && region.base.y < desc.Height)
					region.size = { (std::min)(region.size.x, (uint32_t)desc.Width - region.base.x),
						(std::min)(region.size.y, desc.Height - region.base.y) };
			};
		clamp(data.depth, depth->GetDesc());
		clamp(data.motionVectors, mvecs->GetDesc());
	}

	// Ahead of everything that reads the two. From here on they are the distorted ones, in the same state
	const auto field = params.GetOr<ID3D12Resource*>("DLSSG.BidirectionalDistortionField", nullptr);
	const bool distorted = field && DistortInputs(cmdList, field, params, depth, mvecs, frame);
	if (distorted)
	{
		depth = frame.distortedDepth.Get();
		mvecs = frame.distortedMvecs.Get();
	}

	// The size the game's jitter offset is in pixels of
	const auto jitteredSize = data.depth.size;
	const auto outputSize = data.backBuffer.size;
	// From output-size depth, 2x2 pixels a block, and only for the padded splat with the motion map: without them the nearest
	// pixel alone would widen everything in front. Whether they run shows once this frame is captured, the last one tells
	frame.quarters = tweaks.sharpBlend && (tweaks.motionMap || cleanUi) && !XeFGModels::Get(settings.model).cm &&
		NetworkPort::QuartersUsable() && data.depth.size.x + 1 >= outputSize.x && data.depth.size.y + 1 >= outputSize.y;
	frame.resized = tweaks.halfInputs && HalfUsable(depth, mvecs, data) &&
		CaptureInputs(cmdList, depth, mvecs, depthInverted, { (outputSize.x + 1) / 2, (outputSize.y + 1) / 2 }, frame);
	frame.quarters &= frame.resized;
	if (frame.resized)
		ran |= SpeedTest::RanLowered;

	// XeFG turns down a frame with depth and motion vectors of different sizes, like an upscaler's depth with motion vectors
	// of the output's size: both at the smaller one per axis, as far as the pass lowers the depth
	if (!frame.resized && !sameSize())
	{
		const auto d = data.depth.size, v = data.motionVectors.size;
		const xefgd_2d_t common{ (std::max)((std::min)(d.x, v.x), (d.x + 1) / 2), (std::max)((std::min)(d.y, v.y), (d.y + 1) / 2) };
		frame.resized = !InputsPass(depth).failed && InputsReadable(depth, mvecs) &&
			CaptureInputs(cmdList, depth, mvecs, depthInverted, common, frame);

		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Depth {}x{} and motion vectors {}x{}: {}", d.x, d.y, v.x, v.y, frame.resized
				? std::format("both get {}x{}", common.x, common.y) : "they can't be given the same size, XeFG doesn't take them");
	}

	// XeFG splats at the motion vectors' size where they are smaller than the output, an upscaler's as much as lowered
	// ones, and its own splat loses edges there (shaders/XeFGSplatPadded.hlsl)
	frame.padSplat = data.motionVectors.size.x < outputSize.x && data.motionVectors.size.y < outputSize.y;

	if (distorted)
	{
		Barrier(cmdList, depth, InputState, XeFGInputState);
		Barrier(cmdList, mvecs, InputState, XeFGInputState);

		// The dll's own already, nothing to copy
		if (!frame.resized)
		{
			std::swap(frame.depth, frame.distortedDepth);
			std::swap(frame.mvecs, frame.distortedMvecs);
		}
	}
	else if (!frame.resized)
	{
		captured &= Capture(device.Get(), cmdList, depth, InputState, frame.depth, true);
		captured &= Capture(device.Get(), cmdList, mvecs, InputState, frame.mvecs);
	}

	if (hudless)
		data.hudlessColor = Subrect(params, "HUDLess", hudless);

	CaptureColor(cmdList, hudless, InputState, data.hudlessColor.base, frame.hudless, frame.exactHudless, false);

	frame.centre = {};
	if (bare && captured && !Hdr16() && XeFGModels::Get(settings.model).cleanUi)
		CaptureCentre(device.Get(), cmdList, bare, Subrect(params, "HUDLess", bare), backbuffer, data.backBuffer, frame.centreBare, frame.centre);

	if (!captured)
		data.backBuffer = data.depth = data.motionVectors = data.hudlessColor = {};

	// The outputs are full size, XeFG writes its region at the back buffer's offset to keep letterboxing aligned
	std::ranges::fill(context->outputBases, data.backBuffer.base);

	GetViewMatrix(params, data.viewMatrix);
	GetProjectionMatrix(params, depthInverted, (float)settings.width / (float)settings.height,
		data.projectionMatrix);

	data.outputResolution[0] = (float)settings.width;
	data.outputResolution[1] = (float)settings.height;
	data.jitterOffset[0] = params.GetOr("DLSSG.JitterOffsetX", 0.0f);
	data.jitterOffset[1] = params.GetOr("DLSSG.JitterOffsetY", 0.0f);

	// XeFG adds the offset to a pixel's place in cells of the depth and motion vectors it is given, and lowered ones have
	// larger cells
	if (frame.resized && jitteredSize.x && jitteredSize.y)
	{
		data.jitterOffset[0] *= float(data.depth.size.x) / float(jitteredSize.x);
		data.jitterOffset[1] *= float(data.depth.size.y) / float(jitteredSize.y);
	}

	const bool cut = params.GetOr<uint32_t>("DLSSG.Reset", 0) != 0;
	const bool reset = !previous.valid || cut;
	data.resetHistory = reset;

	// XeFG needs both frames to have hudless or neither
	context->pairValid = captured && !reset && (frame.hudless != nullptr) == (previous.hudless != nullptr);
	context->failure = !captured;
	context->noPair = !captured ? "a copy of the game's frame couldn't be made" : cut ? "the game asked for a new start (DLSSG.Reset)"
		: reset ? "there is no real frame before this one" : "the game's HUDless image just came or went";
	frame.valid = captured;
}

// A generated frame of the current set is the real one again
void FrameGenerator::Repeats(std::string why, bool failed)
{
	if (!repeated.empty())
		return;

	repeated = std::move(why);
	failure = failed;
}

// For the tab. why: what the last whole set says
void FrameGenerator::Report(uint32_t frameCount, const std::string& why) const
{
	Plugin::Report({ settings.width, settings.height, frameCount, settings.uiMode != XEFGD_UI_MODE_AUTO, settings.model,
		settings.waveMatrix, context == nullptr && createFailed, Hdr16(), why });
}

FrameGenerator::InterpolateResult FrameGenerator::Interpolate(ID3D12GraphicsCommandList* cmdList, D3D12_RESOURCE_DESC outputDesc,
	uint32_t frameIndex, uint32_t frameCount, float time)
{
	if (!context || !context->pairValid)
	{
		Repeats(context ? context->noPair : createError, !context || context->failure);
		return InterpolateResult::Skipped;
	}

	outputDesc.Format = XeFGFormat();
	outputDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

	const auto uploads = context->uploads.get();
	if (uploads && frameIndex == 1)
		uploads->BeginSet();

	// A test: another time in every pair gives the XMX network new constants in every pair
	if (uploads && Plugin::options.xmxTimeTest && XeFG::SupportsTime())
		time = uploads->Sets() % 2 ? 0.45f : 0.55f;

	for (uint32_t i = 0; i < frameCount; i++)
	{
		if (!context->outputs[i])
			context->outputs[i] = CreateTexture(device.Get(), outputDesc, OutputState, L"dlssg-to-xefg output");

		if (!context->outputs[i])
		{
			Repeats("a texture for XeFG's frames couldn't be created", true);
			return InterpolateResult::Failed;
		}
	}

	auto fill = [this](const Frame& frame, xefgd_frame_t& out)
		{
			out = frame.data;
			out.backBuffer.pResource = frame.backbuffer.Get();
			out.depth.pResource = frame.depth.Get();
			out.motionVectors.pResource = frame.mvecs.Get();
			out.hudlessColor.pResource = frame.hudless.Get();
		};

	xefgd_exec_params_t params{};
	const auto &older = context->frames[context->previous], &newer = context->frames[context->current];
	fill(context->frames[context->previous], params.prev);
	fill(context->frames[context->current], params.next);

	// XeFG wants the same array for every frame of a pair
	static_assert(sizeof(ComPtr<ID3D12Resource>) == sizeof(ID3D12Resource*));
	params.ppOutputs = reinterpret_cast<ID3D12Resource* const*>(context->outputs);
	params.pOutputBases = context->outputBases;
	params.numInterpolatedFrames = (uint8_t)frameCount;
	params.uiCompositionEnabled = settings.uiMode != XEFGD_UI_MODE_AUTO;

	// Frame 1 runs the per pair work and generates its frame, the rest only generate theirs
	params.firstFrameIndex = frameIndex - 1;
	params.frameCount = 1;

	// The network port records its own kernels for the parts of XeFG's network it has, and scales the flows of the
	// default network to a chosen time
	const auto& model = XeFGModels::Get(settings.model);
	// The network's flow nets are CM kernels, or for development pass for ones
	// The time test is about the constants XeFG's own times take, which scaled flows would leave out
	const bool cmFlows = tweaks.cmFlows && XeFG::SupportsTime() &&
		(model.cm || NetworkPort::CmFlowsOnHlsl()) && !(uploads && Plugin::options.xmxTimeTest);
	const bool scaleFlows = !model.cm || cmFlows;

	// XeFG's own times above 4X (fifths and sixths) are as much outside what its flow nets place well as a chosen one,
	// computed the way XeFG does. At 3X and 4X they run at 0.5 as well, unless shareFlows is off. Wherever the
	// nets run at 0.5 the generated frames of a pair share them
	constexpr uint32_t XeFGOwnFrames = 3;
	const bool ownTimes = time <= 0.0f && frameCount <= XeFGOwnFrames;
	const bool middle = !tweaks.ownFlows && (!ownTimes || (frameCount > 1 && tweaks.shareFlows));
	const float frameTime = time > 0.0f ? time : (float)frameIndex * (1.0f / (float)(frameCount + 1));
	const float flowTime = middle ? frameTime : 0.0f;
	const bool padSplat = tweaks.paddedSplat && context->frames[context->current].padSplat;

	// Model 17's blend is the dll's too. XeFG's debug lines and the game's own UI are only in XeFG's
	NetworkPort::CmBlend cmBlend;
	if (frameIndex == 1)
		context->cmBlend = model.cm && tweaks.sharpBlend && tweaks.cmSharpBlend && settings.uiMode == XEFGD_UI_MODE_AUTO &&
			!Plugin::options.debugLines;
	if (context->cmBlend)
	{
		const auto& base = context->outputBases[frameIndex - 1];
		cmBlend = { device.Get(), &context->cmViews, settings.width, settings.height, { base.x, base.y }, tweaks.motionMap };
	}

	// At 2X the only frame is the middle one, as XeFG runs it
	const bool cmScaled = cmFlows && (frameCount > 1 || frameTime != 0.5f);
	if (cmScaled || cmBlend.device)
	{
		// At 0.5 whatever shareFlows says, which then only decides whether they're shared: XeFG writes the constant
		// buffers these nets have their time in on the command list, whenever it changes. So it doesn't, not even with
		// the count
		if (const float netTime = NetworkPort::BeginCm(cmdList, frameTime,
			{ cmScaled && frameCount > 1 && middle ? context.get() : nullptr, frameIndex == 1 }, padSplat, cmScaled, cmBlend);
			netTime > 0.0f)
			time = netTime;
	}
	else
	{
		// Both real frames' have to be alike
		NetworkPort::Centre centre;
		if (older.centre.side && older.centre.side == newer.centre.side && older.centre.format == newer.centre.format)
		{
			centre = newer.centre;
			centre.older = older.centreBare.Get();
			centre.newer = newer.centreBare.Get();
		}

		NetworkPort::Begin(cmdList, tweaks.kernels ? settings.waveMatrix : WaveMatrix::Path::None, scaleFlows ? flowTime : 0.0f,
			{ scaleFlows && tweaks.share && frameCount > 1 ? context.get() : nullptr, frameIndex == 1 }, padSplat,
			!model.cm && tweaks.sharpBlend, tweaks.motionMap, newer.quarters, tweaks.ownFlows,
			{ model.cleanUi && tweaks.cleanUi && Plugin::options.uiInterpolation && Plugin::options.cleanUiStrength > 0, frameIndex == 1,
				uint32_t(Plugin::options.cleanUiStrength), Plugin::options.cleanUiOverlay, centre },
			tweaks.choice);
	}

	const auto result = [&]
		{
			const XmxUploads::Scope scope(uploads, cmdList);
			return XeFG::Execute(context->handle, cmdList, params, time);
		}();
	ran |= NetworkPort::End();
	Timing::Enter(cmdList, Timing::Rest);

	if (uploads && frameIndex == frameCount)
		uploads->EndSet(frameCount);

	if (result == XEFGD_RESULT_SUCCESS)
		return InterpolateResult::Interpolated;

	if (result > 0)
	{
		// Warnings, like 3 where the back buffer's region isn't the real frame's before
		Log::Counted("debug", std::format("XeFG Execute warning: {}, frame {}/{}", result, frameIndex, frameCount));
		Repeats(std::format("XeFG refused the two real frames (warning {})", result), true);
		return InterpolateResult::Skipped;
	}

	Log::ErrorCounted("XeFG Execute error: {}, frame {}/{}", result, frameIndex, frameCount);
	Repeats(std::format("XeFG Execute error {}", result), true);
	context->pairValid = false;
	return InterpolateResult::Failed;
}

void FrameGenerator::Retire(std::shared_ptr<FrameGenerator> generator, ComPtr<ID3D12Device> owner)
{
	// The generator goes first
	struct Retired
	{
		ComPtr<ID3D12Device> owner;
		std::shared_ptr<FrameGenerator> generator;
	};

	if (generator)
	{
		SpeedTest::Gone(generator.get());
		auto done = generator->progress->Reached(false);
		const bool tracked = generator->progress->Tracks();
		DeferredDestroy::Add(std::make_shared<Retired>(std::move(owner), std::move(generator)), std::move(done), tracked);
	}
}

NGXResult FrameGenerator::Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
	ID3D12GraphicsCommandList* captureList, bool cooperative)
{
	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);
	auto outputReal = params.GetOr<ID3D12Resource*>("DLSSG.OutputReal", nullptr);

	// FrameInterpolation.InterpolationTime in (0, 1) places the generated frame instead of
	// MultiFrameIndex / (MultiFrameCount + 1), like DLSS Enabler. 0 or nothing is the default without a word
	float time = params.GetOr("FrameInterpolation.InterpolationTime", 0.0f);
	static bool loggedTime = false;
	static bool loggedOutside = false;

	if (time > 0.0f && time < 1.0f && XeFG::SupportsTime())
	{
		if (!std::exchange(loggedTime, true))
			Log::Info("FrameInterpolation.InterpolationTime override active (first value {})", time);
	}
	else
	{
		if (time != 0.0f && !std::exchange(loggedOutside, true))
		{
			Log::Warn("FrameInterpolation.InterpolationTime = {} {}, using the default MultiFrameIndex / "
				"(MultiFrameCount + 1)", time, XeFG::SupportsTime() ? "is outside (0;1)" : "isn't supported");
		}

		time = 0.0f;
	}

	// The set's later evaluations go by what its first one decided, whichever way that ended
	const bool first = params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1) <= 1;
	std::string lastRepeated;
	if (first)
	{
		lastRepeated = std::exchange(repeated, {});
		failure = false;
		copiesOnly = false;
		notCaptured = "the back buffer or the output is missing";
	}

	if (!backbuffer || !output)
	{
		Log::ErrorCounted("Missing backbuffer or output");
		Report(0, "the game gives no back buffer or no output");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	Diagnostics::DeviceRemoved(device.Get());

	if (first)
	{
		Timing::RealFrame();
		tweaks = SpeedTest::BeginSet(this, device.Get(), Timing::CurrentFrame());
		ran = generated = timed = 0;
	}

	// What reads the game's resources at a set's first evaluation goes to the capture list where there is one. It runs
	// right before cmdList with the resources in the same states, so anything recorded there could be in cmdList too.
	// It may hold the caller's own commands already, with any state set: what's recorded there sets all it uses, like
	// it does in cmdList
	ID3D12GraphicsCommandList* const captureTo = first && captureList ? captureList : cmdList;

	// After everything recorded into cmdList, whichever way out: what this evaluation retires may go once the GPU got there
	struct Progressed
	{
		FrameGenerator& generator;
		ID3D12GraphicsCommandList* list;
		~Progressed()
		{
			DeferredDestroy::currentDone = nullptr;
			DeferredDestroy::currentTracked = false;
			generator.progress->Record(generator.device.Get(), list);
		}
	} progressed{ *this, cmdList };
	DeferredDestroy::currentDone = progress->Reached(true);
	DeferredDestroy::currentTracked = progress->Tracks();

	// After a test the variant that only it ran goes, unless that's what stands in for one that couldn't be created
	if (first && !SpeedTest::Running())
		for (size_t i = tweaks.choice.newPasses ? 0 : 1; i < std::size(halfPasses); i += 2)
			if (halfPasses[i].pipeline && !halfPasses[i ^ 1].failed)
				DeferredDestroy::Add(std::make_shared<Pass>(std::exchange(halfPasses[i], Pass{ halfPasses[i].sets })));

	// Everything recorded from here on, whichever way out
	struct Timed
	{
		GpuTimer& timer;
		ID3D12GraphicsCommandList* list;
		uint32_t slot;
		~Timed() { timer.End(list, slot); }
	} evaluation{ timer, cmdList, timer.Begin(device.Get(), cmdList, true, tweaks.split) };
	timed += evaluation.slot != GpuTimer::None;

	// Where the real frame is read from: the game's back buffer, or for a cooperative caller once the set's first
	// evaluation copied it, the dll's copy. The same bits (a CopyResource, at most into the UNORM twin of an sRGB
	// format, which copies take as the same format; of 16-bit HDR the exact copy, not XeFG's), and the game may be
	// writing its own already
	const auto realSource = [&]() -> std::pair<ID3D12Resource*, D3D12_RESOURCE_STATES>
		{
			if (copiesOnly)
			{
				const auto& frame = context->frames[context->current];
				return { Hdr16() ? frame.exactBackbuffer.Get() : frame.backbuffer.Get(), XeFGInputState };
			}

			return { backbuffer, BackbufferState };
		};

	const auto writeReal = [&](ID3D12GraphicsCommandList* list)
		{
			const auto [source, sourceState] = realSource();
			Copy(list, outputReal, OutputState, source, sourceState);
		};

	const bool interpolation = params.GetOr<uint32_t>("DLSSG.EnableInterp", 1) != 0;
	const bool inputs = params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr) &&
		params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);

	// The real output. With a capture list it's written after the capture, from the dll's copy, into the evaluation's
	// own list: a write to one of the set's outputs, which OptiScaler allows after the capture, and the game doesn't
	// wait for it. Without one (or a capture), first thing from the back buffer into cmdList as always: nothing is
	// captured then, and on D3D12OnVk the back buffer is given back to vkd3d-proton at the end of the list it was
	// borrowed in (Exports.cpp restores cmdList's)
	const bool realAfterCapture = outputReal && captureTo != cmdList && interpolation && inputs;

	if (outputReal && !realAfterCapture)
		writeReal(cmdList);

	// A real frame that isn't captured: the next one that is has no pair with the one from before it
	if (context && first && (!interpolation || !inputs))
		context->frames[context->current].valid = false;

	if (!interpolation)
	{
		if (context)
			context->pairValid = false;

		if (first)
			notCaptured = "interpolation is off (DLSSG.EnableInterp 0)";

		return NGX_SUCCESS;
	}

	if (!inputs)
	{
		if (first)
			notCaptured = "depth or motion vectors are missing";

		Log::ErrorCounted("Missing depth or motion vectors");
		Report(0, "the game gives no depth or motion vectors");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	// 1 based index of the generated frame and the number of generated frames between two real frames
	const uint32_t frameCount = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1), 1u, MaxFrames);
	const uint32_t frameIndex = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1), 1u, frameCount);

	// A later index past MultiFrameCount clamps to 1 and captures again as always, except where the caller was told that
	// nothing after the set's first evaluation reads the game's resources
	if (frameIndex == 1 && (first || !copiesOnly))
	{
		// The capture list by itself: it may run on another queue, a while before cmdList
		const uint32_t captureSlot = captureTo != cmdList ? timer.Begin(device.Get(), captureTo, false) : GpuTimer::None;
		CaptureRealFrame(captureTo, params, captureTo != cmdList, cooperative);
		timer.End(captureTo, captureSlot);
		timed += captureSlot != GpuTimer::None;

		// D3D12OnVk: the game's images the capture borrowed go back to vkd3d-proton's layouts at the end of the capture
		// list, so that nothing after it touches them, before anything is recorded into cmdList
		if (captureTo != cmdList && D3D12OnVk::IsDevice(device.Get()))
			D3D12OnVk::RestoreLayouts(captureTo);

		// From here on, and in the set's later evaluations, XeFG reads only the copies, and the back buffer is read
		// from the dll's copy where there is one. Without a context (a failed creation) or with a failed copy, the back
		// buffer itself is shown, read where it's needed as always
		const bool copied = context && context->frames[context->current].valid;
		copiesOnly = cooperative && copied;
		notCaptured = copied ? nullptr
			: context ? "a copy of the game's resources failed" : "XeFG has no context";

		Report(frameCount, lastRepeated);
		SpeedTest::Captured(this, { device.Get(), context.get(), settings.width, settings.height, frameCount, settings.model,
			settings.waveMatrix, Hdr16(), context ? context->uploads.get() : nullptr });

		if (realAfterCapture)
			writeReal(cmdList);
	}

	const auto result = Interpolate(cmdList, output->GetDesc(), frameIndex, frameCount, time);
	const auto [real, realState] = realSource();
	bool shown = result == InterpolateResult::Interpolated;
	if (shown && !WriteOutput(cmdList, output, context->outputs[frameIndex - 1].Get(), real, realState))
	{
		Repeats("a texture for the game's 16-bit output couldn't be created", true);
		shown = false;
	}

	// Without a usable pair (first frame, reset) the real frame is shown again, that's not an error
	if (shown)
		generated++;
	else
		Copy(cmdList, output, OutputState, real, realState);

	if (frameIndex == frameCount)
	{
		Report(frameCount, repeated);
		SpeedTest::EndSet(this, generated == frameCount, failure ? repeated : "", ran, timed);
	}

	return result == InterpolateResult::Failed ? NGX_FAIL : NGX_SUCCESS;
}
