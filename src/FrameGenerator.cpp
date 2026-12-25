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
#include "XeFGModel16.h"
#include "XeFGModels.h"
#include "shaders/HalfInputs.h"
#include "shaders/HdrConvert.h"
#include "shaders/UiBare.h"

#include <DirectXMath.h>

#include <cmath>
#include <mutex>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

using namespace DirectX;

// States of the DLSSG resources when EvaluateFeature is called (same as dlssg-to-fsr3 assumes)
constexpr auto BackbufferState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto InputState = D3D12_RESOURCE_STATE_COPY_DEST; // depth, mvecs, hudless
constexpr auto OutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// What XeFG wants for its inputs, our copies always rest in this state
constexpr auto XeFGInputState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// XeFG's model override is one for the process, and the model tables XeFGModel16 adds to are read while a context is
// created: one creation at a time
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
	case XEFGD_LOGGING_LEVEL_ERROR:
		Log::Error("XeFG: {}", message);
		break;
	case XEFGD_LOGGING_LEVEL_WARNING:
		Log::Warn("XeFG: {}", message);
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
		Log::Error("CreateCommittedResource error: {:X} ({}x{}, format: {}, flags: {:X}, mips: {}, array: {}, samples: {})",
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

// The UNORM twin of an 8-bit sRGB format. XeFG reads its inputs through views of their own format: an sRGB copy would
// give it linear values, which it writes to its UNORM outputs as they are, darkening the generated frames
static DXGI_FORMAT StoredFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		return DXGI_FORMAT_R8G8B8A8_UNORM;
	case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
		return DXGI_FORMAT_B8G8R8A8_UNORM;
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
		return DXGI_FORMAT_B8G8R8X8_UNORM;
	default:
		return format;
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

// Whether CaptureInputs' pass can read this depth and these motion vectors: plain 2D textures of formats with a view
// ponytail: on Vulkan the game's images are taken to allow sampling, a Vulkan image can't be asked for its usage
static bool InputsReadable(ID3D12Resource* depth, ID3D12Resource* mvecs)
{
	const auto depthDesc = depth->GetDesc(), vectorDesc = mvecs->GetDesc();
	const auto readable = [](const D3D12_RESOURCE_DESC& desc)
		{
			return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 &&
				!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
		};

	return readable(depthDesc) && readable(vectorDesc) && DepthViewFormat(depthDesc.Format) != DXGI_FORMAT_UNKNOWN &&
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
	return depth->GetDesc().Format == DXGI_FORMAT_R32_UINT ? halfUintPass : halfPass;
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
// write and textures of the same size (shaders/HdrConvert.hlsl). base: the frame's top left in both. alpha: the HDR10
// colors keep the source's, otherwise it's 1. Both are back in their states afterwards
void FrameGenerator::ConvertHdr(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target,
	D3D12_RESOURCE_STATES targetState, ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, bool toPq,
	bool alpha)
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

	const uint32_t constants[5] = { (uint32_t)targetDesc.Width, targetDesc.Height, base.x, base.y, toPq ? 1u + alpha : 0u };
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
// (keepExact) or a shader can't read the game's. alpha: they keep the alpha too, which a plain copy always does.
// On Vulkan the HUDless image is taken to allow sampling, like depth and motion vectors (HalfUsable)
bool FrameGenerator::CaptureColor(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& exact,
	bool keepExact, bool alpha)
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

	ConvertHdr(cmdList, copy.Get(), XeFGInputState, source, sourceState, base, true, alpha);
	return true;
}

// A buffer that starts zeroed: one the dll's passes write, or one the CPU reads their results from
static ComPtr<ID3D12Resource> CreateBuffer(ID3D12Device* device, uint64_t size, bool readback)
{
	const D3D12_HEAP_PROPERTIES heap{ readback ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_DEFAULT };
	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_ROW_MAJOR, readback ? D3D12_RESOURCE_FLAG_NONE : D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
	ComPtr<ID3D12Resource> buffer;

	if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
		readback ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buffer))))
		return nullptr;

	buffer->SetName(L"dlssg-to-xefg UI by alpha");
	return buffer;
}

// The back buffer's alpha where there's no interface, by what UiBare.hlsl's COUNT counted: the one most of the frame has,
// if some of the rest has more. The counts only grow, so what the frames since the last look added is the difference
void FrameGenerator::ReadAlpha()
{
	auto& a = uiAlpha;
	uint32_t added[256], total = 0, most = 0;

	for (uint32_t i = 0; i < 256; i++)
	{
		const uint32_t count = a.counted[i];
		added[i] = count - a.seen[i];
		a.seen[i] = count;
		total += added[i];

		if (added[i] > added[most])
			most = i;
	}

	// The GPU hasn't counted a frame since
	if (!total)
		return;

	uint32_t above = 0;
	for (uint32_t i = most + 1; i < 256; i++)
		above += added[i];

	// An alpha of the scene's brightness, or one that is the same everywhere, tells nothing. Twice in a row: the GPU may
	// be writing the counts while they're read
	const int32_t found = uint64_t(added[most]) * 10 >= uint64_t(total) * 3 && uint64_t(above) * 2000 >= total ? int32_t(most) : -1;
	a.agreed = found == a.found ? a.agreed + 1 : 1;
	a.found = found;

	if (a.agreed < 2 || found == a.base)
		return;

	a.base = found;
	a.fresh = true;
	Plugin::uiAlpha = found;

	static uint32_t logged = 0;
	if (logged++ < 8)
	{
		if (found < 0)
			Log::Info("Cleaner UI: the game gives no HUDless image, and the back buffer's alpha doesn't tell where the UI is");
		else
			Log::Info("Cleaner UI: the game gives no HUDless image, the UI is found by the back buffer's alpha ({} of 255 "
				"where there's none, more on {:.1f}% of the frame)", found, 100.0 * above / total);
	}
}

// Cleaner UI's image without interface for a frame of a game that gives none: frame.bare, made of the frame's copy, its
// motion vectors and the previous frame's image (shaders/UiBare.hlsl). history: that one is of use. False where the back
// buffer's alpha doesn't tell the interface, or isn't known to yet. rendered: the size the game renders the scene at
bool FrameGenerator::MakeBare(ID3D12GraphicsCommandList* cmdList, Frame& frame, const Frame& previous, bool history,
	const uint32_t rendered[2])
{
	if (barePass.failed || countPass.failed)
		return false;

	if (!barePass.pipeline)
	{
		HRESULT hr = CreatePass(countPass, { UiBareCount, sizeof(UiBareCount) }, 1);
		if (SUCCEEDED(hr))
			hr = CreatePass(barePass, { UiBare, sizeof(UiBare) }, 5);

		if (FAILED(hr))
		{
			barePass.failed = countPass.failed = true;
			Log::Warn("Cleaner UI: the passes that find the UI by the back buffer's alpha couldn't be created ({:X})", (uint32_t)hr);
			return false;
		}
	}

	const DXGI_FORMAT vectorFormat = VectorViewFormat(frame.mvecs->GetDesc().Format);
	const auto& vectors = frame.data.motionVectors;
	if (vectorFormat == DXGI_FORMAT_UNKNOWN || !vectors.size.x || !vectors.size.y)
		return false;

	auto& a = uiAlpha;
	const uint32_t width = settings.width, height = settings.height;

	if (!a.counted || a.width != width || a.height != height)
	{
		// The old ones can still be in use by the GPU
		for (auto buffer : { &a.counts, &a.countsRead, &a.scores })
			if (*buffer)
				DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(*buffer)));

		a = {};
		a.counts = CreateBuffer(device.Get(), 256 * 4, false);
		a.countsRead = CreateBuffer(device.Get(), 256 * 4, true);
		// UiBare.hlsl's, two words a cell
		a.scores = CreateBuffer(device.Get(), uint64_t((width + 7) / 8) * ((height + 7) / 8) * 2 * 4, false);
		void* mapped = nullptr;

		if (!a.counts || !a.countsRead || !a.scores || FAILED(a.countsRead->Map(0, nullptr, &mapped)))
		{
			barePass.failed = true;
			Log::Warn("Cleaner UI: no buffers to find the UI by the back buffer's alpha");
			return false;
		}

		a.counted = static_cast<const volatile uint32_t*>(mapped);
		a.width = width, a.height = height;
		Plugin::uiAlpha = -1;
	}

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
	D3D12_GPU_DESCRIPTOR_HANDLE gpu{};

	const auto begin = [&](Pass& pass, uint32_t views)
		{
			const uint32_t first = (pass.next++ % pass.sets) * views;
			cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
			gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
			cpu.ptr += size_t(first) * increment;
			gpu.ptr += uint64_t(first) * increment;

			ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };
			cmdList->SetDescriptorHeaps(1, heaps);
			cmdList->SetComputeRootSignature(pass.rootSignature.Get());
			cmdList->SetPipelineState(pass.pipeline.Get());
			cmdList->SetComputeRootDescriptorTable(1, gpu);
		};
	const auto read = [&](ID3D12Resource* texture, DXGI_FORMAT format)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC desc{ format, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			desc.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(texture, &desc, cpu);
			cpu.ptr += increment;
		};

	const DXGI_FORMAT colorFormat = TypedFormat(frame.backbuffer->GetDesc().Format);
	const uint32_t size[2] = { width, height };

	// Every frame's alphas are counted, also while they don't tell
	begin(countPass, 1);
	read(frame.backbuffer.Get(), colorFormat);
	cmdList->SetComputeRoot32BitConstants(0, 2, size, 0);
	cmdList->SetComputeRootUnorderedAccessView(2, a.counts->GetGPUVirtualAddress());
	cmdList->Dispatch(((width + 3) / 4 + 7) / 8, ((height + 3) / 4 + 7) / 8, 1);
	Barrier(cmdList, a.counts.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
	cmdList->CopyBufferRegion(a.countsRead.Get(), 0, a.counts.Get(), 0, 256 * 4);
	Barrier(cmdList, a.counts.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

	ReadAlpha();
	if (a.base < 0)
		return false;

	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, XeFGFormat(), { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), frame.bare, desc))
		return false;

	// An image made with another alpha has other things for interface
	history = history && !std::exchange(a.fresh, false) && previous.backbuffer && previous.bare;

	struct
	{
		uint32_t size[2], vectorBase[2], vectorSize[2];
		float vectorScale[2];
		uint32_t rendered[2]; // here: a pair doesn't go across 16 bytes in HLSL
		float base;
		uint32_t history, frame;
	} const constants{ { width, height }, { vectors.base.x, vectors.base.y }, { vectors.size.x, vectors.size.y },
		{ frame.data.motionVectorScale[0] * float(width) / float(vectors.size.x),
		  frame.data.motionVectorScale[1] * float(height) / float(vectors.size.y) }, { rendered[0], rendered[1] },
		float(a.base) / 255.0f, history, ++a.frame };

	begin(barePass, 5);
	read(frame.backbuffer.Get(), colorFormat);
	read(history ? previous.backbuffer.Get() : frame.backbuffer.Get(), colorFormat);
	read(history ? previous.bare.Get() : frame.backbuffer.Get(), history ? desc.Format : colorFormat);
	read(frame.mvecs.Get(), vectorFormat);
	const D3D12_UNORDERED_ACCESS_VIEW_DESC written{ desc.Format, D3D12_UAV_DIMENSION_TEXTURE2D };
	device->CreateUnorderedAccessView(frame.bare.Get(), nullptr, &written, cpu);

	Barrier(cmdList, frame.bare.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetComputeRoot32BitConstants(0, sizeof(constants) / 4, &constants, 0);
	cmdList->SetComputeRootUnorderedAccessView(2, a.scores->GetGPUVirtualAddress());
	cmdList->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
	Barrier(cmdList, frame.bare.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);
	return true;
}

// A generated frame of XeFG's into the game's output, false when a texture it takes can't be created
bool FrameGenerator::WriteOutput(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output, ID3D12Resource* generated)
{
	if (!Hdr16())
	{
		Copy(cmdList, output, OutputState, generated, OutputState);
		return true;
	}

	auto desc = output->GetDesc();
	if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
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
	Copy(cmdList, output, OutputState, context->converted.Get(), OutputState);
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
	const D3D12_SHADER_BYTECODE shader = &pass == &halfUintPass ? D3D12_SHADER_BYTECODE{ HalfInputsUint, sizeof(HalfInputsUint) }
		: D3D12_SHADER_BYTECODE{ HalfInputs, sizeof(HalfInputs) };
	const auto depthSize = data.depth.size, vectorSize = data.motionVectors.size;
	const DXGI_FORMAT depthFormat = DepthViewFormat(depth->GetDesc().Format);
	const DXGI_FORMAT vectorFormat = VectorViewFormat(mvecs->GetDesc().Format);

	if (!pass.pipeline)
	{
		if (HRESULT hr = CreatePass(pass, shader, 4); FAILED(hr))
		{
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

	view(depth, depthFormat, false);
	view(mvecs, vectorFormat, false);
	view(frame.depth.Get(), DXGI_FORMAT_R32_FLOAT, true);
	view(frame.mvecs.Get(), DXGI_FORMAT_R16G16_FLOAT, true);

	const uint32_t constants[11] = { data.depth.base.x, data.depth.base.y, data.motionVectors.base.x,
		data.motionVectors.base.y, depthSize.x, depthSize.y, vectorSize.x, vectorSize.y, size.x, size.y, depthInverted };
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

// Pixels of the progress bar's filled and empty parts in a format, false for the ones it isn't drawn in. The grays
// are the same in any channel order
static bool BarPixels(DXGI_FORMAT format, uint32_t& size, uint64_t& filled, uint64_t& empty)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
		size = 4, filled = 0xFFEBEBEB, empty = 0xFF282828;
		return true;
	case DXGI_FORMAT_R10G10B10A2_UNORM:
		size = 4, filled = 3u << 30 | 0x300u << 20 | 0x300u << 10 | 0x300u, empty = 3u << 30 | 0xC0u << 20 | 0xC0u << 10 | 0xC0u;
		return true;
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
		// Halves: 0.9, 0.15, alpha 1
		size = 8, filled = 0x3C00ull << 48 | 0x3B33ull << 32 | 0x3B33ull << 16 | 0x3B33, empty = 0x3C00ull << 48 | 0x30CDull << 32 | 0x30CDull << 16 | 0x30CD;
		return true;
	default:
		return false;
	}
}

// A strip at the bottom left of target, a fifth of its width, done / total of it filled. It's copied from a small texture
// that has both parts: copies work on any output format and state the outputs are in
void FrameGenerator::DrawProgressBar(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, uint32_t done, uint32_t total)
{
	const auto desc = target->GetDesc();
	uint32_t pixelSize;
	uint64_t filled, empty;
	if (!total || !BarPixels(desc.Format, pixelSize, filled, empty))
		return;

	const uint32_t thickness = std::max(4u, desc.Height / 180), width = std::max(16u, uint32_t(desc.Width / 5));
	const uint32_t margin = thickness * 2;
	if (width + margin > desc.Width || 2 * thickness + margin > desc.Height)
		return;

	if (!bar.strip || bar.format != desc.Format || bar.width != width || bar.thickness != thickness)
	{
		if (bar.strip)
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(bar.strip)));

		D3D12_RESOURCE_DESC stripDesc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, 2 * thickness, 1, 1, desc.Format, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE };
		auto strip = CreateTexture(device.Get(), stripDesc, D3D12_RESOURCE_STATE_COPY_DEST, L"dlssg-to-xefg progress bar");
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
		UINT64 bytes = 0;
		device->GetCopyableFootprints(&stripDesc, 0, 1, 0, &footprint, nullptr, nullptr, &bytes);

		ComPtr<ID3D12Resource> upload;
		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_UPLOAD };
		D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
		uint8_t* data = nullptr;
		if (!strip || FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bufferDesc,
			D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload))) || FAILED(upload->Map(0, nullptr, (void**)&data)))
			return;

		for (uint32_t y = 0; y < 2 * thickness; y++)
			for (uint32_t x = 0; x < width; x++)
				memcpy(data + footprint.Footprint.RowPitch * y + x * pixelSize, y < thickness ? &filled : &empty, pixelSize);
		upload->Unmap(0, nullptr);

		D3D12_TEXTURE_COPY_LOCATION destination{ strip.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		D3D12_TEXTURE_COPY_LOCATION source{ upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		source.PlacedFootprint = footprint;
		cmdList->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
		Barrier(cmdList, strip.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(upload)));

		bar = { std::move(strip), desc.Format, width, thickness };
	}

	const uint32_t filledWidth = uint32_t(uint64_t(width) * std::min(done, total) / total);
	const uint32_t x = margin, y = uint32_t(desc.Height) - margin - thickness;
	D3D12_TEXTURE_COPY_LOCATION destination{ target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	D3D12_TEXTURE_COPY_LOCATION source{ bar.strip.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	Barrier(cmdList, target, OutputState, D3D12_RESOURCE_STATE_COPY_DEST);

	if (filledWidth)
	{
		D3D12_BOX box{ 0, 0, 0, filledWidth, thickness, 1 };
		cmdList->CopyTextureRegion(&destination, x, y, 0, &source, &box);
	}

	if (filledWidth < width)
	{
		D3D12_BOX box{ filledWidth, thickness, 0, width, 2 * thickness, 1 };
		cmdList->CopyTextureRegion(&destination, x + filledWidth, y, 0, &source, &box);
	}

	Barrier(cmdList, target, D3D12_RESOURCE_STATE_COPY_DEST, OutputState);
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

	fov = (float)(2.0 * std::atan(1.0 / b));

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

	if (cameraNear <= 0.0f || cameraFar < 0.0f || fov <= 0.0f || aspectRatio <= 0.0f)
		return;

	const bool infinite = cameraFar == 0.0f;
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

// XeFG's own check: whether it would run its CM kernels, models 15 and 17, on device
static bool RunsCm(ID3D12Device* device)
{
	// They need Intel's D3D12 driver extension, which Vulkan doesn't have
	if (D3D12OnVk::IsDevice(device))
		return false;

	static const bool runs = [device]
		{
			// The probe goes by the adapter's vendor before it looks for Intel's extension
			RealVendor::Scope realVendor(device);
			std::scoped_lock lock(creation);
			const bool supported = XeFG::AutoModel(device) == XeFGModels::Cm;
			Log::Info("Models 15 and 17 (Intel's CM kernels) supported: {}", supported);
			return supported;
		}();
	return runs;
}

// The tab's choice as far as it can run here. Auto: 17 where XeFG runs CM kernels, whatever the count, so changing it
// keeps the context. Else 18, only on Intel GPUs without XMX the multi frame network by XeFG's own rule above one
// generated frame
int32_t FrameGenerator::PickModel(uint32_t frameCount)
{
	const bool cm = RunsCm(device.Get());
	const bool model16 = XeFGModel16::Available() && XeFGModel16::HasShaders();

	if (!autoMultiFrame)
	{
		const uint32_t gpu = RealVendor::PciIds(device.Get());
		const bool intel = gpu >> 16 == RealVendor::Intel;
		const bool xmx = intel && HasXmx(gpu & 0xFFFF, cm);
		autoMultiFrame = intel && !xmx;
		Plugin::intel = intel;
		Plugin::hasXmx = xmx;
	}

	Plugin::cmModels = cm;
	Plugin::model16 = model16;

	const int32_t option = Plugin::options.model;
	const bool changed = std::exchange(pickedModel, option) != option;

	// Everyone else doesn't miss it
	if (!model16 && (*autoMultiFrame || option == XeFGModels::HlslMultiFrame))
	{
		static const bool logged = (Log::Info("Model 16 isn't available: it needs igxess_fg.dll of Intel's driver 101.8531 or "
			"101.8626 next to this dll, and a known libxess_fg.dll"), true);
		(void)logged;
	}

	const bool automatic = option == 0 || XeFGModels::Get(option).cm;

	if (cm && option == XeFGModels::CmMultiFrame && !Plugin::ModelFailed(option))
		return option;

	if (cm && automatic && !Plugin::ModelFailed(XeFGModels::Cm))
		return XeFGModels::Cm;

	if (!model16)
		return XeFGModels::Hlsl;

	int32_t model = option;

	if (automatic)
	{
		// Changing the network takes a new context, a visible hitch: Auto only does once the count asked for the other one
		// in this many real frames in a row, so a count that keeps changing between 1 and 2 stays with what it has
		constexpr uint32_t AutoAfter = 120;
		model = *autoMultiFrame && frameCount > 1 ? XeFGModels::HlslMultiFrame : XeFGModels::Hlsl;

		if (*autoMultiFrame && !changed && context && settings.model != model && !XeFGModels::Get(settings.model).cm &&
			++otherNetwork < AutoAfter)
			model = settings.model;
		else
			otherNetwork = 0;
	}

	if (model != XeFGModels::HlslMultiFrame)
		return XeFGModels::Hlsl;

	std::scoped_lock lock(creation);
	return XeFGModel16::Prepare() ? XeFGModels::HlslMultiFrame : XeFGModels::Hlsl;
}

// int8 wave matrices only run the default network: on native D3D12 AMD's intrinsics or LinAlg, on Vulkan the network
// port's cooperative matrix kernels; or on both the port's int8 dot product kernels, ahead of those where the device
// prefers them, or its CUDA kernels.
// Auto on an NVIDIA GPU, on either API: the CUDA kernels where they run and haven't failed, else LinAlg where the
// driver has it, else XeFG's own shaders. Only DLSSG_TO_XEFG_DOT=1 puts the dot products ahead of them, as on any GPU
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
		Plugin::linAlg = Xmx::Unsupported;
		Plugin::cuda = cuda ? Xmx::Supported : Xmx::Unsupported;
		switch (picked)
		{
		case Plugin::WaveMatrices::Auto:
			return dot == D3D12OnVk::DotProducts::Preferred ? DotProduct : cuda && !NetworkPort::CudaFailed(device) ? Cuda
				: cooperative && !nvidia ? CooperativeMatrix : None;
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
	Plugin::linAlg = support.linAlg ? Xmx::Supported : Xmx::Unsupported;
	Plugin::dotProducts = dots != D3D12OnVk::DotProducts::None ? Xmx::Supported : Xmx::Unsupported;
	// On vkd3d-proton also where its Vulkan device runs them: picking them moves XeFG there (Exports.cpp)
	Plugin::cuda = support.cuda || Plugin::vkd3dCuda ? Xmx::Supported : Xmx::Unsupported;

	switch (picked)
	{
	case Plugin::WaveMatrices::Auto:
		// The dot products are only preferred on RDNA2, unless DLSSG_TO_XEFG_DOT=1 says so, and the intrinsics are
		// AMD's: an NVIDIA GPU gets its CUDA kernels, then LinAlg
		return dots == D3D12OnVk::DotProducts::Preferred ? DotProduct : support.cuda && !NetworkPort::CudaFailed(device) ? Cuda
			: support.amdIntrinsics ? AmdIntrinsics : support.linAlg ? LinAlg : None;
	case Plugin::WaveMatrices::Cuda:
		return support.cuda ? Cuda : None;
	case Plugin::WaveMatrices::AmdIntrinsics:
		return support.amdIntrinsics ? AmdIntrinsics : None;
	case Plugin::WaveMatrices::LinAlg:
		return support.linAlg ? LinAlg : None;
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
			Log::Error("16-bit HDR: the pass that converts it for XeFG couldn't be created ({:X})", (uint32_t)hr);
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
		Log::Error("XeFG CreateContext error: {}", result);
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

	// Of the CM networks only the HLSL passes come by the hooks
	if (XeFGModels::Get(settings.model).cm)
		WaveMatrix::HookPipelines(device.Get());

	// Init creates the network's pipelines. Model 16's stay XeFG's own, whatever it shares with the others
	std::optional<WaveMatrix::Scope> ownPipelines;
	if (settings.model != XeFGModels::HlslMultiFrame)
		ownPipelines.emplace();

	if (auto result = XeFG::Init(newContext->handle, initParams); result != XEFGD_RESULT_SUCCESS)
	{
		Log::Error("XeFG Init error: {}", result);
		return false;
	}

	context = std::move(newContext);
	return true;
}

// besideLastSet: cmdList is a capture list that may run on the GPU beside the last set's evaluations. cooperative: the
// set's later evaluations read the real frame from the dll's copy
void FrameGenerator::CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
	uint32_t frameCount, bool besideLastSet, bool cooperative)
{
	static bool warnedCameraMotion = false;
	if (params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) == 0 && !std::exchange(warnedCameraMotion, true))
		Log::Warn("DLSSG.CameraMotionIncluded is 0, the camera's motion is missing from the motion vectors");

	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto hudless = params.GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr);
	Plugin::hudlessProvided = hudless != nullptr;

	// XeFG doesn't get it while it interpolates the UI, but Cleaner UI finds the UI by it
	const bool cleanUi = Plugin::options.uiInterpolation && Plugin::options.cleanUi && Plugin::options.sharpBlend;
	const auto bare = cleanUi && hudless != backbuffer ? hudless : nullptr;
	// Where the game gives none, it's made of the back buffer and its alpha (MakeBare)
	const bool makeBare = cleanUi && !bare && Plugin::options.uiByAlpha;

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
	wanted.model = PickModel(frameCount);
	wanted.waveMatrix = PickWaveMatrix(device.Get(), wanted.model);
	wanted.rdna4Shaders = Plugin::options.rdna4Shaders;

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

		// Where only the network can't start the next simpler one runs from now on: 15 needs Intel's extension like 17, and
		// 16 is put together at runtime
		std::vector<int32_t> failed;
		while (createFailed && settings.model != XeFGModels::Hlsl)
		{
			failed.push_back(settings.model);
			settings.model = settings.model == XeFGModels::CmMultiFrame && !Plugin::ModelFailed(XeFGModels::Cm) ? XeFGModels::Cm
				: XeFGModels::Hlsl;
			settings.waveMatrix = PickWaveMatrix(device.Get(), settings.model);
			createFailed = !CreateContext();
		}

		if (createFailed)
			settings = wanted;
		else
		{
			for (int32_t model : failed)
			{
				Log::Warn("Model {} couldn't start, model {} runs instead from now on", model, settings.model);
				if (model == XeFGModels::HlslMultiFrame)
					XeFGModel16::Disable();
				else
					Plugin::SetModelFailed(model);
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
		frame.exactBackbuffer, cooperative, makeBare);

	const bool inputPasses = XeFGModels::Get(settings.model).smallInputs;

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

	// The size the game renders at, before the vectors may get another
	const uint32_t rendered[2] = { data.motionVectors.size.x, data.motionVectors.size.y };
	const auto outputSize = data.backBuffer.size;
	frame.resized = inputPasses && Plugin::options.halfInputs && HalfUsable(depth, mvecs, data) &&
		CaptureInputs(cmdList, depth, mvecs, depthInverted, { (outputSize.x + 1) / 2, (outputSize.y + 1) / 2 }, frame);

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
	frame.padSplat = inputPasses && data.motionVectors.size.x < outputSize.x && data.motionVectors.size.y < outputSize.y;

	if (!frame.resized)
	{
		captured &= Capture(device.Get(), cmdList, depth, InputState, frame.depth, true);
		captured &= Capture(device.Get(), cmdList, mvecs, InputState, frame.mvecs);
	}

	if (hudless)
		data.hudlessColor = Subrect(params, "HUDLess", hudless);

	CaptureColor(cmdList, hudless, InputState, data.hudlessColor.base, frame.hudless, frame.exactHudless, false);

	// Only a whole one of the output's size, whose pixels are the shown ones'
	const bool wholeFrame = !data.backBuffer.base.x && !data.backBuffer.base.y && data.backBuffer.size.x == settings.width &&
		data.backBuffer.size.y == settings.height;
	frame.bareValid = frame.bareMade = false;
	if (bare && wholeFrame)
	{
		const auto region = Subrect(params, "HUDLess", bare);
		const auto desc = bare->GetDesc();
		if (desc.Width == settings.width && desc.Height == settings.height && !region.base.x && !region.base.y &&
			region.size.x == settings.width && region.size.y == settings.height)
			frame.bareValid = CaptureColor(cmdList, bare, InputState, {}, frame.bare, frame.exactHudless, false);
	}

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

	const bool reset = !previous.valid || params.GetOr<uint32_t>("DLSSG.Reset", 0) != 0;
	data.resetHistory = reset;

	if (makeBare && captured && wholeFrame && XeFGModels::Get(settings.model).sharpBlend)
	{
		const auto desc = frame.backbuffer->GetDesc();
		if (desc.Width == settings.width && desc.Height == settings.height)
			frame.bareValid = frame.bareMade = MakeBare(cmdList, frame, previous, !reset && previous.bareValid && previous.bareMade, rendered);
	}

	// XeFG needs both frames to have hudless or neither
	context->pairValid = captured && !reset && (frame.hudless != nullptr) == (previous.hudless != nullptr);
	frame.valid = captured;
}

FrameGenerator::InterpolateResult FrameGenerator::Interpolate(ID3D12GraphicsCommandList* cmdList, D3D12_RESOURCE_DESC outputDesc,
	uint32_t frameIndex, uint32_t frameCount, float time)
{
	if (!context || !context->pairValid)
		return InterpolateResult::Skipped;

	outputDesc.Format = XeFGFormat();
	outputDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

	const auto uploads = context->uploads.get();
	if (uploads && frameIndex == 1)
		uploads->BeginSet();

	// A test: another time in every pair gives the XMX networks new constants in every pair
	if (uploads && Plugin::options.xmxTimeTest && XeFG::SupportsTime())
		time = uploads->Sets() % 2 ? 0.45f : 0.55f;

	for (uint32_t i = 0; i < frameCount; i++)
	{
		if (!context->outputs[i])
			context->outputs[i] = CreateTexture(device.Get(), outputDesc, OutputState, L"dlssg-to-xefg output");

		if (!context->outputs[i])
			return InterpolateResult::Failed;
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
	const bool cmFlows = Plugin::options.cmFlows && XeFG::SupportsTime() && model.scaledFlows &&
		(model.cm || NetworkPort::CmFlowsOnHlsl()) && !(uploads && Plugin::options.xmxTimeTest);
	const bool scaleFlows = model.scaledFlows && (!model.cm || cmFlows);

	// XeFG's own times above 4X (fifths and sixths) are as much outside what its flow nets place well as a chosen one,
	// computed the way XeFG does. At 3X and 4X they run at 0.5 as well, unless shareFlows is off. Wherever the
	// nets run at 0.5 the generated frames of a pair share them
	constexpr uint32_t XeFGOwnFrames = 3;
	const bool ownTimes = time <= 0.0f && frameCount <= XeFGOwnFrames;
	const bool middle = !ownTimes || (frameCount > 1 && Plugin::options.shareFlows);
	const float frameTime = time > 0.0f ? time : (float)frameIndex * (1.0f / (float)(frameCount + 1));
	const float flowTime = middle ? frameTime : 0.0f;

	// At 2X the only frame is the middle one, as XeFG runs it
	if (cmFlows && (frameCount > 1 || frameTime != 0.5f))
	{
		// At 0.5 whatever shareFlows says, which then only decides whether they're shared: XeFG writes the constant
		// buffers these nets have their time in on the command list, whenever it changes. So it doesn't, not even with
		// the count
		if (const float netTime = NetworkPort::BeginCm(cmdList, frameTime,
			{ frameCount > 1 && middle ? context.get() : nullptr, frameIndex == 1 },
			context->frames[context->current].padSplat);
			netTime > 0.0f)
			time = netTime;
	}
	else
	{
		NetworkPort::Begin(cmdList, settings.waveMatrix,
			scaleFlows ? flowTime : 0.0f, { scaleFlows && frameCount > 1 ? context.get() : nullptr, frameIndex == 1 },
			context->frames[context->current].padSplat, model.sharpBlend && Plugin::options.sharpBlend,
			older.bareValid && newer.bareValid && older.bareMade == newer.bareMade
				? NetworkPort::Bare{ older.bare.Get(), newer.bare.Get(), frameIndex == 1, newer.bareMade,
					uint32_t((std::max)(uiAlpha.base, 0)) } : NetworkPort::Bare{});
	}

	const auto result = [&]
		{
			const XmxUploads::Scope scope(uploads, cmdList);
			return XeFG::Execute(context->handle, cmdList, params, time);
		}();
	NetworkPort::End();

	if (uploads && frameIndex == frameCount)
		uploads->EndSet(frameCount);

	if (result == XEFGD_RESULT_SUCCESS)
		return InterpolateResult::Interpolated;

	if (result > 0)
	{
		// Warnings, like prev and next areas differing after a dynamic resolution change
		Log::Debug("XeFG Execute warning: {}, frame {}/{}", result, frameIndex, frameCount);
		return InterpolateResult::Skipped;
	}

	Log::Error("XeFG Execute error: {}, frame {}/{}", result, frameIndex, frameCount);
	context->pairValid = false;
	return InterpolateResult::Failed;
}

void FrameGenerator::Retire(std::shared_ptr<FrameGenerator> generator)
{
	if (generator)
	{
		auto done = generator->progress->Reached(false);
		DeferredDestroy::Add(std::move(generator), std::move(done));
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
	if (first)
	{
		copiesOnly = false;
		notCaptured = "the back buffer or the output is missing";
	}

	if (!backbuffer || !output)
	{
		Log::Error("Missing backbuffer or output");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	Diagnostics::DeviceRemoved(device.Get());

	if (first)
		Timing::RealFrame();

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
			generator.progress->Record(generator.device.Get(), list);
		}
	} progressed{ *this, cmdList };
	DeferredDestroy::currentDone = progress->Reached(true);

	// Everything recorded from here on, whichever way out
	struct Timed
	{
		GpuTimer& timer;
		ID3D12GraphicsCommandList* list;
		~Timed() { timer.End(list); }
	} timed{ timer, cmdList };

	// Not from the capture list, which may run on another queue, a while before cmdList: its copies aren't counted
	timer.Begin(device.Get(), cmdList);

	// While the network port's kernels are being created: a bar in the real and the generated frames, only where the
	// game gets both, else it would blink with every other frame. Never in the back buffer
	const auto progress = NetworkPort::Progress();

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
			DrawProgressBar(list, outputReal, progress.done, progress.total);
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

		Log::Error("Missing depth or motion vectors");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	// 1 based index of the generated frame and the number of generated frames between two real frames
	const uint32_t frameCount = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1), 1u, MaxFrames);
	const uint32_t frameIndex = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1), 1u, frameCount);

	// A later index past MultiFrameCount clamps to 1 and captures again as always, except where the caller was told that
	// nothing after the set's first evaluation reads the game's resources
	if (frameIndex == 1 && (first || !copiesOnly))
	{
		CaptureRealFrame(captureTo, params, frameCount, captureTo != cmdList, cooperative);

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

		Plugin::Report({ settings.width, settings.height, frameCount,
			settings.uiMode != XEFGD_UI_MODE_AUTO, settings.model, settings.waveMatrix, context == nullptr, Hdr16() });

		if (realAfterCapture)
			writeReal(cmdList);
	}

	const auto result = Interpolate(cmdList, output->GetDesc(), frameIndex, frameCount, time);

	// Without a usable pair (first frame, reset) the real frame is shown again, that's not an error
	if (result != InterpolateResult::Interpolated ||
		!WriteOutput(cmdList, output, context->outputs[frameIndex - 1].Get()))
	{
		const auto [source, sourceState] = realSource();
		Copy(cmdList, output, OutputState, source, sourceState);
	}

	if (outputReal)
		DrawProgressBar(cmdList, output, progress.done, progress.total);

	return result == InterpolateResult::Failed ? NGX_FAIL : NGX_SUCCESS;
}
