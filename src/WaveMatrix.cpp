#include "WaveMatrix.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Util.h"
#include "Vkd3d.h"
#include "XeFG.h"
#include "shaders/XeFGConvLinAlg.h"
#include "shaders/WaveMatrixSelfTest.h"
#include "shaders/XeFGConvRdna3.h"
#include "shaders/XeFGConvWmma.h"
#ifdef WMMA_EMULATION
#include "shaders/XeFGConvRdna3Emu.h"
#endif

#include <Windows.h>
#include <intrin.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <mutex>
#include <string>

using Microsoft::WRL::ComPtr;

namespace
{
	// AMD's D3D12 driver extension, amdxc64.dll (interfaces as FidelityFX uses them)
	MIDL_INTERFACE("014937EC-9288-446F-A9AC-D75A8E3A984F")
	IAmdExtD3DFactory : public IUnknown
	{
		virtual HRESULT CreateInterface(IUnknown* outer, REFIID riid, void** object) = 0;
	};

	struct AmdExtWaveMatrixProperties
	{
		uint64_t m, n, k;
		int32_t a, b, c, result; // 3 sint8, 5 sint32
		bool saturating;
	};

	MIDL_INTERFACE("F714E11A-B54E-4E0F-ABC5-DF58B18133D1")
	IAmdExtD3DDevice8 : public IUnknown
	{
		virtual HRESULT Unused1() = 0; virtual HRESULT Unused2() = 0; virtual HRESULT Unused3() = 0;
		virtual HRESULT Unused4() = 0; virtual HRESULT Unused5() = 0; virtual HRESULT Unused6() = 0;
		virtual HRESULT Unused7() = 0; virtual HRESULT Unused8() = 0; virtual HRESULT Unused9() = 0;
		virtual HRESULT Unused10() = 0; virtual HRESULT Unused11() = 0; virtual HRESULT Unused12() = 0;
		virtual HRESULT Unused13() = 0;
		virtual HRESULT GetWaveMatrixProperties(uint64_t* count, AmdExtWaveMatrixProperties* properties) = 0;
	};

	MIDL_INTERFACE("BA019D53-CCAB-4CBD-B56A-7230ED4330AD")
	IAmdExtD3DShaderIntrinsics : public IUnknown
	{
		virtual HRESULT GetInfo(void* info) = 0;
		virtual HRESULT CheckSupport(int32_t intrinsic) = 0;
		virtual HRESULT Enable() = 0;
	};

	constexpr int32_t IntrinsicsWaveMatrix = 0x1F;
	constexpr int32_t SInt8 = 3, SInt32 = 5;

	// Shader Model 6.10 LinAlg support queries of the 1.621 Agility SDK's d3d12.h, which the Windows SDK doesn't have
	constexpr auto ShaderModel6_10 = static_cast<D3D_SHADER_MODEL>(0x6A);
	constexpr auto FeatureLinearAlgebraSupport = static_cast<D3D12_FEATURE>(77);
	constexpr auto FeatureLinearAlgebraMatrixOperationSupport = static_cast<D3D12_FEATURE>(78);
	constexpr UINT LinearAlgebraTier1_0 = 0x10;
	constexpr UINT OperationMatrixConstruction = 0, OperationWaveMatrixMultiply = 1;
	constexpr UINT TypeSInt32 = 4, TypeSInt8 = 18;
	constexpr UINT UseA = 0, UseB = 1, UseAccumulator = 2;
	constexpr UINT ScopeWave = 1;
	constexpr UINT MultiplicationSupported = 1;

	struct LinearAlgebraMatrixConstructionSupport
	{
		UINT componentType, use, scope, waveSize, threadGroupSize, m, n;
		BOOL supported;
	};

	struct LinearAlgebraWaveMatrixMultiplySupport
	{
		UINT waveSize, aType, bType, accumulatorType;
		UINT m, k, n;
		UINT supportFlags;
	};

	struct LinearAlgebraMatrixOperationSupport
	{
		UINT operationType;
		union
		{
			LinearAlgebraMatrixConstructionSupport construction;
			LinearAlgebraWaveMatrixMultiplySupport waveMultiply;
			UINT largest[9]; // D3D12_LINEAR_ALGEBRA_THREADGROUP_MATRIX_MULTIPLY_SUPPORT
		};
	};
	static_assert(sizeof(LinearAlgebraMatrixOperationSupport) == 40);

	using Path = WaveMatrix::Path;
	using AmdLayout = WaveMatrix::AmdLayout;

	// XeFG 1.3.4's 3x3 conv shaders with 224 channels (12068 bytes) and 64 channels (20832 bytes), by size and DXIL
	// container digest
	constexpr uint8_t Digest224Clamp65536[] = { 0xAB, 0x16, 0x61, 0xEE, 0x50, 0x4C, 0x0A, 0x7B, 0xBD, 0x70, 0xCC, 0x39,
		0x0E, 0x44, 0x1F, 0xBF };
	constexpr uint8_t Digest224Clamp131072[] = { 0x70, 0x59, 0xE3, 0xD1, 0xA6, 0xAB, 0xA1, 0xC4, 0xFD, 0x12, 0x1F, 0xAA,
		0x81, 0x56, 0xA1, 0x63 };
	constexpr uint8_t Digest64Clamp131072[] = { 0x97, 0x7F, 0x22, 0xB7, 0x61, 0x94, 0x40, 0xA0, 0x70, 0x5D, 0x76, 0x9A,
		0x2A, 0xB9, 0x96, 0x57 };
	constexpr uint8_t Digest64Clamp65536[] = { 0x70, 0x6A, 0xAE, 0xF8, 0x24, 0x7E, 0x4E, 0xFC, 0x33, 0x5A, 0x01, 0x1A,
		0x36, 0xFB, 0x67, 0x88 };

	// The LinAlg 64-channel layer stages everything in LDS: faster than XeFG's up to about 1080p, slower from 1440p
	// (RX 9070 XT)
	constexpr uint64_t LinAlg64MaxPixels = 1920 * 1200;

	// The dll's shaders for them, per path
	struct Replacement
	{
		Path path;
		AmdLayout layout; // of the AMD intrinsics, None: any
		size_t xefgSize;
		const uint8_t* digest;
		const uint8_t* shader;
		size_t size;
		uint64_t maxPixels; // frame pixels above which XeFG's shader is faster, 0: none
	};

	const Replacement Replacements[] = {
		{ Path::AmdIntrinsics, AmdLayout::Rdna4, 12068, Digest224Clamp65536, Conv224Clamp65536, sizeof(Conv224Clamp65536), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna4, 12068, Digest224Clamp131072, Conv224Clamp131072, sizeof(Conv224Clamp131072), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna4, 20832, Digest64Clamp131072, Conv64Clamp131072, sizeof(Conv64Clamp131072), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna4, 20832, Digest64Clamp65536, Conv64Clamp65536, sizeof(Conv64Clamp65536), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna3, 12068, Digest224Clamp65536, Rdna3Conv224Clamp65536, sizeof(Rdna3Conv224Clamp65536), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna3, 12068, Digest224Clamp131072, Rdna3Conv224Clamp131072, sizeof(Rdna3Conv224Clamp131072), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna3, 20832, Digest64Clamp131072, Rdna3Conv64Clamp131072, sizeof(Rdna3Conv64Clamp131072), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna3, 20832, Digest64Clamp65536, Rdna3Conv64Clamp65536, sizeof(Rdna3Conv64Clamp65536), 0 },
#ifdef WMMA_EMULATION
		{ Path::AmdIntrinsics, AmdLayout::Rdna3Emulated, 12068, Digest224Clamp65536, Rdna3EmuConv224Clamp65536, sizeof(Rdna3EmuConv224Clamp65536), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna3Emulated, 12068, Digest224Clamp131072, Rdna3EmuConv224Clamp131072, sizeof(Rdna3EmuConv224Clamp131072), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna3Emulated, 20832, Digest64Clamp131072, Rdna3EmuConv64Clamp131072, sizeof(Rdna3EmuConv64Clamp131072), 0 },
		{ Path::AmdIntrinsics, AmdLayout::Rdna3Emulated, 20832, Digest64Clamp65536, Rdna3EmuConv64Clamp65536, sizeof(Rdna3EmuConv64Clamp65536), 0 },
#endif
		{ Path::LinAlg, AmdLayout::None, 12068, Digest224Clamp65536, LinAlgConv224Clamp65536, sizeof(LinAlgConv224Clamp65536), 0 },
		{ Path::LinAlg, AmdLayout::None, 12068, Digest224Clamp131072, LinAlgConv224Clamp131072, sizeof(LinAlgConv224Clamp131072), 0 },
		{ Path::LinAlg, AmdLayout::None, 20832, Digest64Clamp131072, LinAlgConv64Clamp131072, sizeof(LinAlgConv64Clamp131072),
			LinAlg64MaxPixels },
		{ Path::LinAlg, AmdLayout::None, 20832, Digest64Clamp65536, LinAlgConv64Clamp65536, sizeof(LinAlgConv64Clamp65536),
			LinAlg64MaxPixels },
	};

	std::atomic<AmdLayout> amdLayout = AmdLayout::None;
	std::atomic<uint32_t> dotWaveSize = 32;

	constexpr size_t SlotCreateComputePipelineState = 11;
	constexpr size_t SlotCreateRootSignature = 16;

	using CreateComputePipelineStateFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*,
		const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);
	using CreateRootSignatureFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, UINT, const void*, SIZE_T, REFIID,
		void**);

	CreateComputePipelineStateFn originalCreateComputePipelineState = nullptr;
	CreateRootSignatureFn originalCreateRootSignature = nullptr;
	std::atomic<HMODULE> xefgModule = nullptr;
	std::atomic<uint32_t> replacedPipelines = 0;
	std::atomic<Path> usedPath = Path::None;
	std::atomic<uint64_t> framePixels = 0;

	const char* Name(Path path)
	{
		return path == Path::LinAlg ? "LinAlg" : path == Path::CooperativeMatrix ? "cooperative matrices"
			: path == Path::DotProduct ? "int8 dot products" : "AMD intrinsics";
	}

	__declspec(noinline) bool FromXeFG(void* returnAddress)
	{
		bool layered = false;
		if (!CalledFrom(xefgModule, returnAddress, &layered))
			return false;

		static std::once_flag logged;
		if (layered)
		{
			std::call_once(logged, [returnAddress]
				{
					HMODULE hook = nullptr;
					GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
						GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, static_cast<LPCWSTR>(returnAddress), &hook);
					Log::Info("Wave matrices: XeFG's pipelines reach the dll through {}'s hook",
						hook ? ModulePath(hook).filename().string() : "another");
				});
		}

		return true;
	}

	// Ours when it is one of the replaced shaders' root signature or pipeline. Only libxess_fg's are replaced
	const Replacement* Find(const void* blob, size_t size)
	{
		const Path path = usedPath;
		if (path == Path::None || !blob || size < 20 || memcmp(blob, "DXBC", 4) != 0)
			return nullptr;

		for (const auto& r : Replacements)
		{
			if (r.path == path && (r.layout == AmdLayout::None || r.layout == amdLayout) && size == r.xefgSize &&
				memcmp(static_cast<const uint8_t*>(blob) + 4, r.digest, sizeof(Digest224Clamp65536)) == 0)
				return r.maxPixels && framePixels > r.maxPixels ? nullptr : &r;
		}

		return nullptr;
	}

	// The AMD intrinsics shaders embed XeFG's root signature plus the root UAV the intrinsics need, appended so XeFG's
	// own parameter indices stay the same. The LinAlg ones use XeFG's root signature as it is
	__declspec(noinline) HRESULT CreateXeFGRootSignature(ID3D12Device* self, UINT nodeMask, const Replacement& r,
		const void* blob, SIZE_T size, REFIID riid, void** rootSignature)
	{
		HRESULT hr = originalCreateRootSignature(self, nodeMask, r.shader, r.size, riid, rootSignature);

		if (SUCCEEDED(hr))
			return hr;

		Log::Warn("Wave matrices: root signature creation failed ({:X}), using XeFG's", (uint32_t)hr);
		return originalCreateRootSignature(self, nodeMask, blob, size, riid, rootSignature);
	}

	// The device hooks only tail call the original for everyone else's calls, so hooks behind them see their caller's
	// return address and no frame of the dll's. XeFG's are handled in functions of their own, which keep the hooks free
	// of anything needing a frame
	HRESULT STDMETHODCALLTYPE CreateRootSignature(ID3D12Device* self, UINT nodeMask, const void* blob, SIZE_T size,
		REFIID riid, void** rootSignature)
	{
		if (auto r = Find(blob, size); r && r->path == Path::AmdIntrinsics && FromXeFG(_ReturnAddress()))
			return CreateXeFGRootSignature(self, nodeMask, *r, blob, size, riid, rootSignature);

		return originalCreateRootSignature(self, nodeMask, blob, size, riid, rootSignature);
	}

	// The network port learns XeFG's pipelines by their own bytecode
	HRESULT Created(HRESULT hr, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** pipelineState)
	{
		if (SUCCEEDED(hr) && pipelineState && *pipelineState && riid == __uuidof(ID3D12PipelineState))
			NetworkPort::OnPipeline(static_cast<ID3D12PipelineState*>(*pipelineState), desc->CS.pShaderBytecode,
				desc->CS.BytecodeLength);
		return hr;
	}

	__declspec(noinline) HRESULT CreateXeFGPipeline(ID3D12Device* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
		REFIID riid, void** pipelineState)
	{
		const auto always = NetworkPort::Replacement(desc->CS.pShaderBytecode, desc->CS.BytecodeLength);

		if (!always.empty())
		{
			auto replaced = *desc;
			replaced.CS = { always.data(), always.size() };
			replaced.CachedPSO = {};
			HRESULT hr = originalCreateComputePipelineState(self, &replaced, riid, pipelineState);

			if (SUCCEEDED(hr))
				return Created(hr, desc, riid, pipelineState);

			Log::Warn("Flow upsample: pipeline creation failed ({:X}), using XeFG's shader", (uint32_t)hr);
			NetworkPort::ReplacementFailed();
		}
		else if (auto r = Find(desc->CS.pShaderBytecode, desc->CS.BytecodeLength))
		{
			auto replaced = *desc;
			replaced.CS = { r->shader, r->size };
			replaced.CachedPSO = {};
			HRESULT hr = originalCreateComputePipelineState(self, &replaced, riid, pipelineState);

			if (SUCCEEDED(hr))
			{
				Log::Info("Wave matrices ({}): replaced XeFG shader {} ({} so far)", Name(r->path),
					(const void*)desc->CS.pShaderBytecode, ++replacedPipelines);
				return Created(hr, desc, riid, pipelineState);
			}

			// The root signature is XeFG's or a superset of it, its own shader still fits
			Log::Warn("Wave matrices ({}): pipeline creation failed ({:X}), using XeFG's shader", Name(r->path),
				(uint32_t)hr);
		}

		return Created(originalCreateComputePipelineState(self, desc, riid, pipelineState), desc, riid, pipelineState);
	}

	HRESULT STDMETHODCALLTYPE CreateComputePipelineState(ID3D12Device* self,
		const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** pipelineState)
	{
		if (desc && FromXeFG(_ReturnAddress()))
			return CreateXeFGPipeline(self, desc, riid, pipelineState);

		return originalCreateComputePipelineState(self, desc, riid, pipelineState);
	}

	// AMD's driver extension factory of device, null on any other GPU or driver
	ComPtr<IAmdExtD3DFactory> AmdFactory(ID3D12Device* device)
	{
		HMODULE amdxc = GetModuleHandleW(L"amdxc64.dll");
		auto create = amdxc ? reinterpret_cast<HRESULT(__cdecl*)(IUnknown*, REFIID, void**)>(
			GetProcAddress(amdxc, "AmdExtD3DCreateInterface")) : nullptr;
		ComPtr<IAmdExtD3DFactory> factory;

		if (!create || FAILED(create(device, __uuidof(IAmdExtD3DFactory), &factory)))
			return nullptr;

		return factory;
	}

	const char* LayoutName(AmdLayout layout)
	{
		return layout == AmdLayout::Rdna4 ? "RDNA4 (8 K bytes per lane)" :
			layout == AmdLayout::Rdna3 ? "RDNA3 (16 K bytes per lane)" :
			layout == AmdLayout::Rdna3Emulated ? "RDNA3, emulated with wave reads" : "none";
	}

	// Elements of 256 that one int8 16x16x16 multiply-accumulate of fixed pseudo-random signed data gives right on
	// device, run with the register layout the kernels assume (shaders/WaveMatrixSelfTest.hlsl), -1 if the test
	// couldn't run. Uses its own compute queue and small buffers, all released afterwards. forceFail checks against
	// a wrong reference
	int AmdLayoutMatches(ID3D12Device* device, const uint8_t* blob, size_t blobSize, bool forceFail)
	{
		int8_t a[256], b[256];
		int32_t c[256], expected[256];
		uint32_t state = 0x12345678;
		auto next = [&state] { return state = state * 1664525u + 1013904223u; };

		for (int i = 0; i < 256; i++)
		{
			a[i] = static_cast<int8_t>(next() >> 24);
			b[i] = static_cast<int8_t>(next() >> 24);
			c[i] = static_cast<int32_t>((next() >> 16) % 10001) - 5000;
		}

		for (int i = 0; i < 16; i++)
		{
			for (int j = 0; j < 16; j++)
			{
				int32_t sum = c[i * 16 + j] + (forceFail ? 1 : 0);
				for (int k = 0; k < 16; k++)
					sum += a[i * 16 + k] * b[j * 16 + k];
				expected[i * 16 + j] = sum;
			}
		}

		const auto buffer = [device](UINT64 size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags,
			D3D12_RESOURCE_STATES state, ComPtr<ID3D12Resource>& resource)
			{
				const D3D12_HEAP_PROPERTIES properties{ heap };
				const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
					{ 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, flags };
				return device->CreateCommittedResource(&properties, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
					IID_PPV_ARGS(&resource));
			};

		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12CommandQueue> queue;
		ComPtr<ID3D12CommandAllocator> allocator;
		ComPtr<ID3D12GraphicsCommandList> list;
		ComPtr<ID3D12Fence> fence;
		ComPtr<ID3D12Resource> input, output, readback;
		const D3D12_COMMAND_QUEUE_DESC queueDesc{ D3D12_COMMAND_LIST_TYPE_COMPUTE };
		const D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{ nullptr, { blob, blobSize } };
		HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);

		// Runs f unless an earlier step failed, remembering the first failing step
		HRESULT hr = event ? S_OK : E_FAIL;
		const char* stage = event ? "" : "event";
		const auto step = [&hr, &stage](const char* what, auto&& f)
			{
				if (SUCCEEDED(hr) && FAILED(hr = f()))
					stage = what;
			};

		step("root signature", [&] { return device->CreateRootSignature(0, blob, blobSize, IID_PPV_ARGS(&rootSignature)); });
		step("pipeline", [&]
			{
				auto desc = pipelineDesc;
				desc.pRootSignature = rootSignature.Get();
				return device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline));
			});
		step("queue", [&] { return device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)); });
		step("allocator", [&] { return device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&allocator)); });
		step("list", [&] { return device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, allocator.Get(), pipeline.Get(),
			IID_PPV_ARGS(&list)); });
		step("fence", [&] { return device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)); });
		step("input buffer", [&] { return buffer(1536, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
			D3D12_RESOURCE_STATE_GENERIC_READ, input); });
		step("output buffer", [&] { return buffer(1024, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
			D3D12_RESOURCE_STATE_UNORDERED_ACCESS, output); });
		step("readback buffer", [&] { return buffer(1024, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
			D3D12_RESOURCE_STATE_COPY_DEST, readback); });

		bool finished = false;
		int matches = -1;

		if (SUCCEEDED(hr))
		{
			void* mapped = nullptr;
			stage = "input upload";
			hr = input->Map(0, nullptr, &mapped);

			if (SUCCEEDED(hr))
			{
				memcpy(mapped, a, 256);
				memcpy(static_cast<uint8_t*>(mapped) + 256, b, 256);
				memcpy(static_cast<uint8_t*>(mapped) + 512, c, 1024);
				input->Unmap(0, nullptr);

				D3D12_RESOURCE_BARRIER barrier{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
				barrier.Transition = { output.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
					D3D12_RESOURCE_STATE_COPY_SOURCE };
				list->SetComputeRootSignature(rootSignature.Get());
				list->SetComputeRootShaderResourceView(0, input->GetGPUVirtualAddress());
				list->SetComputeRootUnorderedAccessView(1, output->GetGPUVirtualAddress());
				list->Dispatch(1, 1, 1);
				list->ResourceBarrier(1, &barrier);
				list->CopyResource(readback.Get(), output.Get());
				hr = list->Close();
			}

			if (SUCCEEDED(hr))
			{
				ID3D12CommandList* lists[] = { list.Get() };
				queue->ExecuteCommandLists(1, lists);
				hr = queue->Signal(fence.Get(), 1);
			}

			stage = "submit";
			if (SUCCEEDED(hr)) hr = fence->SetEventOnCompletion(1, event);

			if (SUCCEEDED(hr))
			{
				finished = WaitForSingleObject(event, 5000) == WAIT_OBJECT_0;
				stage = finished ? "readback" : "GPU wait timeout";

				if (finished && SUCCEEDED(hr = device->GetDeviceRemovedReason()) &&
					SUCCEEDED(hr = readback->Map(0, nullptr, &mapped)))
				{
					const auto* result = static_cast<const int32_t*>(mapped);
					matches = 0;
					for (int i = 0; i < 256; i++)
						matches += result[i] == expected[i];
					readback->Unmap(0, nullptr);
				}
			}
		}

		if (matches < 0)
			Log::Warn("Wave matrices: AMD intrinsics self-test couldn't run ({:X}{}{})", (uint32_t)hr,
				*stage ? " at " : "", stage);

		// The GPU may still be using them when it didn't finish: leaked on purpose
		if (!finished && SUCCEEDED(hr))
		{
			rootSignature.Detach(); pipeline.Detach(); queue.Detach(); allocator.Detach(); list.Detach();
			fence.Detach(); input.Detach(); output.Detach(); readback.Detach();
		}
		else if (event)
			CloseHandle(event);

		return matches;
	}

	// int8 16x16x16 WMMA through AMD's driver extension, enabled on device
	bool EnableAmdIntrinsics(ID3D12Device* device)
	{
		auto factory = AmdFactory(device);

		if (!factory)
			return false;

		ComPtr<IAmdExtD3DDevice8> device8;
		ComPtr<IAmdExtD3DShaderIntrinsics> intrinsics;

		if (FAILED(factory->CreateInterface(device, __uuidof(IAmdExtD3DDevice8), &device8)) ||
			FAILED(factory->CreateInterface(device, __uuidof(IAmdExtD3DShaderIntrinsics), &intrinsics)))
		{
			Log::Info("Wave matrices: no AMD driver extension");
			return false;
		}

		AmdExtWaveMatrixProperties properties[64]{};
		uint64_t count = std::size(properties);
		bool int8 = false;

		if (SUCCEEDED(device8->GetWaveMatrixProperties(&count, properties)))
		{
			for (uint64_t i = 0; i < std::min<uint64_t>(count, std::size(properties)); i++)
			{
				const auto& p = properties[i];
				int8 |= p.m == 16 && p.n == 16 && p.k == 16 && p.a == SInt8 && p.b == SInt8 && p.c == SInt32 &&
					p.result == SInt32 && !p.saturating;
			}
		}

		if (!int8 || intrinsics->CheckSupport(IntrinsicsWaveMatrix) != S_OK)
		{
			Log::Info("Wave matrices: no int8 16x16x16 ones in AMD's driver extension");
			return false;
		}

		if (HRESULT hr = intrinsics->Enable(); FAILED(hr))
		{
			Log::Warn("Wave matrices: enabling AMD's shader intrinsics failed ({:X})", (uint32_t)hr);
			return false;
		}

		// DLSSG_TO_XEFG_WMMA_LAYOUT=rdna4 / rdna3 / rdna3emu uses that layout without detecting it (rdna3emu: the
		// kernels that compute RDNA3's with wave reads, only in builds with WMMA_EMULATION)
		char setting[16]{};
		if (GetEnvironmentVariableA("DLSSG_TO_XEFG_WMMA_LAYOUT", setting, sizeof(setting)))
		{
			const bool rdna4 = strcmp(setting, "rdna4") == 0, rdna3 = strcmp(setting, "rdna3") == 0;
#ifdef WMMA_EMULATION
			const bool emulated = strcmp(setting, "rdna3emu") == 0;
#else
			const bool emulated = false;
#endif
			if (rdna4 || rdna3 || emulated)
			{
				amdLayout = rdna4 ? AmdLayout::Rdna4 : rdna3 ? AmdLayout::Rdna3 : AmdLayout::Rdna3Emulated;
				Log::Info("Wave matrices: AMD intrinsics layout {} (DLSSG_TO_XEFG_WMMA_LAYOUT={})", LayoutName(amdLayout),
					setting);
				return true;
			}

			Log::Warn("Wave matrices: DLSSG_TO_XEFG_WMMA_LAYOUT={} isn't available in this build, detecting", setting);
		}

		char selfTest[8]{};
		const bool skip = GetEnvironmentVariableA("DLSSG_TO_XEFG_WMMA_SELFTEST", selfTest, sizeof(selfTest)) &&
			selfTest[0] == '0';
		const bool forceFail = strcmp(selfTest, "fail") == 0;

		if (skip)
		{
			amdLayout = AmdLayout::Rdna4;
			Log::Info("Wave matrices: AMD intrinsics self-test off (DLSSG_TO_XEFG_WMMA_SELFTEST=0), RDNA4 layout assumed");
			return true;
		}

		LARGE_INTEGER start, end, frequency;
		QueryPerformanceFrequency(&frequency);
		QueryPerformanceCounter(&start);
		int matches = AmdLayoutMatches(device, WaveMatrixSelfTest, sizeof(WaveMatrixSelfTest), forceFail);
		AmdLayout found = matches == 256 ? AmdLayout::Rdna4 : AmdLayout::None;

		if (matches >= 0 && found == AmdLayout::None)
		{
			const int rdna4Matches = matches;
			matches = AmdLayoutMatches(device, WaveMatrixSelfTestRdna3, sizeof(WaveMatrixSelfTestRdna3), forceFail);
			found = matches == 256 ? AmdLayout::Rdna3 : AmdLayout::None;
			matches = std::max(matches, rdna4Matches);
		}

		QueryPerformanceCounter(&end);
		Log::Info("Wave matrices: AMD intrinsics self-test took {:.1f} ms", (end.QuadPart - start.QuadPart) * 1000.0 /
			frequency.QuadPart);

		if (found != AmdLayout::None)
		{
			amdLayout = found;
			Log::Info("Wave matrices: AMD intrinsics layout {}", LayoutName(found));
			return true;
		}

		if (matches >= 0)
			Log::Warn("Wave matrices: AMD's int8 wave matrices have another layout on this GPU (best {} of 256 matched "
				"of the RDNA4 and RDNA3 layouts), not used", matches);
		else
			Log::Warn("Wave matrices: AMD's int8 wave matrices can't be verified on this GPU, not used");

		return false;
	}

	// Shader Model 6.10 with int8 16x16x16 wave32 matrices: the shaders' A, B and accumulator matrices and their
	// multiply-add. The runtime has to be the 1.621 Agility SDK or newer, older ones fail the queries
	bool CheckLinAlg(ID3D12Device* device)
	{
		D3D12_FEATURE_DATA_SHADER_MODEL shaderModel{ ShaderModel6_10 };
		if (FAILED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &shaderModel, sizeof(shaderModel))) ||
			shaderModel.HighestShaderModel < ShaderModel6_10)
		{
			Log::Info("Wave matrices: no Shader Model 6.10 for LinAlg (highest {:X}, needs the 1.621 Agility SDK)",
				(uint32_t)shaderModel.HighestShaderModel);
			return false;
		}

		UINT tier = 0;
		D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1{};
		if (FAILED(device->CheckFeatureSupport(FeatureLinearAlgebraSupport, &tier, sizeof(tier))) ||
			tier < LinearAlgebraTier1_0 ||
			FAILED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1))) ||
			options1.WaveLaneCountMin > 32 || options1.WaveLaneCountMax < 32)
		{
			Log::Info("Wave matrices: no LinAlg (tier {:X}) or no wave32 ({}-{})", tier, options1.WaveLaneCountMin,
				options1.WaveLaneCountMax);
			return false;
		}

		LinearAlgebraMatrixOperationSupport multiply{ OperationWaveMatrixMultiply };
		multiply.waveMultiply = { 32, TypeSInt8, TypeSInt8, TypeSInt32, 16, 16, 16, 0 };
		bool supported = SUCCEEDED(device->CheckFeatureSupport(FeatureLinearAlgebraMatrixOperationSupport, &multiply,
			sizeof(multiply))) && (multiply.waveMultiply.supportFlags & MultiplicationSupported);

		const UINT matrices[][2] = { { TypeSInt8, UseA }, { TypeSInt8, UseB }, { TypeSInt32, UseAccumulator } };
		for (const auto& [type, use] : matrices)
		{
			LinearAlgebraMatrixOperationSupport construction{ OperationMatrixConstruction };
			construction.construction = { type, use, ScopeWave, 32, 0, 16, 16, FALSE };
			supported = supported && SUCCEEDED(device->CheckFeatureSupport(FeatureLinearAlgebraMatrixOperationSupport,
				&construction, sizeof(construction))) && construction.construction.supported;
		}

		if (!supported)
			Log::Info("Wave matrices: LinAlg has no int8 16x16x16 wave32 matrices");

		return supported;
	}

	// gdi32's D3DKMT functions and their structures for an adapter's PCI ids (d3dkmthk.h)
	struct KmtOpenAdapterFromLuid { LUID luid; UINT adapter; };
	struct KmtQueryAdapterInfo { UINT adapter; UINT type; void* data; UINT size; };
	struct KmtQueryDeviceIds { UINT physicalAdapterIndex, vendorId, deviceId, subVendorId, subSystemId, revisionId, busType; };
	struct KmtCloseAdapter { UINT adapter; };
	constexpr UINT KmtPhysicalAdapterDeviceIds = 31; // KMTQAITYPE_PHYSICALADAPTERDEVICEIDS

	// The PCI vendor << 16 | device of the adapter as its kernel-mode driver reports them, 0 where it doesn't: below
	// DXGI, whose adapter descriptions spoofers change
	uint32_t KernelPciIds(LUID luid)
	{
		HMODULE gdi = LoadLibraryW(L"gdi32.dll");
		auto open = gdi ? reinterpret_cast<LONG(APIENTRY*)(KmtOpenAdapterFromLuid*)>(
			GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid")) : nullptr;
		auto query = gdi ? reinterpret_cast<LONG(APIENTRY*)(const KmtQueryAdapterInfo*)>(
			GetProcAddress(gdi, "D3DKMTQueryAdapterInfo")) : nullptr;
		auto close = gdi ? reinterpret_cast<LONG(APIENTRY*)(const KmtCloseAdapter*)>(
			GetProcAddress(gdi, "D3DKMTCloseAdapter")) : nullptr;
		KmtOpenAdapterFromLuid adapter{ luid };

		if (!open || !query || !close || open(&adapter) < 0)
			return 0;

		KmtQueryDeviceIds ids{};
		const KmtQueryAdapterInfo info{ adapter.adapter, KmtPhysicalAdapterDeviceIds, &ids, sizeof(ids) };
		const bool found = query(&info) >= 0;
		const KmtCloseAdapter closed{ adapter.adapter };
		close(&closed);
		return found ? ids.vendorId << 16 | (ids.deviceId & 0xFFFF) : 0;
	}

	// AMD's RDNA2 (GFX10.3) GPUs by PCI device id (pci.ids, libdrm's amdgpu.ids): Navi 21, 22 and 23 (the 0x73F0
	// among them is Navi 33, RDNA3), Navi 24, and the APUs Van Gogh and Sephiroth (Steam Deck), Rembrandt, Raphael,
	// Granite Ridge and Mendocino
	bool Rdna2(uint32_t device)
	{
		return (device >= 0x73A0 && device <= 0x73EF) || device == 0x73FF || (device >= 0x7420 && device <= 0x743F) ||
			device == 0x163F || device == 0x1435 || device == 0x1681 || device == 0x164E || device == 0x13C0 ||
			device == 0x1506;
	}

	// See Support::dots
	D3D12OnVk::DotSupport CheckDotProducts(ID3D12Device* device)
	{
		D3D12_FEATURE_DATA_SHADER_MODEL shaderModel{ D3D_SHADER_MODEL_6_6 };
		D3D12_FEATURE_DATA_D3D12_OPTIONS1 options1{};
		const bool sm66 = SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &shaderModel,
			sizeof(shaderModel))) && shaderModel.HighestShaderModel >= D3D_SHADER_MODEL_6_6 &&
			SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &options1, sizeof(options1))) &&
			options1.WaveOps;

		D3D12OnVk::DotSupport found;
		std::string gpu;
		ComPtr<ID3D12DXVKInteropDevice> interop;

		if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&interop))))
		{
			// ponytail: assumes vkd3d-proton enabled the dot products the GPU has, as it does
			VkInstance instance = VK_NULL_HANDLE;
			VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
			VkDevice vulkanDevice = VK_NULL_HANDLE;
			const auto getInstanceProcAddr = Vkd3dGetInstanceProcAddr();
			if (getInstanceProcAddr && SUCCEEDED(interop->GetVulkanHandles(&instance, &physicalDevice, &vulkanDevice)))
				found = D3D12OnVk::GpuDotProducts(getInstanceProcAddr, instance, physicalDevice);
			gpu = "vkd3d-proton's Vulkan device";
		}
		else
		{
			const uint32_t ids = KernelPciIds(device->GetAdapterLuid());
			found = D3D12OnVk::DotSettings(true, ids >> 16 == 0x1002 && Rdna2(ids & 0xFFFF), 32, options1.WaveLaneCountMin,
				options1.WaveLaneCountMax);
			gpu = ids ? std::format("PCI {:04X}:{:04X}", ids >> 16, ids & 0xFFFF) : "no PCI ids";
		}

		if (!sm66 || found.subgroupSize < options1.WaveLaneCountMin || found.subgroupSize > options1.WaveLaneCountMax)
			found = {};

		using enum D3D12OnVk::DotProducts;
		Log::Info("Network port: int8 dot products (DXIL): {} ({}, Shader Model 6.6 {}, waves of {}-{})",
			found.dots == None ? "no" : std::format("{}, waves of {}", found.dots == Preferred ? "preferred" : "usable",
				found.subgroupSize), gpu, sm66, options1.WaveLaneCountMin, options1.WaveLaneCountMax);
		return found;
	}

	template <class T> void Patch(void** vtable, size_t slot, void* hook, T& original)
	{
		DWORD protection;
		VirtualProtect(&vtable[slot], sizeof(void*), PAGE_READWRITE, &protection);
		original = reinterpret_cast<T>(vtable[slot]);
		vtable[slot] = hook;
		VirtualProtect(&vtable[slot], sizeof(void*), protection, &protection);
	}
} // namespace

WaveMatrix::Support WaveMatrix::Prepare(ID3D12Device* device)
{
	static const Support support = [device]
		{
			xefgModule = GetModuleHandleW(XeFG::Library().path.c_str());

			if (!xefgModule)
				return Support{};

			// Without wave matrices too: the network port learns XeFG's pipelines here and the flow upsample is replaced
			// ponytail: patches the shared vtable of the game's device class for good, everyone else passes through
			auto vtable = *reinterpret_cast<void***>(device);
			PinThisModule();
			Patch(vtable, SlotCreateRootSignature, reinterpret_cast<void*>(&CreateRootSignature),
				originalCreateRootSignature);
			Patch(vtable, SlotCreateComputePipelineState, reinterpret_cast<void*>(&CreateComputePipelineState),
				originalCreateComputePipelineState);

			const auto dots = CheckDotProducts(device);
			dotWaveSize = dots.subgroupSize;

			char setting[8]{};
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_WMMA", setting, sizeof(setting)) && setting[0] == '0')
			{
				Log::Info("Wave matrices: off (DLSSG_TO_XEFG_WMMA=0)");
				return Support{ false, false, dots };
			}

			const Support found{ EnableAmdIntrinsics(device), CheckLinAlg(device), dots };

			if (!found.amdIntrinsics && !found.linAlg)
				return found;

			Log::Info("Wave matrices: AMD intrinsics {}, LinAlg {}, XeFG's 3x3 224- and 64-channel convolutions can "
				"run on int8 wave matrices", found.amdIntrinsics, found.linAlg);
			return found;
		}();

	return support;
}

WaveMatrix::AmdLayout WaveMatrix::Layout()
{
	return amdLayout;
}

uint32_t WaveMatrix::DotWaveSize()
{
	return dotWaveSize;
}

bool WaveMatrix::HasAmdExtension(ID3D12Device* device)
{
	return AmdFactory(device) != nullptr;
}

void WaveMatrix::Use(Path path, uint32_t width, uint32_t height)
{
	framePixels = uint64_t(width) * height;

	if (usedPath.exchange(path) != path)
		Log::Info("Wave matrices: {} for XeFG's next pipelines", path == Path::None ? "off" : Name(path));
}
