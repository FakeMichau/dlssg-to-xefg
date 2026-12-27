#include "WaveMatrix.h"
#include "NvCuda.h"
#include "Log.h"
#include "NetworkPort.h"
#include "RealVendor.h"
#include "Settings.h"
#include "Util.h"
#include "VtableHooks.h"
#include "Vkd3d.h"
#include "XeFG.h"
#include "shaders/WaveMatrixSelfTest.h"

#include <Windows.h>
#include <intrin.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <mutex>
#include <optional>
#include <vector>
#include <string>
#include <type_traits>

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

	using AmdLayout = WaveMatrix::AmdLayout;

	std::atomic<AmdLayout> amdLayout = AmdLayout::None;
	std::atomic<uint32_t> dotWaveSize = 32;

	constexpr size_t SlotCreateComputePipelineState = 11;

	using CreateComputePipelineStateFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*,
		const D3D12_COMPUTE_PIPELINE_STATE_DESC*, REFIID, void**);

	CreateComputePipelineStateFn originalCreateComputePipelineState = nullptr;
	std::atomic<HMODULE> xefgModule = nullptr;
	std::atomic<uint32_t> scopes = 0; // not per thread, XeFG creates its pipelines on its own threads

	// For one of this dll's own XeFG contexts, see WaveMatrix::Scope
	__declspec(noinline) bool FromXeFG(void* returnAddress)
	{
		bool layered = false;
		if (scopes == 0 || !CalledFrom(xefgModule, returnAddress, &layered))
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

	// The network port learns XeFG's pipelines by their own bytecode
	HRESULT Created(HRESULT hr, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** pipelineState, bool replaced)
	{
		if (SUCCEEDED(hr) && pipelineState && *pipelineState && riid == __uuidof(ID3D12PipelineState))
			NetworkPort::OnPipeline(static_cast<ID3D12PipelineState*>(*pipelineState), desc->pRootSignature,
				desc->CS.pShaderBytecode, desc->CS.BytecodeLength, replaced);
		return hr;
	}

	__declspec(noinline) HRESULT CreateXeFGPipeline(ID3D12Device* self, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc,
		REFIID riid, void** pipelineState)
	{
		const auto always = NetworkPort::Replacement(self, desc->CS.pShaderBytecode, desc->CS.BytecodeLength);

		if (!always.empty())
		{
			auto replaced = *desc;
			replaced.CS = { always.data(), always.size() };
			replaced.CachedPSO = {};
			HRESULT hr = originalCreateComputePipelineState(self, &replaced, riid, pipelineState);

			if (SUCCEEDED(hr))
				return Created(hr, desc, riid, pipelineState, true);

			NetworkPort::ReplacementFailed(self, std::format("pipeline creation failed ({:X})", (uint32_t)hr).c_str());
		}

		return Created(originalCreateComputePipelineState(self, desc, riid, pipelineState), desc, riid, pipelineState, false);
	}

	// The hook only tail calls the original for everyone else's calls, so hooks behind it see their caller's return
	// address and no frame of the dll's. XeFG's are handled in a function of its own, which keeps the hook free of
	// anything needing a frame
	HRESULT STDMETHODCALLTYPE CreateComputePipelineState(ID3D12Device* self,
		const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** pipelineState)
	{
		if (desc && FromXeFG(_ReturnAddress()))
			return CreateXeFGPipeline(self, desc, riid, pipelineState);

		return originalCreateComputePipelineState(self, desc, riid, pipelineState);
	}

	constexpr size_t SlotCreateDescriptorHeap = 14;

	using CreateDescriptorHeapFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC*, REFIID, void**);
	CreateDescriptorHeapFn originalCreateDescriptorHeap = nullptr;

	// XeFG's shader visible heaps, with room for the dll's views after XeFG's own descriptors
	struct Grown
	{
		ComPtr<ID3D12DescriptorHeap> heap;
		uint64_t gpu;
		SIZE_T cpu;
		uint32_t count, increment; // XeFG's
	};
	std::mutex grownLock;
	std::vector<Grown> grown;

	__declspec(noinline) HRESULT CreateXeFGHeap(ID3D12Device* self, const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid, void** out)
	{
		auto larger = *desc;
		larger.NumDescriptors += WaveMatrix::RoomSize;
		ComPtr<ID3D12DescriptorHeap> heap;
		if (FAILED(originalCreateDescriptorHeap(self, &larger, IID_PPV_ARGS(&heap))))
			return originalCreateDescriptorHeap(self, desc, riid, out);

		WaveMatrix::DropReleased();
		std::scoped_lock guard(grownLock);
		grown.push_back({ heap, heap->GetGPUDescriptorHandleForHeapStart().ptr, heap->GetCPUDescriptorHandleForHeapStart().ptr,
			desc->NumDescriptors, self->GetDescriptorHandleIncrementSize(desc->Type) });
		return heap->QueryInterface(riid, out);
	}

	// Leaves no frame of the dll's behind for others' calls either, see CreateComputePipelineState
	HRESULT STDMETHODCALLTYPE CreateDescriptorHeap(ID3D12Device* self, const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid, void** out)
	{
		if (desc && out && desc->Type == D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV && (desc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) &&
			FromXeFG(_ReturnAddress()))
			return CreateXeFGHeap(self, desc, riid, out);

		return originalCreateDescriptorHeap(self, desc, riid, out);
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

	// The int32 a self-test shader (blob, with its root signature: an SRV and a UAV, both root views) writes from the 1536
	// bytes of input that equal the 256 expected, -1 if the test couldn't run. Uses its own compute queue and small buffers,
	// all released afterwards
	int SelfTestMatches(ID3D12Device* device, const uint8_t* blob, size_t blobSize, const void* inputBytes,
		const int32_t (&expected)[256])
	{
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
				memcpy(mapped, inputBytes, 1536);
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

	// Elements of 256 that one int8 16x16x16 multiply-accumulate of fixed pseudo-random signed data gives right on
	// device, run with the register layout the kernels assume (shaders/WaveMatrixSelfTest.hlsl), -1 if the test
	// couldn't run. forceFail checks against a wrong reference
	int AmdLayoutMatches(ID3D12Device* device, const uint8_t* blob, size_t blobSize, bool forceFail)
	{
		struct { int8_t a[256], b[256]; int32_t c[256]; } in;
		int32_t expected[256];
		uint32_t state = 0x12345678;
		auto next = [&state] { return state = state * 1664525u + 1013904223u; };

		for (int i = 0; i < 256; i++)
		{
			in.a[i] = static_cast<int8_t>(next() >> 24);
			in.b[i] = static_cast<int8_t>(next() >> 24);
			in.c[i] = static_cast<int32_t>((next() >> 16) % 10001) - 5000;
		}

		for (int i = 0; i < 16; i++)
		{
			for (int j = 0; j < 16; j++)
			{
				int32_t sum = in.c[i * 16 + j] + (forceFail ? 1 : 0);
				for (int k = 0; k < 16; k++)
					sum += in.a[i * 16 + k] * in.b[j * 16 + k];
				expected[i * 16 + j] = sum;
			}
		}

		return SelfTestMatches(device, blob, blobSize, &in, expected);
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
		if (const auto setting = Settings::Variable("WMMA_LAYOUT"))
		{
			const bool rdna4 = setting == "rdna4", rdna3 = setting == "rdna3";
#ifdef WMMA_EMULATION
			const bool emulated = setting == "rdna3emu";
#else
			const bool emulated = false;
#endif
			if (rdna4 || rdna3 || emulated)
			{
				amdLayout = rdna4 ? AmdLayout::Rdna4 : rdna3 ? AmdLayout::Rdna3 : AmdLayout::Rdna3Emulated;
				Log::Info("Wave matrices: AMD intrinsics layout {} (DLSSG_TO_XEFG_WMMA_LAYOUT={})", LayoutName(amdLayout),
					*setting);
				return true;
			}

			Log::Warn("Wave matrices: DLSSG_TO_XEFG_WMMA_LAYOUT={} isn't available in this build, detecting", *setting);
		}

		const bool skip = Settings::Off("WMMA_SELFTEST");
		const bool forceFail = Settings::Variable("WMMA_SELFTEST") == "fail";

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
			const uint32_t ids = RealVendor::PciIds(device);
			found = D3D12OnVk::DotSettings(ids >> 16 == 0x1002 && Rdna2(ids & 0xFFFF) ? D3D12OnVk::DotProducts::Preferred
				: D3D12OnVk::DotProducts::Usable, 32, options1.WaveLaneCountMin, options1.WaveLaneCountMax);
			gpu = ids ? std::format("PCI {:04X}:{:04X}", ids >> 16, ids & 0xFFFF) : "no PCI ids";
		}

		if (!sm66 || found.subgroupSize < options1.WaveLaneCountMin || found.subgroupSize > options1.WaveLaneCountMax)
			found = {};

		Log::Info("Network port: int8 dot products (DXIL): {} ({}, Shader Model 6.6 {}, waves of {}-{})",
			found.dots == D3D12OnVk::DotProducts::None ? "no" : std::format("{}, waves of {}", D3D12OnVk::Name(found.dots),
				found.subgroupSize), gpu, sm66, options1.WaveLaneCountMin, options1.WaveLaneCountMax);
		return found;
	}

	template <class T> void Patch(void** vtable, size_t slot, void* hook, T& original)
	{
		original = reinterpret_cast<T>(vtable[slot]);
		VtableHooks::Patch(vtable, slot, hook);
	}
} // namespace

bool WaveMatrix::IsRdna2(uint32_t device) { return Rdna2(device); }

// Whatever the variant: the network port learns XeFG's pipelines here and the flow upsample is replaced
bool WaveMatrix::HookPipelines(ID3D12Device* device)
{
	static const bool hooked = [device]
		{
			xefgModule = GetModuleHandleW(XeFG::Library().path.c_str());

			if (!xefgModule)
				return false;

			// ponytail: patches the shared vtable of the game's device class for good, everyone else passes through
			auto vtable = *reinterpret_cast<void***>(device);
			PinThisModule();
			std::scoped_lock guard(VtableHooks::lock);
			VtableHooks::See(vtable);
			Patch(vtable, SlotCreateComputePipelineState, reinterpret_cast<void*>(&CreateComputePipelineState),
				originalCreateComputePipelineState);
			Patch(vtable, SlotCreateDescriptorHeap, reinterpret_cast<void*>(&CreateDescriptorHeap), originalCreateDescriptorHeap);
			return true;
		}();

	return hooked;
}

WaveMatrix::Support WaveMatrix::Prepare(ID3D12Device* device)
{
	static_assert(std::is_trivially_copyable_v<Support>);
	Support support;
	const auto known = [&]
		{
			UINT size = sizeof(support);
			return SUCCEEDED(device->GetPrivateData(PrivateDataId(2), &size, &support)) && size == sizeof(support);
		};
	if (known())
		return support;
	// Another mod's device that keeps nothing: once per process
	static std::optional<Support> only;
	if (only)
		return *only;

	if (!HookPipelines(device))
		return {};

	support = {};
	support.dots = CheckDotProducts(device);
	dotWaveSize = support.dots.subgroupSize;

	// AMD's only. The CUDA kernels have a variable of their own (DLSSG_TO_XEFG_CUDA)
	if (Settings::Off("WMMA"))
		Log::Info("Wave matrices: off (DLSSG_TO_XEFG_WMMA=0)");
	else
		support.amdIntrinsics = EnableAmdIntrinsics(device);

	// The kernel-mode driver's ids alone aren't enough: Wine has none, on vkd3d-proton they come from its Vulkan device
	support.cuda = NvCuda::Supported(device, RealVendor::PciIds(device) & 0xFFFF);

	// Kept by the device, as the intrinsics are enabled on it: a new one is asked again
	device->SetPrivateData(PrivateDataId(2), sizeof(support), &support);
	if (const Support found = support; !known())
		only = support = found;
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

bool WaveMatrix::InScope() { return scopes != 0; }

bool WaveMatrix::Room(D3D12_GPU_DESCRIPTOR_HANDLE table, uint32_t index, D3D12_CPU_DESCRIPTOR_HANDLE& cpu, D3D12_GPU_DESCRIPTOR_HANDLE& gpu)
{
	std::scoped_lock guard(grownLock);
	for (const auto& g : grown)
		if (table.ptr >= g.gpu && table.ptr < g.gpu + uint64_t(g.count) * g.increment && index < RoomSize)
		{
			const uint64_t offset = uint64_t(g.count + index) * g.increment;
			cpu = { g.cpu + SIZE_T(offset) };
			gpu = { g.gpu + offset };
			return true;
		}
	return false;
}

void WaveMatrix::DropReleased()
{
	std::scoped_lock guard(grownLock);
	// Only this list holds them
	std::erase_if(grown, [](const Grown& g) { g.heap->AddRef(); return g.heap->Release() == 1; });
}

bool WaveMatrix::Cpu(D3D12_GPU_DESCRIPTOR_HANDLE table, D3D12_CPU_DESCRIPTOR_HANDLE& cpu)
{
	std::scoped_lock guard(grownLock);
	for (const auto& g : grown)
		if (table.ptr >= g.gpu && table.ptr < g.gpu + uint64_t(g.count) * g.increment)
		{
			cpu = { g.cpu + SIZE_T(table.ptr - g.gpu) };
			return true;
		}
	return false;
}

WaveMatrix::Scope::Scope()
{
	scopes++;
}

WaveMatrix::Scope::~Scope()
{
	scopes--;
}
