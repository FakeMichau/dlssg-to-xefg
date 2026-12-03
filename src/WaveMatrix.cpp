#include "WaveMatrix.h"
#include "Log.h"
#include "NetworkPort.h"
#include "XeFG.h"
#include "shaders/XeFGConvLinAlg.h"
#include "shaders/XeFGConvWmma.h"

#include <Windows.h>
#include <intrin.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstring>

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
		size_t xefgSize;
		const uint8_t* digest;
		const uint8_t* shader;
		size_t size;
		uint64_t maxPixels; // frame pixels above which XeFG's shader is faster, 0: none
	};

	const Replacement Replacements[] = {
		{ Path::AmdIntrinsics, 12068, Digest224Clamp65536, Conv224Clamp65536, sizeof(Conv224Clamp65536), 0 },
		{ Path::AmdIntrinsics, 12068, Digest224Clamp131072, Conv224Clamp131072, sizeof(Conv224Clamp131072), 0 },
		{ Path::AmdIntrinsics, 20832, Digest64Clamp131072, Conv64Clamp131072, sizeof(Conv64Clamp131072), 0 },
		{ Path::AmdIntrinsics, 20832, Digest64Clamp65536, Conv64Clamp65536, sizeof(Conv64Clamp65536), 0 },
		{ Path::LinAlg, 12068, Digest224Clamp65536, LinAlgConv224Clamp65536, sizeof(LinAlgConv224Clamp65536), 0 },
		{ Path::LinAlg, 12068, Digest224Clamp131072, LinAlgConv224Clamp131072, sizeof(LinAlgConv224Clamp131072), 0 },
		{ Path::LinAlg, 20832, Digest64Clamp131072, LinAlgConv64Clamp131072, sizeof(LinAlgConv64Clamp131072),
			LinAlg64MaxPixels },
		{ Path::LinAlg, 20832, Digest64Clamp65536, LinAlgConv64Clamp65536, sizeof(LinAlgConv64Clamp65536),
			LinAlg64MaxPixels },
	};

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

	const char* Name(Path path) { return path == Path::LinAlg ? "LinAlg" : "AMD intrinsics"; }

	bool FromXeFG(void* returnAddress)
	{
		HMODULE caller = nullptr;
		return GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			static_cast<LPCWSTR>(returnAddress), &caller) && caller == xefgModule;
	}

	// Ours when libxess_fg creates one of the replaced shaders' root signature or pipeline
	const Replacement* Find(const void* blob, size_t size, void* returnAddress)
	{
		const Path path = usedPath;
		if (path == Path::None || !blob || size < 20 || memcmp(blob, "DXBC", 4) != 0 || !FromXeFG(returnAddress))
			return nullptr;

		for (const auto& r : Replacements)
		{
			if (r.path == path && size == r.xefgSize &&
				memcmp(static_cast<const uint8_t*>(blob) + 4, r.digest, sizeof(Digest224Clamp65536)) == 0)
				return r.maxPixels && framePixels > r.maxPixels ? nullptr : &r;
		}

		return nullptr;
	}

	// The AMD intrinsics shaders embed XeFG's root signature plus the root UAV the intrinsics need, appended so XeFG's
	// own parameter indices stay the same. The LinAlg ones use XeFG's root signature as it is
	HRESULT STDMETHODCALLTYPE CreateRootSignature(ID3D12Device* self, UINT nodeMask, const void* blob, SIZE_T size,
		REFIID riid, void** rootSignature)
	{
		if (auto r = Find(blob, size, _ReturnAddress()); r && r->path == Path::AmdIntrinsics)
		{
			HRESULT hr = originalCreateRootSignature(self, nodeMask, r->shader, r->size, riid, rootSignature);

			if (SUCCEEDED(hr))
				return hr;

			Log::Warn("Wave matrices: root signature creation failed ({:X}), using XeFG's", (uint32_t)hr);
		}

		return originalCreateRootSignature(self, nodeMask, blob, size, riid, rootSignature);
	}

	// The network port learns XeFG's pipelines by their own bytecode
	HRESULT Created(HRESULT hr, const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** pipelineState,
		void* returnAddress)
	{
		if (SUCCEEDED(hr) && desc && pipelineState && *pipelineState && riid == __uuidof(ID3D12PipelineState) &&
			FromXeFG(returnAddress))
			NetworkPort::OnPipeline(static_cast<ID3D12PipelineState*>(*pipelineState), desc->CS.pShaderBytecode,
				desc->CS.BytecodeLength);
		return hr;
	}

	HRESULT STDMETHODCALLTYPE CreateComputePipelineState(ID3D12Device* self,
		const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** pipelineState)
	{
		void* const returnAddress = _ReturnAddress();
		if (auto r = desc ? Find(desc->CS.pShaderBytecode, desc->CS.BytecodeLength, returnAddress) : nullptr)
		{
			auto replaced = *desc;
			replaced.CS = { r->shader, r->size };
			replaced.CachedPSO = {};
			HRESULT hr = originalCreateComputePipelineState(self, &replaced, riid, pipelineState);

			if (SUCCEEDED(hr))
			{
				Log::Info("Wave matrices ({}): replaced XeFG shader {} ({} so far)", Name(r->path),
					(const void*)desc->CS.pShaderBytecode, ++replacedPipelines);
				return Created(hr, desc, riid, pipelineState, returnAddress);
			}

			// The root signature is XeFG's or a superset of it, its own shader still fits
			Log::Warn("Wave matrices ({}): pipeline creation failed ({:X}), using XeFG's shader", Name(r->path),
				(uint32_t)hr);
		}

		return Created(originalCreateComputePipelineState(self, desc, riid, pipelineState), desc, riid, pipelineState,
			returnAddress);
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

		return true;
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
			char setting[8]{};
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_WMMA", setting, sizeof(setting)) && setting[0] == '0')
			{
				Log::Info("Wave matrices: off (DLSSG_TO_XEFG_WMMA=0)");
				return Support{};
			}

			xefgModule = GetModuleHandleW(XeFG::Library().path.c_str());

			if (!xefgModule)
				return Support{};

			const Support found{ EnableAmdIntrinsics(device), CheckLinAlg(device) };

			if (!found.amdIntrinsics && !found.linAlg)
				return found;

			// ponytail: patches the shared vtable of the game's device class for good, everyone else passes through
			auto vtable = *reinterpret_cast<void***>(device);
			Patch(vtable, SlotCreateRootSignature, reinterpret_cast<void*>(&CreateRootSignature),
				originalCreateRootSignature);
			Patch(vtable, SlotCreateComputePipelineState, reinterpret_cast<void*>(&CreateComputePipelineState),
				originalCreateComputePipelineState);
			Log::Info("Wave matrices: AMD intrinsics {}, LinAlg {}, XeFG's 3x3 224- and 64-channel convolutions can "
				"run on int8 wave matrices", found.amdIntrinsics, found.linAlg);
			return found;
		}();

	return support;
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
