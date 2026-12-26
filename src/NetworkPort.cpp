#include "NetworkPort.h"
#include "Plugin.h"
#include "BarrierHook.h"
#include "D3D12OnVk.h"
#include "D3D12Vtables.h"
#include "Log.h"
#include "NvCuda.h"
#include "RealVendor.h"
#include "Util.h"
#include "VtableHooks.h"
#include "shaders/PortCoarse.h"
#include "shaders/PortCoop.h"
#include "shaders/PortCoopRdna3.h"
#include "shaders/PortConvAgs.h"
#include "shaders/PortConvLinAlg.h"
#include "shaders/PortConvLinAlgK32.h"
#include "shaders/PortConvLinAlgK32Rtx50.h"
#include "shaders/PortConvRdna3.h"
#include "shaders/PortCudaCopy.h"
#include "shaders/PortCudaLayout.h"
#include "shaders/PortDot.h"
#include "shaders/PortDotDxil.h"
#include "shaders/PortRefine.h"
#include "shaders/PortRefineDot.h"
#include "shaders/PortRefineLinAlg.h"
#include "shaders/PortRefineRdna3.h"
#include "shaders/PortUNetAgs.h"
#include "shaders/PortUNetLinAlg.h"
#include "shaders/PortUNetLinAlgK32.h"
#include "shaders/PortUNetLinAlgK32Rtx50.h"
#include "shaders/PortUNetRdna3.h"
#ifdef WMMA_EMULATION
#include "shaders/PortConvLinAlgK32Emu.h"
#include "shaders/PortConvLinAlgK32EmuRtx50.h"
#include "shaders/PortUNetLinAlgK32EmuRtx50.h"
#include "shaders/PortLinAlgK32Emu.h"
#include "shaders/PortUNetLinAlgK32Emu.h"
#include "shaders/PortCoopRdna3Emu.h"
#include "shaders/PortConvRdna3Emu.h"
#include "shaders/PortRefineRdna3Emu.h"
#include "shaders/PortUNetRdna3Emu.h"
#endif
#include "shaders/PortUNetUp.h"
#include "shaders/SharpBlend.h"
#include "shaders/XeFGFlowScale.h"
#include "shaders/XeFGFlowUp.h"
#include "shaders/XeFGSplatPadded.h"
#include "shaders/XeFGSplatPaddedCm.h"
#include "shaders/XeFGSplatPaddedInverted.h"
#include "shaders/XeFGMotionMap.h"
#include "shaders/XeFGStem.h"
#include "shaders/XeFGStemMap.h"
#include "shaders/XeFGUiMask.h"

#include <Windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <format>
#include <initializer_list>
#include <list>
#include <map>
#include <mutex>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;
using Path = WaveMatrix::Path;

namespace
{
	// XeFG 1.3.4's shaders the port replaces, by size and FNV-1a 64 hash of the whole blob. The flow nets' shaders come
	// in two sets, XeFG creates one by the DXGI adapter's vendor (AMD, any other): same dispatches, bindings, constants
	// and weights, and the same outputs, only the shader code differs. The heads and the U-Net's are the same blobs in
	// both. The size comments are those of the AMD set
	enum class Layer : uint8_t
	{
		CoarseIn,    // 6468
		CoarseDown,  // 11764
		CoarseConv,  // 12068
		CoarseHead,  // 6972
		RefineIn,    // 16432
		RefineDown,  // 20336
		RefineConv,  // 20832
		RefineHead,  // 5860
		UNet0,       // 47728, the fusion U-Net's layers in XeFG's order (35852 is layers 9 and 11)
		UNet1,       // 53304
		UNet2,       // 54196
		UNet3,       // 54224
		UNet4,       // 56256
		UNet5,       // 57376
		UNet6,       // 56280
		UNet7,       // 57372
		UNet8,       // 35316
		UNet9,       // 35852
		UNet10,      // 28764
		FlowUp,      // 3892, not ported: replaced by XeFGFlowUp.hlsl, which scales the flows
		Stem,        // 38704, replaced by XeFGStem.hlsl. The sharp blend needs what it was bound to (SharpBlend.hlsl)
		StemLow,     // 41888, the same for depth and motion vectors smaller than the output (two, by the depth's direction)
		Blend,       // 6032, replaced by SharpBlend.hlsl while that is on
	};

	struct Known
	{
		size_t size;
		uint64_t hash;
		Layer layer;
		uint32_t clamp; // of the sums before requantizing
	};

	constexpr Known KnownShaders[] = {
		{ 6468, 0x021b07c6f988f1b3, Layer::CoarseIn, 65536 },
		{ 11764, 0xd4442f2667a7866c, Layer::CoarseDown, 131072 },
		{ 12068, 0x1f938761d8d596fb, Layer::CoarseConv, 65536 },
		{ 12068, 0xff2addc12427364c, Layer::CoarseConv, 131072 },
		{ 6972, 0x230a9c2c11eaaf3e, Layer::CoarseHead, 131072 },
		{ 16432, 0x060fddff6d47a1b9, Layer::RefineIn, 131072 },
		{ 20336, 0x84c9f8bc7a65a6e8, Layer::RefineDown, 131072 },
		{ 20832, 0x8fa295ed29c0e8fe, Layer::RefineConv, 65536 },
		{ 20832, 0x4716f16ed792e49f, Layer::RefineConv, 131072 },
		{ 5860, 0x70ecb216a19116ad, Layer::RefineHead, 131072 },
		{ 7004, 0xba22b3367bf2b905, Layer::CoarseIn, 65536 },
		{ 13592, 0x2c92381e99dfe77d, Layer::CoarseDown, 131072 },
		{ 13704, 0x11e9e499a6cc469e, Layer::CoarseConv, 65536 },
		{ 13704, 0xf751af3965a7e809, Layer::CoarseConv, 131072 },
		{ 18264, 0x39a241b9b28c52e6, Layer::RefineIn, 131072 },
		{ 23508, 0xce3d0c05362738f7, Layer::RefineDown, 131072 },
		{ 23912, 0xadd67a1f7bdd508a, Layer::RefineConv, 65536 },
		{ 23912, 0xacdcb7bf292678d8, Layer::RefineConv, 131072 },
		{ 47728, 0xe1baf9b34c7b55d1, Layer::UNet0, 0 },
		{ 53304, 0xc186d009be4ccbd1, Layer::UNet1, 0 },
		{ 54196, 0x10c80c9b41dc5a1f, Layer::UNet2, 0 },
		{ 54224, 0x4aad591e03412844, Layer::UNet3, 0 },
		{ 56256, 0x48ee9d2890e51bd3, Layer::UNet4, 0 },
		{ 57376, 0x7f5d33a6c12587b0, Layer::UNet5, 0 },
		{ 56280, 0xa363875501e17d22, Layer::UNet6, 0 },
		{ 57372, 0x82deeaebb53c1497, Layer::UNet7, 0 },
		{ 35316, 0xcab87d4c156b9173, Layer::UNet8, 0 },
		{ 35852, 0x1f9af5ebb3b64e33, Layer::UNet9, 0 },
		{ 28764, 0xb162cac2c4a02dad, Layer::UNet10, 0 },
		{ 3892, 0x0b7ec63a601e6fc4, Layer::FlowUp, 0 },
		{ 38704, 0x3a472f124f694e8a, Layer::Stem, 0 },
		{ 41888, 0x34de9edabd9d6241, Layer::StemLow, 0 },
		{ 41888, 0x0e500914f10bb805, Layer::StemLow, 0 },
		{ 6032, 0xd18d9634b80ffd65, Layer::Blend, 0 },
		// The same for 10-bit outputs
		{ 38888, 0x237a19e6b6f21bfc, Layer::Stem, 0 },
		{ 42068, 0xeb22e9f2b50412ad, Layer::StemLow, 0 },
		{ 42068, 0x650b97d5a03a5927, Layer::StemLow, 0 },
		{ 6108, 0x1213971ea7ad8726, Layer::Blend, 0 },
		// Model 17's: the same but for the buffer its CM kernels take the features in
		{ 38704, 0xe5cfb545ab35dd80, Layer::Stem, 0 },
		{ 38884, 0x0d7fde1edd9732f1, Layer::Stem, 0 },
		{ 41884, 0xc4b8a68d0f8a0cec, Layer::StemLow, 0 },
		{ 41884, 0xe839142b5f2bafeb, Layer::StemLow, 0 },
		{ 42068, 0xc13490f3679c79c9, Layer::StemLow, 0 },
		{ 42068, 0x05c7b908bda8f49d, Layer::StemLow, 0 },
	};

	// XeFG's stems and the dll's for the same root signatures (shaders/XeFGStem.hlsl), which give the same bits in less
	// time. Model 17's write the features to a buffer and stay XeFG's
	struct StemShader
	{
		size_t size;
		uint64_t hash;
		std::span<const uint8_t> own;
		bool low = false, inverted = false; // depth and motion vectors smaller than the output, depth 1 is near
	};

	constexpr StemShader StemShaders[] = {
		{ 38704, 0x3a472f124f694e8a, XeFGStem },
		{ 38888, 0x237a19e6b6f21bfc, XeFGStemTen }, // for 10-bit outputs
		// For depth and motion vectors smaller than the output, by the depth's direction
		{ 41888, 0x34de9edabd9d6241, XeFGStemLow, true },
		{ 41888, 0x0e500914f10bb805, XeFGStemLowInverted, true, true },
		{ 42068, 0xeb22e9f2b50412ad, XeFGStemLowTen, true },
		{ 42068, 0x650b97d5a03a5927, XeFGStemLowTenInverted, true, true },
	};

	// What Auto is on device for XeFGStem.hlsl and PortUNetUp's QUAD kernels. They take about a fifth and a third less time than what
	// they replace on RDNA4 (RX 9070 XT), but 18 and 40% more on RDNA2 (RX 6700M), and the whole of a fake frame 11% more on RDNA3
	// (RX 7900 XTX). Other GPUs keep the old ones until somebody measures them there: the tab has a setting for each
	bool IsRdna4(ID3D12Device* device)
	{
		// Navi 48 and 44
		const uint32_t ids = RealVendor::PciIds(device), id = ids & 0xFFFF;
		return Plugin::rdna4 = ids >> 16 == RealVendor::Amd && ((id >= 0x7550 && id <= 0x755F) || (id >= 0x7590 && id <= 0x759F));
	}

	// The same for the motion map (XeFGMotionMap.hlsl), which is 10 to 16% faster on RDNA4 and 15% on RDNA3 (RX 7900 XTX)
	bool MotionMapByDefault(ID3D12Device* device)
	{
		// Navi 31, 32 and 33. The APUs with RDNA3 haven't been measured
		const uint32_t ids = RealVendor::PciIds(device), id = ids & 0xFFFF;
		return Plugin::motionMapAuto = IsRdna4(device) || (ids >> 16 == RealVendor::Amd && id >= 0x7440 && id <= 0x749F);
	}

	// Whether to run them by one of those settings, where Auto is byDefault. variable, 0 or 1, decides for all of them, to compare
	bool OwnShaders(int32_t option, bool byDefault, const char* variable)
	{
		char setting[8]{};
		if (GetEnvironmentVariableA(variable, setting, sizeof(setting)))
			return setting[0] != '0';
		return option == Plugin::Options::Auto ? byDefault : option == Plugin::Options::On;
	}

	// Where XeFG's root signature puts a register: root parameter and descriptor offset in its table
	struct Range
	{
		D3D12_DESCRIPTOR_RANGE_TYPE type;
		UINT base, count, space, offset;
	};

	struct Param
	{
		D3D12_ROOT_PARAMETER_TYPE type;
		UINT reg = 0, space = 0;
		std::vector<Range> ranges;
	};

	struct Shader
	{
		Layer layer;
		uint32_t clamp;
		std::vector<Param> params;
		bool separate = false; // Blend: the one for 10-bit outputs
		// Held so that no other pipeline gets its address while it's known (XeFG recreates its pipelines with its
		// context)
		ComPtr<ID3D12PipelineState> pso;
		bool map = false, inverted = false; // Stem: it can go by the motion map (RecordStem), depth 1 is near
		bool mapByDefault = false;          // and does where the setting is Auto
		mutable bool blended = false;       // and the sharp blend ran after it the last time
	};

	// A root argument as XeFG set it
	struct Arg
	{
		D3D12_ROOT_PARAMETER_TYPE type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		uint64_t value = 0; // GPU descriptor handle or virtual address
		std::vector<uint32_t> constants;
	};

	// One of XeFG's dispatches that wasn't recorded
	struct Capture
	{
		const Shader* shader = nullptr;
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		std::map<UINT, Arg> args;
		UINT groups[3]{};
	};

	using NetworkPort::Parts;

	// The layers by part: coarse flow net, refinement flow net, fusion U-Net
	constexpr uint32_t PartOf(Layer layer)
	{
		return layer <= Layer::CoarseHead ? 0 : layer <= Layer::RefineHead ? 1 : 2;
	}
	constexpr const char* PathName(Path path)
	{
		return path == Path::LinAlg ? "LinAlg" : path == Path::CooperativeMatrix ? "cooperative matrices"
			: path == Path::DotProduct ? "int8 dot products" : path == Path::Cuda ? "CUDA kernels" : "AMD intrinsics";
	}
	// The parts the port's kernels run on a path: every part on every path but None
	constexpr bool Ports(Path path, uint32_t)
	{
		return path != Path::None;
	}
	constexpr const char* PartNames[Parts] = { "coarse flow net", "refinement flow net", "fusion U-Net" };
	constexpr const char* LayerNames[] = { "CoarseIn", "CoarseDown", "CoarseConv", "CoarseHead", "RefineIn", "RefineDown",
		"RefineConv", "RefineHead", "UNet0", "UNet1", "UNet2", "UNet3", "UNet4", "UNet5", "UNet6", "UNet7", "UNet8", "UNet9",
		"UNet10", "FlowUp", "Stem", "StemLow", "Blend" };

	// Every compute pipeline XeFG created, by blob size and hash: what a part that didn't match should have found
	struct Seen
	{
		size_t size;
		uint64_t hash;
		bool known;
	};

	std::mutex lock;
	// Never destroyed, as the port below
	auto& shaders = *new std::unordered_map<ID3D12PipelineState*, Shader>;
	auto& seen = *new std::vector<Seen>;
	constexpr size_t MaxSeen = 512;
	std::atomic_bool off = false;

	// XeFG's motion vector splats and the dll's padded ones for the same root signatures, which take their place on a
	// list while padSplat is set (shaders/XeFGSplatPadded.hlsl). splatLock is its own lock: the hook that reads the
	// pairs also runs for pipelines the port sets while it holds lock
	struct SplatShader
	{
		size_t size;
		uint64_t hash;
		std::span<const uint8_t> padded;
		bool cmFlows; // of the network whose flows BeginCm scales
	};

	constexpr SplatShader SplatShaders[] = {
		{ 4000, 0xde5e3e4d72bb12dc, XeFGSplatPadded, false }, // model 18
		{ 4004, 0x93ba36c35641a467, XeFGSplatPaddedInverted, false }, // and with inverted depth
		{ 4016, 0x038bee45bfe0ecb3, XeFGSplatPadded17, true },
		{ 4020, 0xda46b1d8e75e9201, XeFGSplatPadded17Inverted, true },
		{ 4008, 0x96c0a820a9ba5709, XeFGSplatPadded15, false },
		{ 4012, 0x5665548ec1526485, XeFGSplatPadded15Inverted, false },
	};

	struct Splat
	{
		ComPtr<ID3D12PipelineState> xefg, padded; // no padded one: it couldn't be created
		// XeFGFlowScale.hlsl, only with a splat of the network BeginCm is for
		ComPtr<ID3D12RootSignature> scaleRootSignature;
		ComPtr<ID3D12PipelineState> scale;
	};
	auto& splats = *new std::list<Splat>; // the entries stay where they are, a recording points to its own
	std::mutex splatLock;
	thread_local bool padSplat = false;

	// A part that didn't match runs XeFG's shaders for good, its dispatches aren't captured any more
	std::atomic_bool partOff[Parts];
	// A part whose dispatches the port's kernels took when XeFG last recorded it
	std::atomic_bool partPorted[Parts];

	// Command list methods, hooked process wide; they only do something on the list and thread XeFG records into
	using SetPipelineStateFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
	using SetRootSignatureFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
	using SetTableFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
	using SetConstantFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
	using SetConstantsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
	using SetViewFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
	using DispatchFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);

	// Of each command list class XeFG has recorded into
	enum Method { SetPipelineState, SetRootSignature, SetTable, SetConstant, SetConstants, SetCbv, SetSrv, SetUav,
		Dispatch, Methods };
	VtableHooks::Classes<Methods> listClasses;

	// Calls a list's original method, whichever class it is of
	template <class F, Method M> struct Original;
	template <class R, class... Args, Method M>
	struct Original<R(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...), M>
	{
		using F = R(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...);
		R operator()(ID3D12GraphicsCommandList* list, Args... args) const
		{
			return reinterpret_cast<F>(listClasses.Original(list, M))(list, args...);
		}
	};

	constexpr Original<SetPipelineStateFn, SetPipelineState> setPipelineState;
	constexpr Original<SetRootSignatureFn, SetRootSignature> setRootSignature;
	constexpr Original<SetTableFn, SetTable> setTable;
	constexpr Original<SetConstantFn, SetConstant> setConstant;
	constexpr Original<SetConstantsFn, SetConstants> setConstants;
	constexpr Original<SetViewFn, SetCbv> setCbv;
	constexpr Original<SetViewFn, SetSrv> setSrv;
	constexpr Original<SetViewFn, SetUav> setUav;
	constexpr Original<DispatchFn, Dispatch> dispatch;
	constexpr auto barrier = BarrierHook::Record;

	// What XeFG set on the list it records into, from Begin to End
	struct Recording
	{
		ID3D12GraphicsCommandList* list = nullptr;
		Path path = Path::None;
		float time = 0.0f;         // the frame's interpolation time when the flows are scaled to it, 0: XeFG's nets get it
		uint32_t retimed = 0;      // flow nets given 0.5 instead of time so far
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		const Shader* shader = nullptr;
		std::map<UINT, Arg> args;
		std::vector<Capture> captured;

		// Sharing the flow nets between the generated frames of a pair, see PairFlows
		const void* pair = nullptr;    // the pair's key, null: not shared
		bool reuse = false;            // the flow nets' dispatches are left out, XeFG's buffers hold the pair's flows
		bool between = false;          // inside the flow nets: after the coarse net's first dispatch, before the flow upsample
		bool left = false;             // the flow nets were left out in this evaluation
		bool scaled = false;           // the flow upsample got its scales
		uint32_t span = 0;             // dispatches of the flow nets: counted while they run, expected while left out
		std::vector<Capture> skipped;  // the dispatches left out so far, should XeFG record something else than expected

		bool sharp = false; // the blend is SharpBlend.hlsl's
		bool blended = false; // XeFG's blend was one the sharp one can replace
		Capture stem;       // XeFG's stem: the sharp blend needs what it was bound to
		NetworkPort::Bare bare; // Cleaner UI's
		bool mapped = false; // it went by the motion map (RecordStem) and stored no warps

		// BeginCm's, see CmPairFlows
		bool cm = false;
		bool first = false;                         // the pair's first evaluation, with the features' pass
		const Splat* splat = nullptr;               // the pipeline set is XeFG's splat
		std::vector<ID3D12PipelineState*> before;   // of the dispatches before the splat
		ID3D12Resource* written = nullptr;          // the buffer that last went from a UAV to being read
		const Splat* passed = nullptr;              // XeFG has set up its splat
		bool pending = false;                       // which waits for the stem, with the barriers since
		Capture splatPass;
		std::vector<D3D12_RESOURCE_BARRIER> held;
		bool shareable = false;                     // the pair's other evaluations can go by this one
	};

	thread_local Recording current;
	thread_local Recording* recording = nullptr; // it, between Begin and End

	Recording* On(ID3D12GraphicsCommandList* list)
	{
		return recording && recording->list == list ? recording : nullptr;
	}

	// The port's kernels, buffers and repacked weights on one device
	constexpr uint32_t Layers = 9;      // XeFG's dispatches per ported flow net
	constexpr uint32_t UNetLayers = 12; // and of the U-Net

	struct Kernel
	{
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pso;
		NvCuda::Kernel cuda; // instead of the two: a kernel of shaders/PortCuda.cu
	};

	struct Tensor
	{
		ComPtr<ID3D12Resource> buffer;
		uint32_t width = 0, height = 0, channels = 0, padded = 0, rows = 0; // padded: WP, pixels per buffer row; rows
		                                                                // per channel block, halo included
	};

	// A ported part's repacked weights and params per layer and its tensors between the layers (ups: the U-Net's up
	// layers' inputs)
	struct Part
	{
		ComPtr<ID3D12Resource> weights[UNetLayers], params[UNetLayers];
		Tensor tensors[UNetLayers], ups[UNetLayers];
		bool repacked = false, logged = false;
		bool k32 = false; // the 3x3 convs' weights are repacked for 16x32x8 matrices (K32)

		// The CUDA kernels' (Path::Cuda): the convs' weights and params repacked once more for them, and their tensors,
		// which have another layout (shaders/PortCudaLayout.h). pm: the convs' outputs by layer, and after them a
		// flow net's first tensor or the copy of the U-Net's input texture; pmUps: the up layers' inputs
		ComPtr<ID3D12Resource> cudaWeights[UNetLayers], cudaParams[UNetLayers];
		Tensor pm[UNetLayers + 1], pmUps[UNetLayers];
		bool cudaRepacked = false;
		uint32_t cudaWaited = 0; // recordings since the port's own repack, which the CUDA kernels' reads the output of
	};

	// The 3x3 convs (PortConv*.h)
	enum class ConvKind
	{
		In224,        // 12068
		Stride2In112, // 11764
		In64,         // 20832
		Stride2In32,  // 20336
	};

	// A kernel of shaders/PortCuda.cu, created with blocks of warps * 32 threads
	struct CudaSpec
	{
		const char* name;
		uint32_t warps;
	};

	// A kernel to create: a DXIL or SPIR-V blob, or (cuda, size 0) a CUDA kernel, whose data is its CudaSpec's address
	struct Blob
	{
		const uint8_t* data;
		size_t size;
		const CudaSpec* cuda = nullptr;
	};

	template <size_t N> constexpr Blob B(const uint8_t (&blob)[N]) { return { blob, N }; }
	const uint8_t* Key(const CudaSpec& spec) { return reinterpret_cast<const uint8_t*>(&spec); }
	Blob C(const CudaSpec& spec) { return { Key(spec), 0, &spec }; }

	// The convs a CUDA kernel runs, and which one: per family of GPUs and size class, see shaders/PortCudaTuning.inc
	enum class CudaLayer : uint8_t
	{
		CoarseDown, CoarseConv, RefineDown, RefineConv, UNet0, UNet1, UNet2, UNet3, UNet4, UNet5, UNet6, UNet7, UNet8, UNet9,
		UNet10, UNet11,
	};
	enum class CudaFamily : uint8_t { Blackwell, Ampere, Turing };

	struct CudaPick
	{
		CudaFamily family;
		CudaLayer layer;
		int sizeClass;
		CudaSpec spec;
		uint32_t pl; // units a warp makes one after another
		const PortCuda::Variant* variant;
	};

	constexpr CudaPick CudaPicks[] = {
#define PICK(family, layer, size, kernel, warps, pl) \
		{ CudaFamily::family, CudaLayer::layer, size, { #kernel, warps }, pl, PortCuda::Find(#kernel) },
#include "shaders/PortCudaTuning.inc"
#undef PICK
	};
	static_assert(std::all_of(std::begin(CudaPicks), std::end(CudaPicks), [](const CudaPick& p) { return p.variant != nullptr; }),
		"PortCudaTuning.inc names a kernel PortCudaVariants.inc doesn't have");

	// The kernels around the convs
	constexpr CudaSpec CudaUp{ "up", 4 }, CudaToPm{ "to_pm", 4 }, CudaFromPm{ "from_pm", 4 }, CudaRepackW{ "repack_w", 4 },
		CudaRepackP{ "repack_p", 1 }, CudaTestFill{ "selftest_fill", 1 }, CudaTestRun{ "selftest", 1 };

	// The CUDA kernels' self-test: its launches recorded, its answer copied to where the CPU reads it, read
	enum class CudaTest { NotRun, Recorded, Copied, Passed, Failed };

	// Whether the GPU's cooperative matrices have the layout the Vulkan kernels are written for, AMD's of RDNA4
	// (PortMatrixSelfTest.comp): asked once per device, in the game's command buffer, answered some frames later
	enum class MatrixTest { NotRun, Recorded, Passed, Failed };

	// Which of the two layouts the Vulkan kernels are built for the self-test found: an invocation's accumulator
	// elements in consecutive rows (RDNA4) or in every other row (RDNA3), see shaders/PortMatrix.glsl. Rdna3Emulated:
	// the RDNA3 kernels on a GPU with the other layout, which shuffles them the elements (dev builds,
	// DLSSG_TO_XEFG_COOP_RDNA3_EMU=1)
	enum class MatrixLayout { Rdna4, Rdna3, Rdna3Emulated };

	struct Port
	{
		ID3D12Device* device = nullptr;
		UINT increment = 0;
		std::map<const uint8_t*, Kernel> kernels; // the created ones, by blob
		ComPtr<ID3D12Resource> magic;             // the AMD intrinsics' UAV
		int rdna4 = -1;                           // IsRdna4, -1: not asked yet
		ComPtr<ID3D12Resource> matrixTestOut;     // the self-test's answer, mapped
		MatrixTest matrixTest = MatrixTest::NotRun;
		MatrixLayout matrixLayout = MatrixLayout::Rdna4;
		uint32_t matrixTestFrames = 0;            // recordings since the test's
		uint32_t dotTable = 0;                    // PortDotConvs' for the device's subgroup size: 0 for 32, 1 for 64
		bool dxilDots = false;                    // the dot product kernels are DXIL (PortDotDxil.h), not SPIR-V
		CudaTest cudaTest = CudaTest::NotRun;
		ComPtr<ID3D12Resource> cudaTestData, cudaTestOut, cudaTestReadback;
		uint32_t cudaTestFrames = 0;              // recordings since the test's last step
		uint32_t cudaSm = 0;                      // what the CUDA kernels the driver picked are built for: 75, 86, 89, 120
		bool cudaFailed = false;                  // something of theirs failed: no CUDA kernels on this device anymore
		// The last launches' arguments: NVAPI is said to copy them when a launch is recorded, these outlive the command
		// list in case it doesn't
		std::deque<std::array<uint64_t, 9>> cudaArguments;
		Part coarse, refine, unet;
		ComPtr<ID3D12Resource> motionMap; // XeFGMotionMap.hlsl's
		ComPtr<ID3D12Resource> uiMask;    // XeFGUiMask.hlsl's, of the pair being recorded once uiMasked
		ComPtr<ID3D12Resource> uiCheck, uiCheckReadback; // and whether the image without interface is of use, for all pairs
		const volatile uint32_t* uiChecked = nullptr;    // the latter, mapped
		bool uiMasked = false;
		ComPtr<ID3D12DescriptorHeap> bareHeap; // the views of Recording::bare
		uint32_t bareNext = 0;
		std::vector<ComPtr<ID3D12Resource>> retired; // tensors of other sizes, maybe still in flight
		bool failed = false;
	};

	// Never destroyed: at process exit the device may be gone before static destructors run
	Port& port = *new Port;

	uint64_t Fnv(const void* data, size_t size)
	{
		uint64_t hash = 0xCBF29CE484222325;
		for (size_t i = 0; i < size; i++)
			hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 0x100000001B3;
		return hash;
	}

	ComPtr<ID3D12Resource> CreateBuffer(uint64_t size)
	{
		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
		D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
		ComPtr<ID3D12Resource> buffer;
		// Committed resources start zeroed: the tensors' halos stay zero, the kernels never write them
		if (FAILED(port.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
			nullptr, IID_PPV_ARGS(&buffer))))
			return nullptr;
		buffer->SetName(L"dlssg-to-xefg network port");
		return buffer;
	}

	// The kernels a part needs are created on a worker thread; until they're all there the part runs XeFG's own shaders
	struct Job
	{
		uint64_t generation;
		ComPtr<ID3D12Device> device;
		Blob blob;
	};

	struct Queue
	{
		std::mutex mutex; // never held together with lock the other way round: lock, then this
		std::condition_variable wake, idle;
		std::deque<Job> jobs;
		std::set<std::pair<uint64_t, const uint8_t*>> pending; // queued or being created, by generation and blob
		std::atomic_uint32_t total = 0, done = 0;              // of the work since the queue was last empty
		bool started = false;
		bool busy = false; // the worker holds a job
	};

	// Never destroyed, the worker waits on it for the life of the process
	Queue& queue = *new Queue;
	// Counts the port's devices: a job of an older one is dropped instead of written into the port
	std::atomic_uint64_t generation = 0;

	// Set while this thread creates one of the port's own pipelines, which OnPipeline then leaves alone
	thread_local bool creatingKernel = false;

	bool CreateKernel(const Job& job, Kernel& kernel)
	{
		if (job.blob.cuda)
		{
			kernel.cuda = NvCuda::Create(job.device.Get(), job.blob.cuda->name, job.blob.cuda->warps * 32);
			return bool(kernel.cuda);
		}

		const auto data = job.blob.data;
		const auto size = job.blob.size;
		// DXIL carries its root signature, the SPIR-V kernels' are apart
		Blob rootSignature = job.blob;
		const auto find = [&](std::span<const PortCoopKernel> kernels)
			{
				for (const auto& k : kernels)
					if (k.blob == data)
						rootSignature = { k.rootSignature, k.size };
			};
		find(PortCoopKernels);
		find(PortCoopRdna3Kernels);
		find(PortDotKernels);
#ifdef WMMA_EMULATION
		find(PortCoopRdna3EmuKernels);
#endif

		if (FAILED(job.device->CreateRootSignature(0, rootSignature.data, rootSignature.size,
			IID_PPV_ARGS(&kernel.rootSignature))))
			return false;

		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ kernel.rootSignature.Get(), { data, size } };
		creatingKernel = true;
		const HRESULT result = job.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&kernel.pso));
		creatingKernel = false;
		return SUCCEEDED(result);
	}

	void Work()
	{
		std::chrono::steady_clock::time_point started;
		uint32_t created = 0;

		for (;;)
		{
			Job job;
			{
				std::unique_lock guard(queue.mutex);
				queue.wake.wait(guard, [] { return !queue.jobs.empty(); });
				job = std::move(queue.jobs.front());
				queue.jobs.pop_front();
				queue.busy = true;
			}

			const bool stale = job.generation != generation;
			Kernel kernel;
			bool ok = true;
			if (!stale)
			{
				if (!created)
					started = std::chrono::steady_clock::now();
				ok = CreateKernel(job, kernel);
				created++;
			}

			{
				std::scoped_lock guard(lock);
				if (job.generation == generation)
				{
					if (ok)
						port.kernels[job.blob.data] = std::move(kernel);
					// Only the CUDA path goes without its kernels, the others' still work
					else if (job.blob.cuda)
						port.cudaFailed = true;
					else
						port.failed = true;
				}
			}

			if (!ok && !stale && job.blob.cuda)
				Log::Error("Network port: creating a CUDA kernel failed, the CUDA kernels stay off");
			else if (!ok && !stale)
				Log::Error("Network port: creating a kernel failed, XeFG's shaders run");

			// Nothing of the job's device is held once the worker is idle (Release waits for that)
			job.device.Reset();
			kernel = {};

			bool drained;
			{
				std::scoped_lock guard(queue.mutex);
				queue.pending.erase({ job.generation, job.blob.data });
				queue.done++;
				if (drained = queue.jobs.empty())
					queue.total = queue.done = 0;
				queue.busy = false;
			}
			queue.idle.notify_all();

			if (drained && created)
			{
				const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
				Log::Info("Network port: {} kernels created in {:.0f} ms", created, ms);
				created = 0;
			}
		}
	}

	// Queues the kernels that aren't queued yet, with lock held. False: no worker
	bool Enqueue(ID3D12Device* device, const std::vector<Blob>& blobs)
	{
		std::scoped_lock guard(queue.mutex);
		if (!queue.started)
		{
			try
			{
				std::thread(Work).detach();
			}
			catch (const std::exception&)
			{
				return false;
			}
			queue.started = true;
			// The worker runs dll code, which must stay mapped for as long as it does
			PinThisModule();
		}

		for (const auto& blob : blobs)
			if (queue.pending.insert({ generation, blob.data }).second)
			{
				queue.jobs.push_back({ generation, device, blob });
				queue.total++;
			}
		queue.wake.notify_one();
		return true;
	}

	// The kernels are all created. The ones that aren't are queued, with lock held
	bool Ready(ID3D12Device* device, const std::vector<Blob>& blobs)
	{
		std::vector<Blob> missing;
		for (const auto& blob : blobs)
			if (!port.kernels.contains(blob.data))
				missing.push_back(blob);

		if (missing.empty())
			return true;

		if (!Enqueue(device, missing))
		{
			Log::Error("Network port: starting its worker thread failed, XeFG's shaders run");
			port.failed = true;
		}
		return false;
	}

	const Kernel& K(const uint8_t* blob) { return port.kernels.at(blob); }

	// Size classes of the 3x3 convs by tensor width: 1/64 (coarse net) and 1/16 (refinement net) of about 1080p,
	// 1440p, 4K
	int CoarseSizeClass(uint32_t width) { return width <= 32 ? 0 : width <= 48 ? 1 : 2; }
	int RefineSizeClass(uint32_t width) { return width <= 128 ? 0 : width <= 192 ? 1 : 2; }
	// and of the U-Net by the pixels of its half-resolution input (1080p: 518400, 1440p: 921600, 4K: 2073600)
	int UNetSizeClass(uint32_t width, uint32_t height)
	{
		const uint64_t pixels = uint64_t(width) * height;
		return pixels <= 700000 ? 0 : pixels <= 1500000 ? 1 : 2;
	}

	// The dot product kernels have no MT and NT but OC, PX and LANES (PortConvDot.comp)
	struct ConvConfig
	{
		uint32_t MT, NT, WAVES, KSPLIT;
		uint32_t OC = 0, PX = 0, LANES = 0;
	};

	// The cooperative matrix kernels of the layout the self-test found
	const PortCoopConv& CoopConv(ConvKind kind, int sizeClass)
	{
		switch (port.matrixLayout)
		{
		case MatrixLayout::Rdna3:
			return PortCoopRdna3Convs[int(kind)][sizeClass];
#ifdef WMMA_EMULATION
		case MatrixLayout::Rdna3Emulated:
			return PortCoopRdna3EmuConvs[int(kind)][sizeClass];
#endif
		default:
			return PortCoopConvs[int(kind)][sizeClass];
		}
	}

	Blob CoopRefineIn()
	{
		switch (port.matrixLayout)
		{
		case MatrixLayout::Rdna3:
			return B(PortRefineInCoopRdna3);
#ifdef WMMA_EMULATION
		case MatrixLayout::Rdna3Emulated:
			return B(PortRefineInCoopRdna3Emu);
#endif
		default:
			return B(PortRefineInCoop);
		}
	}

	const PortDotConv& DotConv(ConvKind kind, int sizeClass)
	{
		return (port.dxilDots ? PortDotDxilConvs : PortDotConvs)[port.dotTable][int(kind)][sizeClass];
	}

	// Whether path's kernels are LinAlg's for 16x32x8 matrices, which take the 3x3 convs' weights in 16x32 tiles
	// (shaders/PortLinAlg.hlsli)
	bool K32(Path path)
	{
		return path == Path::LinAlg && WaveMatrix::LinAlg() != WaveMatrix::LinAlgShape::M16K16N16;
	}

	// As build.py compiles them
	ConvConfig Config(Path path, ConvKind kind, int sizeClass)
	{
		if (path == Path::CooperativeMatrix)
		{
			const auto& conv = CoopConv(kind, sizeClass);
			return { conv.MT, conv.NT, conv.WAVES, conv.KSPLIT };
		}
		if (path == Path::DotProduct)
		{
			const auto& conv = DotConv(kind, sizeClass);
			return { 0, 0, conv.WAVES, conv.KSPLIT, conv.OC, conv.PX, conv.LANES };
		}

		if (K32(path))
		{
			// [tuning][In224, Stride2In112, In64, Stride2In32][size class], build.py's k32_convs
			constexpr ConvConfig k32[2][4][3] = { {
				{ { 2, 2, 6, 3 }, { 1, 2, 8, 1 }, { 4, 2, 2, 1 } }, { { 2, 2, 6, 3 }, { 1, 2, 4, 1 }, { 4, 2, 2, 1 } },
				{ { 4, 2, 2, 1 }, { 2, 2, 4, 1 }, { 2, 4, 1, 1 } }, { { 2, 2, 1, 1 }, { 2, 2, 1, 1 }, { 2, 2, 1, 1 } }
				}, {
				{ { 2, 2, 3, 3 }, { 2, 2, 6, 3 }, { 2, 2, 3, 3 } }, { { 2, 2, 3, 3 }, { 1, 2, 6, 3 }, { 2, 2, 3, 3 } },
				{ { 2, 1, 8, 1 }, { 2, 2, 1, 1 }, { 4, 2, 1, 1 } }, { { 1, 2, 4, 1 }, { 1, 2, 1, 1 }, { 2, 4, 1, 1 } }
				} };
			return k32[int(WaveMatrix::Tuning())][int(kind)][sizeClass];
		}

		const bool linAlg = path == Path::LinAlg;
		if (kind == ConvKind::In224 || kind == ConvKind::Stride2In112)
		{
			constexpr ConvConfig configs[3] = { { 2, 2, 6, 3 }, { 1, 2, 4, 1 }, { 2, 2, 8, 1 } };
			return sizeClass == 2 && linAlg ? ConvConfig{ 2, 2, 2, 1 } : configs[sizeClass];
		}
		constexpr ConvConfig stride2In32[2][3] = { { { 2, 1, 2, 1 }, { 2, 2, 2, 1 }, { 1, 4, 2, 1 } },
			{ { 1, 2, 2, 1 }, { 2, 2, 2, 1 }, { 1, 2, 2, 1 } } };
		constexpr ConvConfig in64[2][3] = { { { 2, 1, 2, 1 }, { 2, 2, 2, 1 }, { 2, 2, 2, 1 } },
			{ { 2, 1, 2, 1 }, { 1, 2, 4, 1 }, { 1, 2, 2, 1 } } };
		return (kind == ConvKind::In64 ? in64 : stride2In32)[linAlg][sizeClass];
	}

	Blob ConvBlob(Path path, ConvKind kind, int sizeClass)
	{
#define PORT_CONV(prefix, layer) \
	{ { prefix##layer##Small, sizeof(prefix##layer##Small) }, { prefix##layer##Medium, sizeof(prefix##layer##Medium) }, \
	  { prefix##layer##Large, sizeof(prefix##layer##Large) } }
		static constexpr Blob ags[4][3] = { PORT_CONV(PortConvAgs, In224), PORT_CONV(PortConvAgs, Stride2In112),
			PORT_CONV(PortConvAgs, In64), PORT_CONV(PortConvAgs, Stride2In32) };
		static constexpr Blob linAlg[4][3] = { PORT_CONV(PortConvLinAlg, In224), PORT_CONV(PortConvLinAlg, Stride2In112),
			PORT_CONV(PortConvLinAlg, In64), PORT_CONV(PortConvLinAlg, Stride2In32) };
		static constexpr Blob linAlgK32[2][4][3] = { { PORT_CONV(PortConvLinAlgK32, In224),
			PORT_CONV(PortConvLinAlgK32, Stride2In112), PORT_CONV(PortConvLinAlgK32, In64),
			PORT_CONV(PortConvLinAlgK32, Stride2In32) }, { PORT_CONV(PortConvLinAlgK32Rtx50, In224),
			PORT_CONV(PortConvLinAlgK32Rtx50, Stride2In112), PORT_CONV(PortConvLinAlgK32Rtx50, In64),
			PORT_CONV(PortConvLinAlgK32Rtx50, Stride2In32) } };
		static constexpr Blob rdna3[4][3] = { PORT_CONV(PortConvRdna3, In224), PORT_CONV(PortConvRdna3, Stride2In112),
			PORT_CONV(PortConvRdna3, In64), PORT_CONV(PortConvRdna3, Stride2In32) };
#ifdef WMMA_EMULATION
		static constexpr Blob rdna3Emu[4][3] = { PORT_CONV(PortConvRdna3Emu, In224),
			PORT_CONV(PortConvRdna3Emu, Stride2In112), PORT_CONV(PortConvRdna3Emu, In64),
			PORT_CONV(PortConvRdna3Emu, Stride2In32) };
		static constexpr Blob linAlgK32Emu[2][4][3] = { { PORT_CONV(PortConvLinAlgK32Emu, In224),
			PORT_CONV(PortConvLinAlgK32Emu, Stride2In112), PORT_CONV(PortConvLinAlgK32Emu, In64),
			PORT_CONV(PortConvLinAlgK32Emu, Stride2In32) }, { PORT_CONV(PortConvLinAlgK32EmuRtx50, In224),
			PORT_CONV(PortConvLinAlgK32EmuRtx50, Stride2In112), PORT_CONV(PortConvLinAlgK32EmuRtx50, In64),
			PORT_CONV(PortConvLinAlgK32EmuRtx50, Stride2In32) } };
#endif
#undef PORT_CONV
		if (path == Path::LinAlg)
		{
			switch (WaveMatrix::LinAlg())
			{
			case WaveMatrix::LinAlgShape::M16K32N8:
				return linAlgK32[int(WaveMatrix::Tuning())][int(kind)][sizeClass];
#ifdef WMMA_EMULATION
			case WaveMatrix::LinAlgShape::M16K32N8Emulated:
				return linAlgK32Emu[int(WaveMatrix::Tuning())][int(kind)][sizeClass];
#endif
			default:
				return linAlg[int(kind)][sizeClass];
			}
		}
		if (path == Path::CooperativeMatrix)
			return { CoopConv(kind, sizeClass).blob, CoopConv(kind, sizeClass).size };
		if (path == Path::DotProduct)
			return { DotConv(kind, sizeClass).blob, DotConv(kind, sizeClass).size };
		switch (WaveMatrix::Layout())
		{
		case WaveMatrix::AmdLayout::Rdna3:
			return rdna3[int(kind)][sizeClass];
#ifdef WMMA_EMULATION
		case WaveMatrix::AmdLayout::Rdna3Emulated:
			return rdna3Emu[int(kind)][sizeClass];
#endif
		default:
			return ags[int(kind)][sizeClass];
		}
	}

	// LinAlg's refinement input kernel for the matrices found
	Blob LinAlgRefineIn()
	{
		switch (WaveMatrix::LinAlg())
		{
		case WaveMatrix::LinAlgShape::M16K32N8:
			return B(PortRefineInLinAlgK32);
#ifdef WMMA_EMULATION
		case WaveMatrix::LinAlgShape::M16K32N8Emulated:
			return B(PortRefineInLinAlgK32Emu);
#endif
		default:
			return B(PortRefineInLinAlg);
		}
	}

	// The AMD intrinsics' refinement input kernel for the register layout found
	Blob RefineInBlob()
	{
		switch (WaveMatrix::Layout())
		{
		case WaveMatrix::AmdLayout::Rdna3:
			return B(PortRefineInRdna3);
#ifdef WMMA_EMULATION
		case WaveMatrix::AmdLayout::Rdna3Emulated:
			return B(PortRefineInRdna3Emu);
#endif
		default:
			return B(PortRefineInAgs);
		}
	}

	// The U-Net's kernels per size class and layer
	const PortUNetVariant (*UNetVariants(Path path))[12]
	{
		if (path == Path::LinAlg)
		{
			switch (WaveMatrix::LinAlg())
			{
			case WaveMatrix::LinAlgShape::M16K32N8:
				return WaveMatrix::Tuning() == WaveMatrix::LinAlgTuning::Rtx50 ? PortUNetLinAlgK32Rtx50Layers :
					PortUNetLinAlgK32Layers;
#ifdef WMMA_EMULATION
			case WaveMatrix::LinAlgShape::M16K32N8Emulated:
				return WaveMatrix::Tuning() == WaveMatrix::LinAlgTuning::Rtx50 ? PortUNetLinAlgK32EmuRtx50Layers :
					PortUNetLinAlgK32EmuLayers;
#endif
			default:
				return PortUNetLinAlgLayers;
			}
		}
		if (path == Path::CooperativeMatrix)
		{
			switch (port.matrixLayout)
			{
			case MatrixLayout::Rdna3:
				return PortUNetCoopRdna3Layers;
#ifdef WMMA_EMULATION
			case MatrixLayout::Rdna3Emulated:
				return PortUNetCoopRdna3EmuLayers;
#endif
			default:
				return PortUNetCoopLayers;
			}
		}

		switch (WaveMatrix::Layout())
		{
		case WaveMatrix::AmdLayout::Rdna3:
			return PortUNetRdna3Layers;
#ifdef WMMA_EMULATION
		case WaveMatrix::AmdLayout::Rdna3Emulated:
			return PortUNetRdna3EmuLayers;
#endif
		default:
			return PortUNetAgsLayers;
		}
	}

	// PortUNetConvDot.comp's (and .hlsl's) groups along x for outW x outH output pixels (its header comment)
	uint32_t UNetDotGroups(const PortUNetDotVariant& v, uint32_t outW, uint32_t outH)
	{
		const auto up = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
		const uint32_t threads = v.LANES * v.WAVES / (v.OSPLIT * v.BSPLIT);
		if (v.TW)
		{
			const uint32_t tileW = v.patch ? v.TW * v.PX : v.TW, tileH = v.patch ? threads / v.TW : threads * v.PX / v.TW;
			return up(outW, tileW) * up(outH, tileH);
		}
		return v.patch ? up(up(outW, v.PX) * outH, threads) : up(outW * outH, threads * v.PX);
	}

	// Moves the port to a device. Its kernels come from the worker as they're needed (Ready)
	bool Prepare(ID3D12Device* device)
	{
		if (port.device == device)
			return !port.failed;

		port = Port{};
		port.device = device;
		generation++;
		port.increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		// The dot product kernels: SPIR-V on D3D12OnVk, DXIL on the others, of the device's subgroup or wave size
		port.dxilDots = !D3D12OnVk::IsDevice(device);
		port.dotTable = (port.dxilDots ? WaveMatrix::DotWaveSize() : D3D12OnVk::DotSubgroupSize(device)) == 64;
		if (!(port.magic = CreateBuffer(4096)))
		{
			port.failed = true;
			Log::Error("Network port: creating its buffers failed, XeFG's shaders run");
		}

		return !port.failed;
	}

	// XeFG's descriptor for register reg of type type in the captured dispatch
	D3D12_GPU_DESCRIPTOR_HANDLE Descriptor(const Capture& c, D3D12_DESCRIPTOR_RANGE_TYPE type, UINT reg)
	{
		for (UINT i = 0; i < c.shader->params.size(); i++)
		{
			const auto& p = c.shader->params[i];
			auto arg = c.args.find(i);
			if (p.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE || arg == c.args.end())
				continue;
			for (const auto& r : p.ranges)
				if (r.type == type && r.space == 0 && reg >= r.base && reg - r.base < r.count)
					return { arg->second.value + uint64_t(r.offset + reg - r.base) * port.increment };
		}
		return { 0 };
	}

	constexpr auto Srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	constexpr auto Uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;

	// XeFG's root constants (b0, or another register) of the captured dispatch
	const std::vector<uint32_t>* Constants(const Capture& c, UINT reg = 0)
	{
		for (UINT i = 0; i < c.shader->params.size(); i++)
		{
			const auto& p = c.shader->params[i];
			auto arg = c.args.find(i);
			if (p.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && p.reg == reg && p.space == 0 && arg != c.args.end())
				return &arg->second.constants;
		}
		return nullptr;
	}

	// XeFG's root constants of every captured dispatch, at least count words each
	bool AllConstants(const std::vector<Capture>& c, const std::vector<uint32_t>* (&k)[Layers], const uint32_t (&count)[Layers])
	{
		for (uint32_t i = 0; i < Layers; i++)
			if (k[i] = Constants(c[i]); !k[i] || k[i]->size() < count[i])
				return false;
		return true;
	}

	void UavBarrier(ID3D12GraphicsCommandList* list)
	{
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		barrier(list, 1, &b);
	}

	void Use(ID3D12GraphicsCommandList* list, const Kernel& kernel)
	{
		setRootSignature(list, kernel.rootSignature.Get());
		setPipelineState(list, kernel.pso.Get());
	}

	// The cooperative matrices of list's device have the kernels' layout. Until the self-test has answered they don't:
	// it's recorded into list once its kernel is there, and read on a later recording, when the GPU has run it
	bool MatricesTested(ID3D12GraphicsCommandList* list)
	{
		std::scoped_lock guard(lock);
		ComPtr<ID3D12Device> device;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()))
			return false;

		constexpr uint32_t Words = 33, Sentinel = 0xD0E5 | 32 << 16, WaitFrames = 240;
		if (port.matrixTest == MatrixTest::NotRun && Ready(device.Get(), { B(PortMatrixSelfTest) }))
		{
			D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
			D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
				D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
			// Only D3D12OnVk takes a shader's writes into mapped memory, and only it has cooperative matrices
			if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
				nullptr, IID_PPV_ARGS(&port.matrixTestOut))))
			{
				port.matrixTest = MatrixTest::Failed;
				Log::Error("Network port: creating the matrix self-test's buffer failed, XeFG's shaders run");
				return false;
			}

			Use(list, K(PortMatrixSelfTest));
			setUav(list, 0, port.matrixTestOut->GetGPUVirtualAddress());
			dispatch(list, 1, 1, 1);
			UavBarrier(list);
			port.matrixTest = MatrixTest::Recorded;
		}
		else if (port.matrixTest == MatrixTest::Recorded)
		{
			const uint32_t* words = nullptr;
			if (FAILED(port.matrixTestOut->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint32_t**>(&words)))))
				words = nullptr;

			if (words && words[Words - 1] == Sentinel)
			{
				const auto all = [words](uint32_t code)
					{ return std::all_of(words, words + Words - 1, [code](uint32_t w) { return w >> 16 == code; }); };
				const bool rdna4 = all(0x600D), rdna3 = all(0x600E), ok = rdna4 || rdna3;
				port.matrixTest = ok ? MatrixTest::Passed : MatrixTest::Failed;
				port.matrixLayout = rdna3 ? MatrixLayout::Rdna3 : MatrixLayout::Rdna4;
#ifdef WMMA_EMULATION
				char setting[8]{};
				if (rdna4 && GetEnvironmentVariableA("DLSSG_TO_XEFG_COOP_RDNA3_EMU", setting, sizeof(setting)) &&
					setting[0] == '1')
					port.matrixLayout = MatrixLayout::Rdna3Emulated;
#endif
				if (ok)
					Log::Info("Network port: cooperative matrices have the kernels' {} layout",
						port.matrixLayout == MatrixLayout::Rdna4 ? "RDNA4" :
						port.matrixLayout == MatrixLayout::Rdna3 ? "RDNA3" : "RDNA3 (emulated by shuffles)");
				else
					Log::Warn("Network port: cooperative matrices have another layout ({:08X} {:08X} .. {:08X}), XeFG's "
						"shaders run", words[0], words[1], words[31]);
			}
			else if (!words || ++port.matrixTestFrames > WaitFrames)
			{
				port.matrixTest = MatrixTest::Failed;
				Log::Warn("Network port: the cooperative matrix self-test never answered, XeFG's shaders run");
			}
		}

		return port.matrixTest == MatrixTest::Passed;
	}

	// halo: rows of zeros around the image (the U-Net's pooling convs read 2 past it)
	bool EnsureTensor(Tensor& t, uint32_t width, uint32_t height, uint32_t channels, uint32_t halo = 2)
	{
		if (t.buffer && t.width == width && t.height == height && t.channels == channels && t.rows == height + halo)
			return true;
		if (t.buffer)
			port.retired.push_back(std::move(t.buffer));
		t = { nullptr, width, height, channels, (width + 15) / 16 * 16 + 18, height + halo };
		// The tail takes the reads of pixels past the image and the convs' stores of lanes outside it
		t.buffer = CreateBuffer(uint64_t(channels / 16) * t.rows * t.padded * 16 + 65536);
		return t.buffer != nullptr;
	}

	// One repacking dispatch (PortCoarse.hlsl KIND 10..15): count threads, XeFG's buffers t0 / t1 -> out
	void Repack(ID3D12GraphicsCommandList* list, const Kernel& kernel, ID3D12Resource* out, uint32_t count,
		uint32_t cout, uint32_t chunks, uint32_t group, D3D12_GPU_DESCRIPTOR_HANDLE t0, D3D12_GPU_DESCRIPTOR_HANDLE t1 = {})
	{
		Use(list, kernel);
		const uint32_t constants[4] = { count, cout, chunks, group };
		setConstants(list, 0, 4, constants, 0);
		setTable(list, 1, t0);
		setTable(list, 2, t1.ptr ? t1 : t0);
		setUav(list, 3, out->GetGPUVirtualAddress());
		dispatch(list, (count + 63) / 64, 1, 1);
	}

	// A layer's buffers; the ones it had (another weight layout's) may still be in flight
	bool CreateLayer(Part& part, uint32_t i, uint64_t weightBytes, uint64_t paramBytes)
	{
		if (part.weights[i])
			port.retired.push_back(std::move(part.weights[i]));
		if (part.params[i])
			port.retired.push_back(std::move(part.params[i]));
		part.weights[i] = CreateBuffer(weightBytes);
		part.params[i] = CreateBuffer(paramBytes);
		return part.weights[i] && part.params[i];
	}

	// Whether part's weights are repacked for path's kernels: the LinAlg 16x32x8 ones take other tiles than the rest
	bool Repacked(const Part& part, Path path)
	{
		return part.repacked && part.k32 == K32(path);
	}

	// The repacked buffers are read-only from here on: after each ExecuteCommandLists they decay to common and get
	// promoted on reads
	void ToRead(ID3D12GraphicsCommandList* list, Part& part, bool k32)
	{
		part.k32 = k32;
		// The CUDA kernels' weights are made from these
		part.cudaRepacked = false;
		part.cudaWaited = 0;
		std::vector<D3D12_RESOURCE_BARRIER> barriers;
		for (uint32_t i = 0; i < UNetLayers; i++)
			for (ID3D12Resource* r : { part.weights[i].Get(), part.params[i].Get() })
				if (r)
				{
					D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
					b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
						D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
					barriers.push_back(b);
				}
		barrier(list, UINT(barriers.size()), barriers.data());
		part.repacked = true;
	}

	// One of the port's 3x3 convs (PortConv.hlsl, PortConvDot.comp / .hlsl) from tensor src to dst, UAV barrier after it
	void RecordConv(ID3D12GraphicsCommandList* list, Path path, const Kernel& kernel, const ConvConfig& cfg,
		const Tensor& src, const Tensor& dst, ID3D12Resource* weights, ID3D12Resource* params, uint32_t posScale,
		uint32_t shifts, uint32_t clamp)
	{
		Use(list, kernel);
		const bool dot = path == Path::DotProduct;
		const uint32_t unitsX = dot ? 0 : ((dst.width + 15) / 16 + cfg.MT - 1) / cfg.MT;
		const uint32_t k[12] = { dst.width, dst.height, dst.padded, posScale, shifts, unitsX, src.height, src.padded,
			clamp, 0, 0, 0 };
		setConstants(list, 0, 12, k, 0);
		setUav(list, 1, src.buffer->GetGPUVirtualAddress());
		setSrv(list, 2, weights->GetGPUVirtualAddress());
		setSrv(list, 3, params->GetGPUVirtualAddress());
		setUav(list, 4, dst.buffer->GetGPUVirtualAddress());
		if (path == Path::AmdIntrinsics)
			setUav(list, 5, port.magic->GetGPUVirtualAddress());
		if (dot)
		{
			// Pixels of the row-major image and OC output channels per group
			const uint32_t pixels = cfg.LANES * cfg.WAVES / cfg.KSPLIT * cfg.PX;
			dispatch(list, (dst.width * dst.height + pixels - 1) / pixels, dst.channels / cfg.OC, 1);
		}
		else
		{
			const uint32_t perGroup = cfg.WAVES / cfg.KSPLIT;
			dispatch(list, (unitsX * dst.height + perGroup - 1) / perGroup, dst.channels / 16 / cfg.NT, 1);
		}
		UavBarrier(list);
	}

	// What recording a part gave. Failed: nothing recorded that matters, XeFG's dispatches run and the part is off.
	// NotReady: the same for this frame only (kernels are still being created)
	enum class Result { Failed, NotReady, Done };

	// ---- The convs on CUDA kernels (Path::Cuda, NvCuda.h): shaders/PortCuda.cu's, with tensors and weights in layouts
	// of their own (shaders/PortCudaLayout.h). A part's other kernels stay the DXIL ones the dot product path has, so
	// a flow net's first tensor is converted for its convs and their outputs the head reads converted back, and the
	// U-Net's ends copy XeFG's textures (shaders/PortCudaCopy.hlsl) ----

	// Where a CUDA kernel reaches a buffer, for its arguments. A D3D12OnVk device's root descriptors take another
	// address, GetGPUVirtualAddress's
	uint64_t Address(const ComPtr<ID3D12Resource>& buffer) { return NvCuda::Address(buffer.Get()); }
	uint64_t Address(const Tensor& t) { return Address(t.buffer); }

	const CudaPick& Pick(CudaLayer layer, int sizeClass)
	{
		// By what the kernels the driver picked are built for: Ada's (sm_89) take Ampere's picks
		const CudaFamily family = port.cudaSm < 80 ? CudaFamily::Turing : port.cudaSm < 100 ? CudaFamily::Ampere
			: CudaFamily::Blackwell;
		for (const auto& pick : CudaPicks)
			if (pick.family == family && pick.layer == layer && pick.sizeClass == sizeClass)
				return pick;
		return CudaPicks[0];
	}

	// A tensor of the CUDA kernels: rows x padded pixels of channels bytes, the image at (1, 1), zeros around it
	bool EnsurePm(Tensor& t, uint32_t width, uint32_t height, uint32_t channels)
	{
		if (t.buffer && t.width == width && t.height == height && t.channels == channels)
			return true;
		if (t.buffer)
			port.retired.push_back(std::move(t.buffer));
		t = { nullptr, width, height, channels, (width + 15) / 16 * 16 + 18, height + 4 };
		t.buffer = CreateBuffer(PortCuda::TensorBytes(t.padded, t.rows, channels));
		return t.buffer != nullptr;
	}

	// A launch of a created kernel, UAV barrier after it. NVAPI gets the list without the port looking on: what it
	// calls on it isn't XeFG's. D3D12OnVk records its launch with barriers of its own around it
	bool Launch(ID3D12GraphicsCommandList* list, const CudaSpec& spec, const PortCuda::Launch& launch)
	{
		auto& arguments = port.cudaArguments.emplace_back();
		std::copy_n(launch.args, launch.count, arguments.begin());
		if (port.cudaArguments.size() > 4096)
			port.cudaArguments.pop_front();

		Recording* const suspended = std::exchange(recording, nullptr);
		const bool ok = NvCuda::Launch(list, K(Key(spec)).cuda, launch.gridX, launch.gridY, { arguments.data(), launch.count });
		recording = suspended;
		UavBarrier(list);
		if (!ok && !port.cudaFailed)
		{
			port.cudaFailed = true;
			Log::Error("Network port: the driver refused the launch of the CUDA kernel {}, the CUDA kernels stay off",
				spec.name);
		}
		return ok;
	}

	// The CUDA kernels run on list's device and give the right answer (shaders/PortCuda.cu selftest: buffers reached
	// by their addresses, the matrix multiply's registers where the kernels expect them). Until that is known they
	// don't: the test is recorded into list once its kernels are there, its answer copied and read on later
	// recordings, when the GPU has run it
	bool CudaTested(ID3D12GraphicsCommandList* list)
	{
		std::scoped_lock guard(lock);
		ComPtr<ID3D12Device> device;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()) || port.cudaFailed)
			return false;

		// Recordings between the steps: several go into one command list, which the GPU runs after the last of them
		constexpr uint32_t Between = 8, WaitFrames = 240;
		if (port.cudaTest == CudaTest::NotRun && Ready(device.Get(), { C(CudaTestFill), C(CudaTestRun) }))
		{
			D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
			D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
				D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
			port.cudaTestData = CreateBuffer(4096);
			port.cudaTestOut = CreateBuffer(4096);
			if (!port.cudaTestData || !port.cudaTestOut || FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
				&desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&port.cudaTestReadback))))
			{
				port.cudaTest = CudaTest::Failed;
				Log::Error("Network port: creating the CUDA self-test's buffers failed, XeFG's shaders run");
				return false;
			}

			PortCuda::Launch fill{ 1, 1, 1 }, test{ 1, 1, 2 };
			fill.args[0] = test.args[0] = Address(port.cudaTestData);
			test.args[1] = Address(port.cudaTestOut);
			if (!test.args[0] || !test.args[1])
			{
				port.cudaTest = CudaTest::Failed;
				Log::Error("Network port: the device gives no addresses of buffers for CUDA kernels, XeFG's shaders run");
				return false;
			}

			const bool recorded = Launch(list, CudaTestFill, fill) && Launch(list, CudaTestRun, test);
			port.cudaTest = recorded ? CudaTest::Recorded : CudaTest::Failed;
			port.cudaTestFrames = 0;
		}
		else if (port.cudaTest == CudaTest::Recorded && ++port.cudaTestFrames >= Between)
		{
			list->CopyBufferRegion(port.cudaTestReadback.Get(), 0, port.cudaTestOut.Get(), 0, PortCuda::SelfTestWords * 4);
			port.cudaTest = CudaTest::Copied;
			port.cudaTestFrames = 0;
		}
		else if (port.cudaTest == CudaTest::Copied && ++port.cudaTestFrames >= Between)
		{
			const uint32_t* words = nullptr;
			const D3D12_RANGE range{ 0, PortCuda::SelfTestWords * 4 };
			if (FAILED(port.cudaTestReadback->Map(0, &range, reinterpret_cast<void**>(const_cast<uint32_t**>(&words)))))
				words = nullptr;

			if (words && words[128] >> 16 == 0xC0DA)
			{
				uint32_t sm = 0;
				const bool ok = PortCuda::SelfTestPasses(words, sm);
				port.cudaTest = ok ? CudaTest::Passed : CudaTest::Failed;
				port.cudaSm = sm;
				if (ok)
					Log::Info("Network port: the CUDA kernels (built for sm_{}) give the right answer", sm);
				else
					Log::Warn("Network port: the CUDA kernels (sm_{}) give another answer than expected ({:08X} {:08X} .. "
						"{:08X}), XeFG's shaders run", sm, words[0], words[1], words[127]);
			}
			else if (!words || port.cudaTestFrames > WaitFrames)
			{
				port.cudaTest = CudaTest::Failed;
				Log::Warn("Network port: the CUDA self-test never answered, XeFG's shaders run");
			}

			if (words)
			{
				const D3D12_RANGE none{};
				port.cudaTestReadback->Unmap(0, &none);
			}
		}

		return port.cudaTest == CudaTest::Passed;
	}

	// Something of the CUDA path failed on this device, where it stays off. NotReady: the part at hand runs XeFG's own
	// shaders, whatever of it was recorded so far only wrote the port's own buffers
	Result CudaOff(const char* what)
	{
		if (!port.cudaFailed)
		{
			port.cudaFailed = true;
			Log::Error("Network port: {} failed, the CUDA kernels stay off", what);
		}
		return Result::NotReady;
	}

	// Whether the port's own repack of part, which the CUDA kernels' repack reads the output of, ran long enough ago
	// for the GPU to have surely run it: the two are recorded several recordings apart, so that weights made once
	// don't hang on how a Dispatch and a launch are ordered within one command list
	bool CudaRepackDue(Part& part)
	{
		constexpr uint32_t Recordings = 8;
		return part.cudaRepacked || part.cudaWaited++ >= Recordings;
	}

	// A conv's weights and params for the CUDA kernels, from the port's own (RepackCoarse, RepackRefine, RepackUNet).
	// ordered: its input tensor is one a CUDA kernel wrote; split: the params are the U-Net's
	struct CudaLayerShape
	{
		uint32_t i, cin, cout;
		bool ordered, split;
	};

	bool RepackCuda(ID3D12GraphicsCommandList* list, Part& part, std::span<const CudaLayerShape> layers)
	{
		UavBarrier(list);
		for (const auto& l : layers)
		{
			// The ones it had may still be in flight
			if (part.cudaWeights[l.i])
				port.retired.push_back(std::move(part.cudaWeights[l.i]));
			if (part.cudaParams[l.i])
				port.retired.push_back(std::move(part.cudaParams[l.i]));
			part.cudaWeights[l.i] = CreateBuffer(PortCuda::WeightBytes(l.cin, l.cout, port.cudaSm));
			part.cudaParams[l.i] = CreateBuffer(l.cout * 8);
			if (!part.cudaWeights[l.i] || !part.cudaParams[l.i])
				return false;
			if (!Launch(list, CudaRepackW, PortCuda::RepackWeights(l.cin, l.cout, l.ordered, port.cudaSm,
					Address(part.weights[l.i]), Address(part.cudaWeights[l.i]), CudaRepackW.warps)) ||
				!Launch(list, CudaRepackP, PortCuda::RepackParams(l.cout, l.split, Address(part.params[l.i]),
					Address(part.cudaParams[l.i]), CudaRepackP.warps)))
				return false;
		}
		part.cudaRepacked = true;
		return true;
	}

	// A flow net's seven convs (its layers 1 to 7, the first of them strided, cin -> cout channels, then cout -> cout)
	// on CUDA kernels: tensors[0] -> pm[0] -> the convs through pm[1 .. 7] -> tensors[1] and tensors[7], which the
	// head reads. k, c: XeFG's constants and captured dispatches of the layers
	bool EnsureFlowPm(Part& part, uint32_t cin, uint32_t cout)
	{
		const auto& t = part.tensors;
		if (!EnsurePm(part.pm[0], t[0].width, t[0].height, cin))
			return false;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsurePm(part.pm[i], t[1].width, t[1].height, cout))
				return false;
		return true;
	}

	bool RepackCudaFlow(ID3D12GraphicsCommandList* list, Part& part, uint32_t cin, uint32_t cout)
	{
		CudaLayerShape layers[7];
		for (uint32_t i = 1; i < 8; i++)
			layers[i - 1] = { i, i == 1 ? cin : cout, cout, i != 1, false };
		return RepackCuda(list, part, layers);
	}

	// False: a launch was refused
	bool RecordCudaFlow(ID3D12GraphicsCommandList* list, Part& part, const CudaPick& down, const CudaPick& same, uint32_t cin,
		const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c)
	{
		const auto& t = part.tensors;
		const auto& pm = part.pm;
		const uint32_t w = t[1].width, h = t[1].height, cout = t[1].channels;
		if (!Launch(list, CudaToPm, PortCuda::Convert(false, t[0].width, t[0].height, cin, t[0].padded, t[0].rows, pm[0].padded,
			Address(t[0]), Address(pm[0]), CudaToPm.warps)))
			return false;
		for (uint32_t i = 1; i < 8; i++)
		{
			const CudaPick& pick = i == 1 ? down : same;
			if (!Launch(list, pick.spec, PortCuda::Conv(*pick.variant, w, h, pm[i - 1].padded, pm[i].padded, Address(pm[i - 1]),
				Address(part.cudaWeights[i]), Address(part.cudaParams[i]), Address(pm[i]),
				pick.spec.warps, pick.pl, { (*k[i])[9], (*k[i])[10], int32_t(c[i].shader->clamp), 0 })))
				return false;
		}
		for (const uint32_t i : { 1u, 7u })
			if (!Launch(list, CudaFromPm, PortCuda::Convert(true, w, h, cout, t[i].padded, t[i].rows, pm[i].padded, Address(pm[i]),
				Address(t[i]), CudaFromPm.warps)))
				return false;
		return true;
	}

	// XeFG's weights of the coarse net -> the port's layouts, on the GPU, once, in the game's list ahead of the chain
	bool RepackCoarse(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c, bool k32)
	{
		auto& part = port.coarse;
		for (uint32_t i = 0; i < Layers; i++)
		{
			const auto& l = c[i];
			const auto w = Descriptor(l, Srv, i == 8 ? 2 : 1);
			const auto bias = Descriptor(l, Srv, i == 8 ? 3 : 2);
			const auto neg = Descriptor(l, Srv, 3);
			if (!w.ptr || !bias.ptr || (i < 8 && !neg.ptr))
				return false;

			const uint32_t cout = i == 0 ? 128 : i == 8 ? 20 : 224, chunks = i == 1 ? 7 : 14;
			// The 3x3 convs' tiles: 9 taps of 16 bytes per chunk and output channel, or (k32) 6 steps of 32
			const uint64_t weightBytes = i == 0 ? 128 * 9 * 4 : i == 8 ? 20 * 56 * 4 :
				uint64_t(cout) * chunks * (k32 ? 6 * 32 : 9 * 16);
			if (!CreateLayer(part, i, weightBytes, i == 8 ? 20 * 4 : cout * 8))
				return false;

			const uint32_t dwords = uint32_t(weightBytes / 4);
			if (i == 0)
				Repack(list, K(PortRepack6468), part.weights[i].Get(), dwords, cout, 0, 0, w);
			else if (i == 8)
				Repack(list, K(PortRepackHead), part.weights[i].Get(), dwords, cout, 0, 0, w);
			else
				Repack(list, k32 ? K(PortRepackConvK32) : K(PortRepackConv), part.weights[i].Get(), dwords, cout, chunks,
					8, w);

			if (i == 8)
				Repack(list, K(PortRepackHeadBias), part.params[i].Get(), 20, 20, 0, 0, bias);
			else
				Repack(list, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
		}
		ToRead(list, part, k32);
		return true;
	}

	// The captured coarse net, the port's way. Failed: nothing recorded
	Result RecordCoarse(Recording& r)
	{
		// Before any descriptor offset: it sets the descriptor size
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()))
			return Result::Failed;

		const auto& c = r.captured;
		const std::vector<uint32_t>* k[Layers];
		const auto features = Descriptor(c[0], Srv, 0);
		const auto flow = Descriptor(c[8], Uav, 0);
		if (!AllConstants(c, k, { 12, 11, 11, 11, 11, 11, 11, 11, 9 }) || !features.ptr || !flow.ptr)
			return Result::Failed;

		const auto& k0 = *k[0];
		const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
		const int sizeClass = CoarseSizeClass(w1);
		const bool cuda = r.path == Path::Cuda;
		const CudaPick* const pickDown = cuda ? &Pick(CudaLayer::CoarseDown, sizeClass) : nullptr;
		const CudaPick* const pickConv = cuda ? &Pick(CudaLayer::CoarseConv, sizeClass) : nullptr;
		const Blob convDown = cuda ? C(pickDown->spec) : ConvBlob(r.path, ConvKind::Stride2In112, sizeClass);
		const Blob conv = cuda ? C(pickConv->spec) : ConvBlob(r.path, ConvKind::In224, sizeClass);
		const bool k32 = K32(r.path);
		std::vector<Blob> wanted = { B(PortCoarseIn), B(PortCoarseHead), B(PortRepack6468),
			k32 ? B(PortRepackConvK32) : B(PortRepackConv), B(PortRepackParams), B(PortRepackHead),
			B(PortRepackHeadBias), convDown, conv };
		if (cuda)
			wanted.insert(wanted.end(), { C(CudaToPm), C(CudaFromPm), C(CudaRepackW), C(CudaRepackP) });
		if (!Ready(device.Get(), wanted))
			return Result::NotReady;

		auto& part = port.coarse;
		auto& t = part.tensors;
		if (!EnsureTensor(t[0], w0, h0, 128))
			return Result::Failed;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsureTensor(t[i], w1, h1, 224))
				return Result::Failed;
		// The stride 2 conv reads 112 of the first tensor's 128 channels
		if (cuda && (port.cudaFailed || !EnsureFlowPm(part, 112, 224)))
			return CudaOff("creating the CUDA kernels' tensors");

		auto list = r.list;
		if (!Repacked(part, r.path) && !RepackCoarse(list, c, k32))
			return Result::Failed;
		if (cuda && !CudaRepackDue(part))
			return Result::NotReady;
		if (cuda && !part.cudaRepacked && !RepackCudaFlow(list, part, 112, 224))
			return CudaOff("repacking the weights for the CUDA kernels");

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): coarse flow net {}x{} -> {}x{} -> {}x{} on the port's kernels",
				PathName(r.path), k0[2], k0[3], w0, h0, w1, h1);
		}

		UavBarrier(list);

		// 6468: features + t -> 128 channels
		Use(list, K(PortCoarseIn));
		const uint32_t c0[12] = { w0, h0, t[0].padded, k0[9], k0[10], k0[2], k0[3], k0[6], k0[7], k0[11],
			c[0].shader->clamp, 0 };
		setConstants(list, 0, 12, c0, 0);
		setTable(list, 1, features);
		setSrv(list, 2, part.weights[0]->GetGPUVirtualAddress());
		setSrv(list, 3, part.params[0]->GetGPUVirtualAddress());
		setUav(list, 4, t[0].buffer->GetGPUVirtualAddress());
		dispatch(list, (w0 * h0 + 63) / 64, 128 / 16, 1);
		UavBarrier(list);

		// 11764 and 12068 x6: 3x3 convs on wave matrices, dot products or CUDA kernels
		if (cuda && !RecordCudaFlow(list, part, *pickDown, *pickConv, 112, k, c))
			return CudaOff("a launch");
		for (uint32_t i = 1; i < 8 && !cuda; i++)
			RecordConv(list, r.path, K(i == 1 ? convDown.data : conv.data),
				Config(r.path, i == 1 ? ConvKind::Stride2In112 : ConvKind::In224, sizeClass), t[i - 1], t[i],
				part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10], c[i].shader->clamp);

		// 6972: head on (last + first 224-channel tensor) -> XeFG's flow buffer
		const auto& kh = *k[8];
		Use(list, K(PortCoarseHead));
		const uint32_t ch[12] = { t[7].width, t[7].height, kh[2], kh[7], kh[8], t[7].padded, t[1].padded,
			c[8].shader->clamp, 0, 0, 0, 0 };
		setConstants(list, 0, 12, ch, 0);
		setUav(list, 1, t[7].buffer->GetGPUVirtualAddress());
		setUav(list, 2, t[1].buffer->GetGPUVirtualAddress());
		setSrv(list, 3, part.weights[8]->GetGPUVirtualAddress());
		setSrv(list, 4, part.params[8]->GetGPUVirtualAddress());
		setTable(list, 5, flow);
		dispatch(list, kh[2] / 2 * t[7].height, 1, 1);
		UavBarrier(list);
		return Result::Done;
	}

	// XeFG's weights of the refinement net's layers 0..7 -> the port's layouts (5860 reads XeFG's own)
	bool RepackRefine(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c, bool k32)
	{
		auto& part = port.refine;
		for (uint32_t i = 0; i < 8; i++)
		{
			const auto w = Descriptor(c[i], Srv, 1), bias = Descriptor(c[i], Srv, 2), neg = Descriptor(c[i], Srv, 3);
			if (!w.ptr || !bias.ptr || !neg.ptr)
				return false;

			const uint32_t cout = i == 0 ? 32 : 64, chunks = i == 1 ? 2 : 4;
			const uint64_t weightBytes = i == 0 ? cout * 10 * 8 : uint64_t(cout) * chunks * (k32 ? 6 * 32 : 9 * 16);
			// The 16x32x8 input kernel's last A row reads 16 bytes past 16432's weights
			if (!CreateLayer(part, i, weightBytes + (i == 0 ? 16 : 0), cout * 8))
				return false;

			if (i == 0)
				Repack(list, K(PortRepack16432), part.weights[i].Get(), uint32_t(weightBytes / 4), cout, 0, 0, w);
			else
				Repack(list, k32 ? K(PortRepackConvK32) : K(PortRepackConv), part.weights[i].Get(),
					uint32_t(weightBytes / 4), cout, chunks, 16, w);
			Repack(list, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
		}
		ToRead(list, part, k32);
		return true;
	}

	// The captured refinement net, the port's way. Failed: nothing recorded
	Result RecordRefine(Recording& r)
	{
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()))
			return Result::Failed;

		const auto& c = r.captured;
		const std::vector<uint32_t>* k[Layers];
		const auto flow = Descriptor(c[0], Srv, 0), features = Descriptor(c[0], Srv, 4);
		const auto headWeights = Descriptor(c[8], Srv, 2), headBias = Descriptor(c[8], Srv, 3);
		const auto out = Descriptor(c[8], Uav, 0);
		if (!AllConstants(c, k, { 12, 11, 11, 11, 11, 11, 11, 11, 9 }) || !flow.ptr || !features.ptr ||
			!headWeights.ptr || !headBias.ptr || !out.ptr)
			return Result::Failed;

		const auto& k0 = *k[0];
		const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
		for (uint32_t i = 2; i < 8; i++)
			if ((*k[i])[4] != w1 || (*k[i])[5] != h1)
				return Result::Failed;

		const int sizeClass = RefineSizeClass(w1);
		const bool k32 = K32(r.path);
		// The CUDA path's input layer is the dot product one
		const bool cuda = r.path == Path::Cuda, dotIn = r.path == Path::DotProduct || cuda;
		const Blob in = r.path == Path::LinAlg ? LinAlgRefineIn() : r.path == Path::CooperativeMatrix ? CoopRefineIn()
			: dotIn ? B(PortRefineInDot) : RefineInBlob();
		const CudaPick* const pickDown = cuda ? &Pick(CudaLayer::RefineDown, sizeClass) : nullptr;
		const CudaPick* const pickConv = cuda ? &Pick(CudaLayer::RefineConv, sizeClass) : nullptr;
		const Blob convDown = cuda ? C(pickDown->spec) : ConvBlob(r.path, ConvKind::Stride2In32, sizeClass);
		const Blob conv = cuda ? C(pickConv->spec) : ConvBlob(r.path, ConvKind::In64, sizeClass);
		std::vector<Blob> wanted = { B(PortRefineHead), B(PortRepack16432), k32 ? B(PortRepackConvK32) : B(PortRepackConv),
			B(PortRepackParams), in, convDown, conv };
		if (cuda)
			wanted.insert(wanted.end(), { C(CudaToPm), C(CudaFromPm), C(CudaRepackW), C(CudaRepackP) });
		if (!Ready(device.Get(), wanted))
			return Result::NotReady;

		auto& part = port.refine;
		auto& t = part.tensors;
		if (!EnsureTensor(t[0], w0, h0, 32))
			return Result::Failed;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsureTensor(t[i], w1, h1, 64))
				return Result::Failed;
		if (cuda && (port.cudaFailed || !EnsureFlowPm(part, 32, 64)))
			return CudaOff("creating the CUDA kernels' tensors");

		auto list = r.list;
		if (!Repacked(part, r.path) && !RepackRefine(list, c, k32))
			return Result::Failed;
		if (cuda && !CudaRepackDue(part))
			return Result::NotReady;
		if (cuda && !part.cudaRepacked && !RepackCudaFlow(list, part, 32, 64))
			return CudaOff("repacking the weights for the CUDA kernels");

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): refinement flow net {}x{} -> {}x{} on the port's kernels",
				PathName(r.path), w0, h0, w1, h1);
		}

		UavBarrier(list);

		// 16432: warped features + 1/4 flow + t -> 32 channels, on wave matrices or (one thread per pixel and 16
		// channels) dot products
		Use(list, K(in.data));
		uint32_t c0[16] = {};
		std::copy_n(k0.begin(), 12, c0);
		c0[12] = t[0].padded, c0[13] = (w0 + 15) / 16;
		setConstants(list, 0, 16, c0, 0);
		setTable(list, 1, flow);
		setTable(list, 2, features);
		setSrv(list, 3, part.weights[0]->GetGPUVirtualAddress());
		setSrv(list, 4, part.params[0]->GetGPUVirtualAddress());
		setUav(list, 5, t[0].buffer->GetGPUVirtualAddress());
		if (r.path == Path::AmdIntrinsics)
			setUav(list, 6, port.magic->GetGPUVirtualAddress());
		if (dotIn)
			dispatch(list, (w0 * h0 + 63) / 64, 32 / 16, 1);
		else
			dispatch(list, (c0[13] * h0 + 3) / 4, 1, 1);
		UavBarrier(list);

		// 20336 and 20832 x6
		if (cuda && !RecordCudaFlow(list, part, *pickDown, *pickConv, 32, k, c))
			return CudaOff("a launch");
		for (uint32_t i = 1; i < 8 && !cuda; i++)
			RecordConv(list, r.path, K(i == 1 ? convDown.data : conv.data),
				Config(r.path, i == 1 ? ConvKind::Stride2In32 : ConvKind::In64, sizeClass), t[i - 1], t[i],
				part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10], c[i].shader->clamp);

		// 5860: head on (last + first 64-channel tensor) -> XeFG's flow buffer
		const auto& kh = *k[8];
		Use(list, K(PortRefineHead));
		uint32_t ch[16] = {};
		std::copy_n(kh.begin(), (std::min)(kh.size(), size_t(12)), ch);
		// XeFG's threads: 8 x 8 per group of its dispatch
		const uint32_t gx = c[8].groups[0] * 8, gy = c[8].groups[1] * 8;
		ch[12] = t[7].padded, ch[13] = t[1].padded, ch[14] = h1, ch[15] = gx | gy << 16;
		setConstants(list, 0, 16, ch, 0);
		setUav(list, 1, t[7].buffer->GetGPUVirtualAddress());
		setUav(list, 2, t[1].buffer->GetGPUVirtualAddress());
		setTable(list, 3, headWeights);
		setTable(list, 4, headBias);
		setTable(list, 5, out);
		dispatch(list, (gx * (std::min)(kh[5] / 2, gy) * 4 + 63) / 64, 1, 1);
		UavBarrier(list);
		return Result::Done;
	}

	// The U-Net's layers: channels, kind, the layer whose output an up layer adds (-1: XeFG's input texture)
	enum class UNetKind : uint8_t { Pool, Conv, Up };

	struct UNetLayer
	{
		uint32_t cin, cout;
		UNetKind kind;
		int skip;
	};

	constexpr UNetLayer UNetDefs[UNetLayers] = {
		{ 16, 16, UNetKind::Pool, 0 }, { 16, 32, UNetKind::Pool, 0 }, { 32, 64, UNetKind::Pool, 0 },
		{ 64, 128, UNetKind::Pool, 0 }, { 128, 64, UNetKind::Conv, 0 }, { 64, 64, UNetKind::Up, 2 },
		{ 64, 32, UNetKind::Conv, 0 }, { 32, 32, UNetKind::Up, 1 }, { 32, 16, UNetKind::Conv, 0 },
		{ 16, 16, UNetKind::Up, 0 }, { 16, 16, UNetKind::Conv, 0 }, { 16, 16, UNetKind::Up, -1 },
	};

	// XeFG's U-Net weights -> the port's tiles, its scales and biases -> one buffer per layer (scale, then bias)
	bool RepackUNet(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c, bool k32)
	{
		auto& part = port.unet;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto w = Descriptor(c[i], Srv, 1), scale = Descriptor(c[i], Srv, 2), bias = Descriptor(c[i], Srv, 3);
			if (!w.ptr || !scale.ptr || !bias.ptr)
				return false;

			const auto& d = UNetDefs[i];
			const uint32_t dwords = d.cout * d.cin * (k32 ? 6 * 2 : 9) / 4;
			if (!CreateLayer(part, i, uint64_t(dwords) * 4, d.cout * 8))
				return false;

			Repack(list, k32 ? K(PortRepackUNetK32) : K(PortRepackUNet), part.weights[i].Get(), dwords, d.cout, d.cin, 0,
				w);
			Repack(list, K(PortRepackUNetParams), part.params[i].Get(), 2 * d.cout, d.cout, 0, 0, scale, bias);
		}
		ToRead(list, part, k32);
		return true;
	}

	// The captured U-Net on CUDA kernels (Path::Cuda): XeFG's input texture -> pm[UNetLayers], channels in order with
	// 0x80808080 added to every dword as XeFG's first layer reads them -> the twelve convs through pm[0 .. 11], an up
	// layer's input (pmUps) from the layer before it and its skip, which for the last one is the input's copy ->
	// XeFG's output texture
	Result RecordCudaUNet(Recording& r, ID3D12Device* device, const std::vector<Capture>& c, D3D12_GPU_DESCRIPTOR_HANDLE input,
		D3D12_GPU_DESCRIPTOR_HANDLE output, uint32_t W, uint32_t H, const uint32_t (&widths)[UNetLayers],
		const uint32_t (&heights)[UNetLayers], int sizeClass)
	{
		const CudaPick* picks[UNetLayers];
		std::vector<Blob> wanted = { B(PortRepackUNet), B(PortRepackUNetParams), B(PortCudaIn), B(PortCudaOut), C(CudaUp),
			C(CudaRepackW), C(CudaRepackP) };
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			picks[i] = &Pick(CudaLayer(uint32_t(CudaLayer::UNet0) + i), sizeClass);
			wanted.push_back(C(picks[i]->spec));
		}
		if (port.cudaFailed || !Ready(device, wanted))
			return Result::NotReady;

		auto& part = port.unet;
		auto& pm = part.pm;
		Tensor& copy = pm[UNetLayers];
		bool tensors = EnsurePm(copy, W, H, 16);
		for (uint32_t i = 0; i < UNetLayers && tensors; i++)
		{
			const auto& d = UNetDefs[i];
			tensors = EnsurePm(pm[i], widths[i], heights[i], d.cout) &&
				(d.kind != UNetKind::Up || EnsurePm(part.pmUps[i], widths[i], heights[i], d.cin));
		}
		if (!tensors)
			return CudaOff("creating the CUDA kernels' tensors");

		auto list = r.list;
		if (!Repacked(part, r.path) && !RepackUNet(list, c, false))
			return Result::Failed;
		if (!CudaRepackDue(part))
			return Result::NotReady;
		if (!part.cudaRepacked)
		{
			CudaLayerShape layers[UNetLayers];
			for (uint32_t i = 0; i < UNetLayers; i++)
				layers[i] = { i, UNetDefs[i].cin, UNetDefs[i].cout, i != 0, true };
			if (!RepackCuda(list, part, layers))
				return CudaOff("repacking the weights for the CUDA kernels");
		}

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): fusion U-Net {}x{} on the port's kernels", PathName(r.path), W, H);
		}

		UavBarrier(list);

		// The texture and the texels around it that the first conv's positions reach
		Use(list, K(PortCudaIn));
		const uint32_t ki[4] = { W, H, copy.padded, 0 };
		setConstants(list, 0, 4, ki, 0);
		setTable(list, 1, input);
		setUav(list, 2, copy.buffer->GetGPUVirtualAddress());
		dispatch(list, (W + 3 + 7) / 8, (H + 4 + 7) / 8, 1);
		UavBarrier(list);

		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			const Tensor* in = i ? &pm[i - 1] : &copy;
			if (d.kind == UNetKind::Up)
			{
				// The last one's skip is XeFG's input, as its copy holds it (mode 1)
				const Tensor& skip = d.skip < 0 ? copy : pm[d.skip];
				const Tensor& up = part.pmUps[i];
				if (!Launch(list, CudaUp, PortCuda::Up(up.width, up.height, d.cin, d.skip < 0 ? 1 : 0, in->padded, skip.padded,
					up.padded, Address(*in), Address(skip), Address(up), CudaUp.warps)))
					return CudaOff("a launch");
				in = &up;
			}

			// The layers before an up layer keep their sign (XeFG's 56280, 35316, 28764), the others are clamped at 0
			const int32_t lo = i == 6 || i == 8 || i == 10 ? -128 : 0;
			const CudaPick& pick = *picks[i];
			if (!Launch(list, pick.spec, PortCuda::Conv(*pick.variant, widths[i], heights[i], in->padded, pm[i].padded,
				Address(*in), Address(part.cudaWeights[i]), Address(part.cudaParams[i]), Address(pm[i]), pick.spec.warps,
				pick.pl, { 0, 0, 0, lo })))
				return CudaOff("a launch");
		}

		const Tensor& last = pm[UNetLayers - 1];
		Use(list, K(PortCudaOut));
		const uint32_t ko[4] = { W, H, last.padded, 0 };
		setConstants(list, 0, 4, ko, 0);
		setUav(list, 1, last.buffer->GetGPUVirtualAddress());
		setTable(list, 2, output);
		dispatch(list, (W + 7) / 8, (H + 7) / 8, 1);
		UavBarrier(list);
		return Result::Done;
	}

	// The captured U-Net, the port's way: XeFG's input texture (R81, half resolution, 16 channels) -> its output
	// texture, the 11 textures between them (read by nothing else) stay unwritten. Failed: nothing recorded
	Result RecordUNet(Recording& r)
	{
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()))
			return Result::Failed;

		const auto& c = r.captured;
		const auto input = Descriptor(c[0], Srv, 0), output = Descriptor(c[11], Uav, 0);
		const std::vector<uint32_t>* k[UNetLayers];
		for (uint32_t i = 0; i < UNetLayers; i++)
			if (k[i] = Constants(c[i]); !k[i] || k[i]->size() < 2)
				return Result::Failed;
		if (!input.ptr || !output.ptr)
			return Result::Failed;

		// Sizes from the input's: pooling halves (rounding up), up layers take their skip's; XeFG's constants hold each
		// layer's input size for the pooling ones and the output size for the others
		const uint32_t W = (*k[0])[0], H = (*k[0])[1];
		const int sizeClass = UNetSizeClass(W, H);
		const bool dot = r.path == Path::DotProduct;
		const auto& variants = UNetVariants(r.path)[sizeClass];
		const auto& dots = (port.dxilDots ? PortUNetDotDxilLayers : PortUNetDotLayers)[port.dotTable][sizeClass];
		// A layer's kernel, and whether it computes the up layer's input itself
		const auto blobOf = [&](uint32_t i)
			{ return dot ? Blob{ dots[i].blob, dots[i].size } : Blob{ variants[i].blob, variants[i].size }; };
		const auto fused = [&](uint32_t i) { return dot ? dots[i].fused : variants[i].fused; };
		auto& part = port.unet;
		auto& t = part.tensors;
		uint32_t widths[UNetLayers], heights[UNetLayers];
		uint32_t w = W, h = H;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			if (d.kind == UNetKind::Pool && ((*k[i])[0] != w || (*k[i])[1] != h))
				return Result::Failed;
			if (d.kind == UNetKind::Pool)
				w = (w + 1) / 2, h = (h + 1) / 2;
			else if (d.kind == UNetKind::Up)
				w = d.skip < 0 ? W : widths[d.skip], h = d.skip < 0 ? H : heights[d.skip];
			if (d.kind != UNetKind::Pool && ((*k[i])[0] != w || (*k[i])[1] != h))
				return Result::Failed;
			widths[i] = w, heights[i] = h;
		}

		if (r.path == Path::Cuda)
			return RecordCudaUNet(r, device.Get(), c, input, output, W, H, widths, heights, sizeClass);

		// The SPIR-V paths' up pass is PortUNetUp.comp
		const bool vulkan = r.path == Path::CooperativeMatrix || (dot && !port.dxilDots);
		if (port.rdna4 < 0)
			port.rdna4 = IsRdna4(device.Get());
		const bool quads = OwnShaders(Plugin::options.rdna4Shaders, port.rdna4 != 0, "DLSSG_TO_XEFG_QUAD_UPS");
		const Blob upKernel = vulkan ? quads ? B(PortUNetUpQuadCoop) : B(PortUNetUpCoop)
			: quads ? B(PortUNetUpQuad) : B(PortUNetUp);
		const Blob upTexKernel = vulkan ? quads ? B(PortUNetUpTexQuadCoop) : B(PortUNetUpTexCoop)
			: quads ? B(PortUNetUpTexQuad) : B(PortUNetUpTex);
		const bool k32 = K32(r.path);
		std::vector<Blob> wanted = { k32 ? B(PortRepackUNetK32) : B(PortRepackUNet), B(PortRepackUNetParams), upKernel,
			upTexKernel };
		for (uint32_t i = 0; i < UNetLayers; i++)
			wanted.push_back(blobOf(i));
		if (!Ready(device.Get(), wanted))
			return Result::NotReady;

		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			if (d.kind == UNetKind::Up && !fused(i) && !EnsureTensor(part.ups[i], widths[i], heights[i], d.cin, 4))
				return Result::Failed;
			if (i < UNetLayers - 1 && !EnsureTensor(t[i], widths[i], heights[i], d.cout, 4))
				return Result::Failed;
		}

		auto list = r.list;
		if (!Repacked(part, r.path) && !RepackUNet(list, c, k32))
			return Result::Failed;

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): fusion U-Net {}x{} on the port's kernels",
				PathName(r.path), W, H);
		}

		UavBarrier(list);

		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			const auto& v = variants[i];
			const Tensor* in = i > 0 ? &t[i - 1] : nullptr;
			const Tensor* skip = d.kind == UNetKind::Up && d.skip >= 0 ? &t[d.skip] : nullptr;

			if (d.kind == UNetKind::Up && !fused(i))
			{
				// skip + upsampled previous output -> the conv's input
				const Tensor& up = part.ups[i];
				Use(list, K((skip ? upKernel : upTexKernel).data));
				const uint32_t ku[12] = { up.width, up.height, up.padded, up.rows, in->padded, in->rows,
					skip ? skip->padded : 0, skip ? skip->rows : 0, 0, 0, 0, 0 };
				setConstants(list, 0, 12, ku, 0);
				setUav(list, 1, in->buffer->GetGPUVirtualAddress());
				setUav(list, 2, (skip ? skip : in)->buffer->GetGPUVirtualAddress());
				setUav(list, 3, up.buffer->GetGPUVirtualAddress());
				if (!skip)
					setTable(list, 4, input);
				// A thread per pixel, or per low-res one
				const uint32_t threads = quads ? (up.width + 1) / 2 * ((up.height + 1) / 2) : up.width * up.height;
				dispatch(list, (threads + 63) / 64, d.cin / 16, 1);
				UavBarrier(list);
				in = &up;
			}

			// Conv positions in units of MT x 16 pixels of a row, or (pooling, fused up) 16 pixels x MT rows; the dot
			// product kernels have no units
			const bool pool = d.kind == UNetKind::Pool, vertical = pool || fused(i);
			const uint32_t outW = widths[i], outH = heights[i];
			const uint32_t convW = pool ? 2 * outW : outW, convH = pool ? 2 * outH : outH;
			const uint32_t tilesX = (convW + 15) / 16;
			const uint32_t unitsX = dot ? 0 : vertical ? tilesX : (tilesX + v.MT - 1) / v.MT;
			const uint32_t unitsY = dot ? 0 : pool ? outH : vertical ? (convH + v.MT - 1) / v.MT : convH;
			const Tensor* out = i < UNetLayers - 1 ? &t[i] : nullptr;
			const uint32_t kc[12] = { convW, convH, out ? out->padded : 0, unitsX, in ? in->rows : 0, in ? in->padded : 0,
				outW, outH, out ? out->rows : 0, unitsY, skip ? skip->padded : 0, skip ? skip->rows : 0 };
			const auto params = part.params[i]->GetGPUVirtualAddress();
			Use(list, K(blobOf(i).data));
			setConstants(list, 0, 12, kc, 0);
			setUav(list, 1, (in ? in->buffer : port.magic)->GetGPUVirtualAddress());
			setSrv(list, 2, part.weights[i]->GetGPUVirtualAddress());
			setSrv(list, 3, params);
			setSrv(list, 4, params + d.cout * 4);
			setUav(list, 5, (out ? out->buffer : port.magic)->GetGPUVirtualAddress());
			UINT slot = 6;
			if (i == 0 || (fused(i) && !skip))
				setTable(list, slot++, input);
			else if (fused(i))
				setUav(list, slot++, skip->buffer->GetGPUVirtualAddress());
			if (!out)
				setTable(list, slot++, output);
			if (r.path == Path::AmdIntrinsics)
				setUav(list, slot++, port.magic->GetGPUVirtualAddress());
			if (dot)
				dispatch(list, UNetDotGroups(dots[i], outW, outH), d.cout / (dots[i].OC * dots[i].OSPLIT), 1);
			else
				dispatch(list, (unitsX * unitsY + v.WAVES - 1) / v.WAVES, d.cout / 16 / v.NT, 1);
			UavBarrier(list);
		}
		return Result::Done;
	}

	void Apply(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature, ID3D12PipelineState* pso,
		const std::map<UINT, Arg>& args)
	{
		if (rootSignature)
			setRootSignature(list, rootSignature);
		for (const auto& [i, a] : args)
		{
			switch (a.type)
			{
			case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: setTable(list, i, { a.value }); break;
			case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
				setConstants(list, i, UINT(a.constants.size()), a.constants.data(), 0);
				break;
			case D3D12_ROOT_PARAMETER_TYPE_CBV: setCbv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_SRV: setSrv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_UAV: setUav(list, i, a.value); break;
			}
		}
		if (pso)
			setPipelineState(list, pso);
	}

	// XeFG's own dispatches as captured, when the port can't take them
	void Replay(Recording& r)
	{
		for (const auto& c : r.captured)
		{
			Apply(r.list, c.rootSignature, c.pso, c.args);
			dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
			UavBarrier(r.list);
		}
	}

	// The captured dispatches are a whole part: first, down, 6 convs, head (the head is the last one captured)
	bool IsPart(const std::vector<Capture>& c, Layer first)
	{
		if (c.size() != Layers || c[0].shader->layer != first || c[1].shader->layer != Layer(int(first) + 1))
			return false;
		for (uint32_t i = 2; i < 8; i++)
			if (c[i].shader->layer != Layer(int(first) + 2))
				return false;
		return true;
	}

	// The captured dispatches are the whole U-Net (the last one is its second 35852)
	bool IsUNet(const std::vector<Capture>& c)
	{
		if (c.size() != UNetLayers)
			return false;
		for (uint32_t i = 0; i < UNetLayers; i++)
			if (c[i].shader->layer != (i < 11 ? Layer(int(Layer::UNet0) + i) : Layer::UNet9))
				return false;
		return true;
	}

	// What XeFG recorded of a part that didn't match and every pipeline it created: no entry of the part's first shader's
	// size means the pipelines never reached OnPipeline or are other blobs
	void LogSeen(uint32_t part, const std::vector<Capture>& c)
	{
		// The sizes of the part's first layer, in every set
		std::set<size_t> firsts;
		const Layer first = Layer(part == 0 ? int(Layer::CoarseIn) : part == 1 ? int(Layer::RefineIn) : int(Layer::UNet0));
		for (const auto& k : KnownShaders)
			if (k.layer == first)
				firsts.insert(k.size);

		std::string layers;
		for (const auto& cap : c)
			layers += std::format("{}{}", layers.empty() ? "" : ", ", LayerNames[int(cap.shader->layer)]);

		std::vector<Seen> list;
		{
			std::scoped_lock guard(lock);
			list = seen;
		}

		const auto sameSize = std::ranges::count_if(list, [&](const Seen& s) { return firsts.contains(s.size); });
		Log::Info("Network port: {} captured [{}], XeFG created {} distinct compute pipelines, {} of the first shader's sizes "
			"(size:hash, ? unknown)", PartNames[part], layers, list.size(), sameSize);

		std::string line;
		uint32_t n = 0;
		for (const auto& s : list)
		{
			line += std::format("{}{}:{:016x}{}", line.empty() ? "" : " ", s.size, s.hash, s.known ? "" : "?");
			if (++n % 6 == 0 || n == list.size())
			{
				Log::Info("Network port: pipelines {}", line);
				line.clear();
			}
		}
	}

	// A part that didn't match: its captured dispatches run as XeFG recorded them, from now on its shaders are left alone
	void Fail(Recording& r, uint32_t part)
	{
		Log::Error("Network port: XeFG's {} wasn't as expected ({} dispatches), XeFG's shaders run from now on",
			PartNames[part], r.captured.size());
		LogSeen(part, r.captured);
		partOff[part] = true;
		Replay(r);
		r.captured.clear();
		// XeFG's state as it left it
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	// Set when the flow upsample runs XeFG's own shader, which can't scale
	std::atomic<bool> flowUnscaled = false;
	// A pipeline of the dll's stem couldn't be created: XeFG's stems run from then on
	std::atomic<bool> stemOff = false;

	// With both flow nets at 0.5 their outputs don't depend on the generated frame: the coarse flow at 1/4 and the
	// refinement's residual at 1/16 are the same for every frame of a pair, and nothing but the nets writes XeFG's two
	// buffers that hold them. So only a pair's first evaluation runs the nets (with what feeds them: the coarse flow's
	// upsamples and the feature warp), the others leave everything from the coarse net's first dispatch up to the flow
	// upsample out and only scale the flows again. This is the pair whose flows the buffers hold
	struct PairFlows
	{
		const void* key = nullptr;
		uint32_t dispatches = 0; // of the flow nets in the first evaluation
	};
	PairFlows pairFlows;
	// XeFG didn't record the flow nets the same way in a later evaluation: every evaluation runs them from then on
	std::atomic<bool> shareOff = false;

	// XeFG recorded something else than the first evaluation's flow nets: the dispatches left out run after all, as
	// XeFG set them up (with the frame's own time, so its flows aren't scaled either)
	void Unshare(Recording& r)
	{
		Log::Error("Network port: XeFG recorded {} dispatches where the pair's first evaluation had {} for its flow nets, "
			"every generated frame runs them from now on", r.skipped.size(), r.span);
		shareOff = true;
		for (const auto& c : r.skipped)
		{
			Apply(r.list, c.rootSignature, c.pso, c.args);
			dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
			UavBarrier(r.list);
		}
		r.skipped.clear();
		r.reuse = r.between = false;
		r.time = 0.0f;
		// XeFG's state as it left it
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	// Shaders can take 16-bit floats on the device
	bool HalfFloats(ID3D12Device* device)
	{
		if (D3D12OnVk::IsDevice(device))
			return D3D12OnVk::HalfFloats(device);

		D3D12_FEATURE_DATA_D3D12_OPTIONS4 options{};
		return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options, sizeof(options))) &&
			options.Native16BitShaderOpsSupported;
	}

	// The sharp blend for stem s, by its constants: mapped, it warps by the motion map
	Blob SharpBlendFor(ID3D12Device* device, bool mapped, bool whole)
	{
		const bool half = HalfFloats(device);
		if (!mapped)
			return half ? B(SharpBlendHalf) : B(SharpBlend);
		if (whole)
			return half ? B(SharpBlendMapWholeHalf) : B(SharpBlendMapWhole);
		return half ? B(SharpBlendMapHalf) : B(SharpBlendMap);
	}

	// The two real frames are all of their textures, by the stem's constants
	bool WholeFrames(const std::vector<uint32_t>& s)
	{
		const auto whole = [&s](size_t rect, size_t texel)
			{
				return !s[rect] && !s[rect + 1] && std::abs(std::bit_cast<float>(s[texel]) * float(s[rect + 2]) - 1.0f) < 1e-4f &&
					std::abs(std::bit_cast<float>(s[texel + 1]) * float(s[rect + 3]) - 1.0f) < 1e-4f;
			};
		return whole(0, 42) && whole(4, 44);
	}

	// XeFG's stem by a motion map (shaders/XeFGMotionMap.hlsl), without the textures it stores its four warps in: the sharp
	// blend samples the ones it reads itself. XeFG's own blend couldn't run after it, so only once the sharp one ran after
	// this stem, which says that all it takes is there. Done: r has XeFG's state no more. Else nothing was recorded
	Result RecordStem(Recording& r)
	{
		ComPtr<ID3D12Device> device;
		const auto* s = Constants(r.stem, 6);
		if (!r.stem.shader->map || !r.stem.shader->blended || !s ||
			!(r.bare.older || OwnShaders(Plugin::options.motionMap, r.stem.shader->mapByDefault, "DLSSG_TO_XEFG_MOTION_MAP")) || s->size() < 51 ||
			FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()))
			return Result::Failed;

		const auto value = [s](size_t i) { return std::bit_cast<float>((*s)[i]); };
		const uint32_t width = (*s)[12], height = (*s)[13];
		// The splat has a cell for every motion vector, and the jitter takes no pixel past the map's border
		if (!width || !height || (*s)[16] != width || (*s)[17] != height || !(std::abs(value(22)) < 1.0f) ||
			!(std::abs(value(23)) < 1.0f) || !(value(50) > 0.0f && value(50) < 1.0f))
			return Result::Failed;

		const bool whole = WholeFrames(*s);
		const Blob map = r.stem.shader->inverted ? B(XeFGMotionMapInverted) : B(XeFGMotionMap);
		const Blob stem = whole ? B(XeFGStemMapWhole) : B(XeFGStemMap);
		if (!Ready(device.Get(), { map, stem, SharpBlendFor(device.Get(), true, whole) }))
			return Result::NotReady;

		constexpr auto Cbv = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
		const D3D12_GPU_DESCRIPTOR_HANDLE mapInputs[] = { Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 5),
			Descriptor(r.stem, Srv, 8) };
		const D3D12_GPU_DESCRIPTOR_HANDLE inputs[] = { Descriptor(r.stem, Srv, 0), Descriptor(r.stem, Srv, 2),
			Descriptor(r.stem, Srv, 3), Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 6), Descriptor(r.stem, Cbv, 2),
			Descriptor(r.stem, Cbv, 3), Descriptor(r.stem, Cbv, 4), Descriptor(r.stem, Uav, 0) };
		const auto missing = [](const auto& d) { return !d.ptr; };
		if (std::ranges::any_of(mapInputs, missing) || std::ranges::any_of(inputs, missing))
			return Result::Failed;

		// Four words a cell, and one of border on each side
		const uint64_t size = uint64_t(width + 2) * (height + 2) * 16;
		if (!port.motionMap || port.motionMap->GetDesc().Width < size)
		{
			if (port.motionMap)
				port.retired.push_back(std::move(port.motionMap));
			port.motionMap = CreateBuffer(size);
			if (!port.motionMap)
				return Result::Failed;
		}

		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Stem: by a motion map of {}x{}, the sharp blend warps the frames itself", width, height);

		Use(r.list, K(map.data));
		setConstants(r.list, 0, 51, s->data(), 0);
		for (UINT i = 0; i < std::size(mapInputs); i++)
			setTable(r.list, 1 + i, mapInputs[i]);
		setUav(r.list, 1 + UINT(std::size(mapInputs)), port.motionMap->GetGPUVirtualAddress());
		// 8x8 threads of 2x2 cells
		dispatch(r.list, (width + 2 + 15) / 16, (height + 2 + 15) / 16, 1);
		UavBarrier(r.list);

		Use(r.list, K(stem.data));
		setConstants(r.list, 0, 51, s->data(), 0);
		for (UINT i = 0; i < std::size(inputs); i++)
			setTable(r.list, 1 + i, inputs[i]);
		setUav(r.list, 1 + UINT(std::size(inputs)), port.motionMap->GetGPUVirtualAddress());
		dispatch(r.list, r.stem.groups[0], r.stem.groups[1], r.stem.groups[2]);
		return Result::Done;
	}

	// The root constants of SharpBlend.hlsl, by the stem's and the blend's
	std::vector<uint32_t> BlendConstants(const Recording& r, const Capture& blend)
	{
		const auto *s = Constants(r.stem, 6), *b = Constants(blend);
		const float t = std::bit_cast<float>((*s)[50]);
		std::vector<uint32_t> constants{
			(*b)[12], (*b)[13], (*b)[8], (*b)[9],   // the output's size and base
			(*s)[0], (*s)[1], (*s)[4], (*s)[5],     // the two real frames' bases
			(*s)[2], (*s)[3], (*s)[6], (*s)[7],     // and sizes
			(*s)[42], (*s)[43], (*s)[44], (*s)[45], // 1 / their textures' sizes
			(*s)[12], (*s)[13], (*s)[32], (*s)[33], // the motion vectors' size and base
			(*s)[16], (*s)[17], (*s)[20], (*s)[21], // the splat's size, the vectors' scale to it
			(*s)[26], (*s)[27], (*s)[22], (*s)[23], // a cell in output pixels, their offset
			std::bit_cast<uint32_t>(t / (1.0f - t)), r.stem.shader->layer == Layer::Stem ? 1u : 0u,
			(*b)[0], (*b)[1], (*b)[2], (*b)[3],     // the back buffer's and the UI's base
			(*b)[4], (*b)[5], (*b)[14] };           // the HUD-less color's, the UI mode
		if (r.mapped)
			constants.insert(constants.end(), {
				(*s)[46],                               // the flow's row
				(*s)[36], (*s)[37], (*s)[38], (*s)[39], // its size and the output's that belongs to it
				(*s)[10], (*s)[11],                     // 1 / the output's size
				(*s)[47], (*s)[50] });                  // the flow's scale, the time
		else
			constants.push_back(blend.shader->separate ? 1u : 0u);
		return constants;
	}

	// XeFG's blend as the dll's sharp one (shaders/SharpBlend.hlsl), which warps with the motion vectors again. Failed:
	// XeFG's has to run
	Result RecordBlend(Recording& r, const Capture& blend)
	{
		ComPtr<ID3D12Device> device;
		if (!r.stem.shader || FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()))
			return Result::Failed;

		const auto* s = Constants(r.stem, 6);
		const auto* b = Constants(blend);
		// The blend's word 15 is XeFG's debug lines, which only its own blend draws. After a mapped stem they start with the next frame
		if (!s || !b || s->size() < 51 || b->size() < 16 || ((*b)[15] != 0 && !r.mapped))
			return Result::Failed;

		const Blob kernel = SharpBlendFor(device.Get(), r.mapped, r.mapped && WholeFrames(*s));
		if (!Ready(device.Get(), { kernel }))
			return Result::NotReady;

		// Only the blend for 10-bit outputs reads its fourth warp from a texture, the other takes it from alphas
		const auto fourth = blend.shader->separate ? Descriptor(blend, Srv, 4) : D3D12_GPU_DESCRIPTOR_HANDLE{};
		if (blend.shader->separate && !fourth.ptr)
			return Result::Failed;

		// The stem's inputs, then the blend's, in the order of the shader's registers
		std::vector<D3D12_GPU_DESCRIPTOR_HANDLE> inputs{ Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3),
			Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 6) };
		if (r.mapped)
			inputs.insert(inputs.end(), { Descriptor(blend, Srv, 0), Descriptor(r.stem, Srv, 0) });
		else
			inputs.insert(inputs.end(), { Descriptor(r.stem, Srv, 8), Descriptor(blend, Srv, 0), Descriptor(blend, Srv, 1),
				Descriptor(blend, Srv, 2), Descriptor(blend, Srv, 3) });
		for (UINT i = 5; i <= 10; i++)
			inputs.push_back(Descriptor(blend, Srv, i));
		if (!r.mapped)
			inputs.push_back(fourth.ptr ? fourth : Descriptor(blend, Srv, 3));
		const auto output = Descriptor(blend, Uav, 0);
		if (!output.ptr || std::ranges::any_of(inputs, [](const auto& d) { return !d.ptr; }))
			return Result::Failed;

		const float t = std::bit_cast<float>((*s)[50]);
		if (!(t > 0.0f && t < 1.0f))
			return Result::Failed;

		const auto constants = BlendConstants(r, blend);
		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Sharp blend: {}x{}, motion vectors {}x{}, {} bit floats", constants[0], constants[1], constants[16],
				constants[17], HalfFloats(device.Get()) ? 16 : 32);

		Use(r.list, K(kernel.data));
		setConstants(r.list, 0, UINT(constants.size()), constants.data(), 0);
		for (UINT i = 0; i < inputs.size(); i++)
			setTable(r.list, 1 + i, inputs[i]);
		setTable(r.list, 1 + UINT(inputs.size()), output);
		if (r.mapped)
			setUav(r.list, 2 + UINT(inputs.size()), port.motionMap->GetGPUVirtualAddress());
		// 8x8 threads of 2x2 pixels
		dispatch(r.list, (constants[0] + 15) / 16, (constants[1] + 15) / 16, 1);
		return Result::Done;
	}

	// check in XeFGUiMask.hlsl: the third to the fifth are what ReportUiCheck reads
	constexpr uint32_t UiCheckWords = 6;

	bool CreateUiCheck()
	{
		if (port.uiChecked)
			return true;

		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, UiCheckWords * 4, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
		void* mapped = nullptr;
		port.uiCheck = CreateBuffer(UiCheckWords * 4);
		if (!port.uiCheck || FAILED(port.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
			D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&port.uiCheckReadback))) ||
			FAILED(port.uiCheckReadback->Map(0, nullptr, &mapped)))
			return false;

		port.uiChecked = static_cast<const volatile uint32_t*>(mapped);
		return true;
	}

	// Says whether the GPU takes the game's image without interface, which it decides itself for the very pair of frames
	// made: it's one the dll made itself, of the back buffer's alpha
	void ReportUiCheck(bool made)
	{
		// A wait of one pair is a flash, or a cut: not worth a word
		const uint32_t wait = port.uiChecked[2] > 1, share = port.uiChecked[3];
		Plugin::hudlessShare = port.uiChecked[4] ? int32_t(share) : -1;
		if (Plugin::hudlessRejected.exchange(wait != 0) == (wait != 0))
			return;
		if (wait && made)
			Log::Info("Cleaner UI: the image made by the back buffer's alpha isn't used for now, {}% of what moves is UI by it. A menu "
				"covers the screen, or the alpha is something else there", share);
		else if (wait)
			Log::Info("Cleaner UI: the game's HUDless image isn't used for now, it differs from the frame in {}% of what moves. A menu "
				"covers the screen, or it's another frame's or from before the game's last effects", share);
		else
			Log::Info("Cleaner UI: the {} is used again, it differs from the frame in {}% of what moves",
				made ? "image made by the back buffer's alpha" : "game's HUDless image", share);
	}

	// Cleaner UI: a second pass over the sharp blend's output, where there's interface (SharpBlend.hlsl's CLEAN). The
	// views of the two images without it are in XeFG's heap (WaveMatrix::Room). On D3D12OnVk a table can point into any
	bool RecordClean(Recording& r, const Capture& blend)
	{
		ComPtr<ID3D12Device> device;
		const auto* s = Constants(r.stem, 6);
		if (r.bare.first)
			port.uiMasked = false;
		if (!r.bare.older || !r.bare.newer || !r.mapped || !s || !WholeFrames(*s) || FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))))
			return false;

		const bool onVk = D3D12OnVk::IsDevice(device.Get());
		const Blob kernel = HalfFloats(device.Get()) ? B(SharpBlendCleanHalf) : B(SharpBlendClean);
		// The dll's own images have passes of their own
		if (!Ready(device.Get(), r.bare.made
			? std::vector<Blob>{ B(XeFGUiMask), B(XeFGUiMaskCheck), B(XeFGUiMaskGoes), B(XeFGUiMaskSpread), B(XeFGUiMaskNear), kernel }
			: std::vector<Blob>{ B(XeFGUiMask), B(XeFGUiMaskCheck), B(XeFGUiMaskStays), B(XeFGUiMaskNear), kernel }))
			return false;

		constexpr uint32_t Slots = WaveMatrix::RoomSize / 2;
		if (onVk && !port.bareHeap)
		{
			const D3D12_DESCRIPTOR_HEAP_DESC desc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, Slots * 2,
				D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
			if (FAILED(device->CreateDescriptorHeap(&desc, IID_PPV_ARGS(&port.bareHeap))))
				return false;
		}
		const uint32_t slot = port.bareNext++ % Slots;
		D3D12_GPU_DESCRIPTOR_HANDLE bare[2];
		for (uint32_t i = 0; i < 2; i++)
		{
			ID3D12Resource* image = i ? r.bare.newer : r.bare.older;
			D3D12_SHADER_RESOURCE_VIEW_DESC view{ image->GetDesc().Format, D3D12_SRV_DIMENSION_TEXTURE2D,
				D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			view.Texture2D.MipLevels = 1;
			const uint32_t index = slot * 2 + i;
			D3D12_CPU_DESCRIPTOR_HANDLE cpu{};
			if (onVk)
			{
				const uint64_t offset = uint64_t(index) * port.increment;
				cpu = { port.bareHeap->GetCPUDescriptorHandleForHeapStart().ptr + SIZE_T(offset) };
				bare[i] = { port.bareHeap->GetGPUDescriptorHandleForHeapStart().ptr + offset };
			}
			else if (!WaveMatrix::Room(Descriptor(r.stem, Srv, 2), index, cpu, bare[i]))
				return false;
			device->CreateShaderResourceView(image, &view, cpu);
		}

		auto constants = BlendConstants(r, blend);
		// These passes have no use for XeFG's UI mode. Instead: 1 if the images are the dll's own, whose alpha is where the UI
		// is, 2 if what moves on its own in them is to be found, and from the 8th bit the back buffer's alpha without UI
		const uint32_t made = r.bare.made;
		constants[36] = made ? 1 | (Plugin::options.uiGlide ? 2 : 0) | r.bare.base << 8 : 0;
		const uint32_t width = constants[0], height = constants[1];
		const uint32_t columns = (width + 7) / 8, rows = (height + 7) / 8;
		// Six words a cell: its bits, those of the cells around it too, where its interface goes, where it or that of the
		// cells around it does, and twice what the tiles say (XeFGUiMask.hlsl)
		const uint64_t size = uint64_t(columns) * rows * 6 * 4;
		if (!port.uiMask || port.uiMask->GetDesc().Width < size)
		{
			if (port.uiMask)
				port.retired.push_back(std::move(port.uiMask));
			port.uiMask = CreateBuffer(size);
			port.uiMasked = false;
			if (!port.uiMask)
				return false;
		}

		if (!CreateUiCheck())
			return false;

		if (!port.uiMasked)
		{
			ReportUiCheck(made);
			Use(r.list, K(XeFGUiMask));
			setConstants(r.list, 0, 2, constants.data(), 0);
			setConstants(r.list, 0, 1, &made, 2);
			setTable(r.list, 1, Descriptor(r.stem, Srv, 2));
			setTable(r.list, 2, Descriptor(r.stem, Srv, 3));
			setTable(r.list, 3, bare[0]);
			setTable(r.list, 4, bare[1]);
			setUav(r.list, 5, port.uiMask->GetGPUVirtualAddress());
			setUav(r.list, 6, port.uiCheck->GetGPUVirtualAddress());
			dispatch(r.list, columns, rows, 1);
			UavBarrier(r.list);
			Use(r.list, K(XeFGUiMaskCheck));
			setConstants(r.list, 0, 2, constants.data(), 0);
			setUav(r.list, 1, port.uiMask->GetGPUVirtualAddress());
			setUav(r.list, 2, port.uiCheck->GetGPUVirtualAddress());
			dispatch(r.list, 1, 1, 1);
			UavBarrier(r.list);
			// What changes in its place. In the dll's own image: what doesn't, and where it goes
			Use(r.list, made ? K(XeFGUiMaskGoes) : K(XeFGUiMaskStays));
			setConstants(r.list, 0, UINT(constants.size()), constants.data(), 0);
			setTable(r.list, 1, Descriptor(r.stem, Srv, 2));
			setTable(r.list, 2, Descriptor(r.stem, Srv, 3));
			setTable(r.list, 3, bare[0]);
			setTable(r.list, 4, bare[1]);
			setTable(r.list, 5, Descriptor(r.stem, Srv, 0));
			setUav(r.list, 6, port.uiMask->GetGPUVirtualAddress());
			setUav(r.list, 7, port.uiCheck->GetGPUVirtualAddress());
			setUav(r.list, 8, port.motionMap->GetGPUVirtualAddress());
			dispatch(r.list, (width + 15) / 16, (height + 15) / 16, 1);

			// and its tiles agree on that, thing by thing
			for (uint32_t turn = 0; made && turn < 3; turn++)
			{
				const uint32_t spread[4] = { width, height, turn, turn == 2 };
				UavBarrier(r.list);
				Use(r.list, K(XeFGUiMaskSpread));
				setConstants(r.list, 0, 4, spread, 0);
				setUav(r.list, 1, port.uiMask->GetGPUVirtualAddress());
				setUav(r.list, 2, port.uiCheck->GetGPUVirtualAddress());
				dispatch(r.list, ((width + 15) / 16 + 7) / 8, ((height + 15) / 16 + 7) / 8, 1);
			}
			UavBarrier(r.list);
			Use(r.list, K(XeFGUiMaskNear));
			setConstants(r.list, 0, 2, constants.data(), 0);
			setUav(r.list, 1, port.uiMask->GetGPUVirtualAddress());
			setUav(r.list, 2, port.uiCheck->GetGPUVirtualAddress());
			dispatch(r.list, (columns + 7) / 8, (rows + 7) / 8, 1);
			port.uiMasked = true;

			// For ReportUiCheck, some frames later
			D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
			b.Transition = { port.uiCheck.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
			barrier(r.list, 1, &b);
			r.list->CopyBufferRegion(port.uiCheckReadback.Get(), 0, port.uiCheck.Get(), 0, UiCheckWords * 4);
			std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
			barrier(r.list, 1, &b);
		}
		UavBarrier(r.list);

		Use(r.list, K(kernel.data));
		setConstants(r.list, 0, UINT(constants.size()), constants.data(), 0);
		const D3D12_GPU_DESCRIPTOR_HANDLE inputs[] = { bare[0], bare[1], Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 6),
			Descriptor(blend, Srv, 0), Descriptor(r.stem, Srv, 0), Descriptor(blend, Srv, 5), Descriptor(blend, Srv, 6),
			Descriptor(blend, Srv, 7), Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3), Descriptor(blend, Uav, 0) };
		for (UINT i = 0; i < std::size(inputs); i++)
			setTable(r.list, 1 + i, inputs[i]);
		setUav(r.list, 13, port.motionMap->GetGPUVirtualAddress());
		setUav(r.list, 14, port.uiMask->GetGPUVirtualAddress());
		dispatch(r.list, (width + 15) / 16, (height + 15) / 16, 1);
		return !Plugin::hudlessRejected;
	}

	// True for a dispatch of the flow nets that is left out. In the evaluation that runs them it only counts them
	bool Shared(Recording& r, UINT x, UINT y, UINT z)
	{
		if (!r.pair)
			return false;

		const bool first = r.shader && r.shader->layer == Layer::CoarseIn;
		const bool up = r.shader && r.shader->layer == Layer::FlowUp;

		if (!r.reuse)
		{
			if (r.between && up)
				r.between = false;
			else if (r.between)
				r.span++;
			else if (first && r.span == 0)
				r.between = true, r.span = 1;
			return false;
		}

		if (r.between)
		{
			if (up)
			{
				r.between = false;
				if (r.skipped.size() != r.span)
					Unshare(r);
				r.skipped.clear();
				return false;
			}

			r.skipped.push_back({ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } });
			if (r.skipped.size() > r.span)
				Unshare(r);
			return true;
		}

		if (!first || r.left)
			return false;

		r.between = r.left = true;
		r.skipped.push_back({ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } });
		return true;
	}

	// The time XeFG's flow nets take, as their first layers get it in word 11 of their root constants
	constexpr uint32_t NetTime(float time) { return uint32_t(std::clamp(int(time * 127.0f), 0, 127)); }

	// A time to scale the flows to: the first layer of both flow nets gets 0.5 instead, and the flow upsample the scales
	// from the middle frame's flows to the time's. Just before the dispatch, when the shader and its constants are known
	void Retime(Recording& r)
	{
		if (r.time <= 0.0f || !r.shader || flowUnscaled)
			return;

		const Layer layer = r.shader->layer;
		const bool net = layer == Layer::CoarseIn || layer == Layer::RefineIn;
		if (!net && layer != Layer::FlowUp)
			return;

		if (net)
		{
			// Without the upsample that scales, the nets keep the time
			std::scoped_lock guard(lock);
			if (std::ranges::none_of(shaders, [](const auto& s) { return s.second.layer == Layer::FlowUp; }))
				return;
		}

		for (auto& [index, arg] : r.args)
		{
			if (arg.type != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
				continue;

			if (net)
			{
				if (arg.constants.size() != 12 || arg.constants[11] != NetTime(r.time))
					continue;
				arg.constants[11] = NetTime(0.5f);
				r.retimed++;
			}
			else
			{
				// Only flows of nets that ran at 0.5 are the middle frame's
				if (arg.constants.size() != 13 || r.retimed != 2)
					continue;
				const float scales[2] = { 2.0f * r.time, 2.0f * (1.0f - r.time) };
				memcpy(&arg.constants[1], &scales[0], sizeof(float));
				memcpy(&arg.constants[5], &scales[1], sizeof(float));
				r.scaled = true;

				static bool logged = false;
				if (!std::exchange(logged, true))
					Log::Info("Interpolation time: XeFG's flow nets run at 0.5, their flows are scaled to the frame's time");
			}

			setConstants(r.list, index, UINT(arg.constants.size()), arg.constants.data(), 0);
		}
	}

	// Model 17, where the flow nets and the flow upsample are CM kernels: XeFG makes their pipelines through Intel's
	// driver extension, so their blobs aren't seen, and their time is in constant buffers. Only two of its passes are
	// HLSL, the splat and the stem, and they're the only others that take the time, in root constants.
	//
	// So XeFG gets 0.5 as the whole frame's time (BeginCm), and the splat and the stem get the real one back here. The
	// flows are scaled in place just before the stem reads them. The splat comes before the stem and doesn't tell the time
	// it's for, so it waits for the stem: what the two and the flows get always belongs together.
	//
	// The flow nets are the passes before the splat: the features', only in a pair's first evaluation, then FlowPasses, of
	// which the last is the flow upsample. The pair's other evaluations leave all but that one out: like model 18's it only
	// needs the two buffers the others wrote, which nothing else writes. XeFG's barriers and uploads for the ones left out
	// stay, each buffer just goes from written to read and back once more.
	//
	// Anything unexpected: the frame at hand is XeFG's own at the time it ran at, from the next one on it gets its own
	// times again
	constexpr size_t FlowPasses = 22;

	struct CmPairFlows
	{
		const void* key = nullptr;
		std::array<ID3D12PipelineState*, FlowPasses> pipelines{}; // only compared, the extension's context owns them
	};
	CmPairFlows cmPairFlows; // guarded by lock
	std::atomic<bool> cmOff = false;
	std::atomic<bool> cmShareOff = false;

	void CmFail(std::string_view what)
	{
		if (!cmOff.exchange(true))
			Log::Error("Flow scaling: {}, XeFG's flow nets get each frame's own time from now on", what);
	}

	// A pass's root constants, null unless there are as many as expected
	uint32_t* CmConstants(std::map<UINT, Arg>& args, size_t count)
	{
		for (auto& [index, arg] : args)
			if (arg.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && arg.constants.size() == count)
				return arg.constants.data();
		return nullptr;
	}

	// The pass before the splat was the flow upsample, and what it wrote is what the stem reads
	bool CmScalable(const Recording& r, const uint32_t* stem)
	{
		if (r.before.size() != FlowPasses + (r.first ? 1 : 0) || !r.written || !r.passed->scale)
			return false;

		const auto desc = r.written->GetDesc();
		const uint32_t width = stem[36], height = stem[37], stride = stem[46];
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
			width && height && stride >= width && desc.Width >= uint64_t(stride) * height * 8;
	}

	void CmRecordSplat(Recording& r)
	{
		const auto& c = r.splatPass;
		Apply(r.list, c.rootSignature, padSplat && r.passed->padded ? r.passed->padded.Get() : c.pso, c.args);
		dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
		if (!r.held.empty())
			barrier(r.list, UINT(r.held.size()), r.held.data());
	}

	// The flows of one time as those of another
	void CmScale(Recording& r, const uint32_t* stem, float from, float to)
	{
		const uint32_t width = stem[36], height = stem[37], stride = stem[46];
		D3D12_RESOURCE_BARRIER transition{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		transition.Transition = { r.written, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
			D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
		barrier(r.list, 1, &transition);

		const uint32_t constants[] = { width, height, stride, std::bit_cast<uint32_t>(to / from),
			std::bit_cast<uint32_t>((1.0f - to) / (1.0f - from)) };
		setRootSignature(r.list, r.passed->scaleRootSignature.Get());
		setPipelineState(r.list, r.passed->scale.Get());
		setConstants(r.list, 0, UINT(std::size(constants)), constants, 0);
		setUav(r.list, 1, r.written->GetGPUVirtualAddress());
		dispatch(r.list, (width + 7) / 8, (height + 7) / 8, 1);

		std::swap(transition.Transition.StateBefore, transition.Transition.StateAfter);
		barrier(r.list, 1, &transition);

		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Flow scaling: XeFG's flow nets run at 0.5, their {}x{} flows are scaled to the frame's time", width,
				height);
	}

	// The splat that waited, and what the stem needs before it. stem: that's the pass XeFG has set up now
	void CmResolve(Recording& r, bool stem)
	{
		constexpr float Middle = 0.5f, Near = 1e-4f;
		const auto isMiddle = [](float time) { return std::abs(time - Middle) < Near; };
		uint32_t* const splatWords = CmConstants(r.splatPass.args, 10);
		uint32_t* const stemWords = stem ? CmConstants(r.args, 51) : nullptr;
		r.pending = false;

		if (const float ran = stemWords ? std::bit_cast<float>(stemWords[50]) : 0.0f; splatWords && ran > 0.0f && ran < 1.0f)
		{
			const bool asked = isMiddle(ran), scalable = CmScalable(r, stemWords);
			// The passes left out ran at 0.5
			const float flows = r.left || asked ? Middle : ran;
			const float base = asked ? Middle : ran;
			const float time = !scalable ? flows : asked ? r.time : ran;

			if (!asked)
				CmFail(std::format("XeFG ran at {:.4f} instead of 0.5", ran));
			else if (!scalable)
				CmFail(std::format("the flows can't be scaled ({} passes before the splat)", r.before.size()));
			r.shareable = asked && scalable;

			if (time != ran)
			{
				// Scales XeFG multiplied by the way from its frame to the next one
				for (uint32_t* words : { splatWords + 4, stemWords + 20 })
					for (uint32_t i = 0; i < 2; i++)
						words[i] = std::bit_cast<uint32_t>(std::bit_cast<float>(words[i]) * ((1.0f - time) / (1.0f - base)));
				stemWords[50] = std::bit_cast<uint32_t>(time);
			}

			CmRecordSplat(r);
			if (std::abs(time - flows) >= Near / 2)
				CmScale(r, stemWords, flows, time);
		}
		else
		{
			CmFail("XeFG's splat and stem aren't the ones it knows");
			CmRecordSplat(r);
		}

		// Back to the pass XeFG has set up
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	void CmDispatch(Recording& r, UINT x, UINT y, UINT z)
	{
		if (r.pending)
			CmResolve(r, r.shader && (r.shader->layer == Layer::Stem || r.shader->layer == Layer::StemLow));
		else if (!r.passed && r.splat)
		{
			r.passed = r.splat;
			r.splatPass = { nullptr, r.rootSignature, r.pso, r.args, { x, y, z } };
			r.pending = true;
			return;
		}
		else if (!r.passed)
		{
			const size_t pass = r.before.size();
			r.before.push_back(r.pso);

			if (r.reuse)
			{
				bool same;
				{
					std::scoped_lock guard(lock);
					same = pass < FlowPasses && cmPairFlows.pipelines[pass] == r.pso;
				}

				if (same && pass < FlowPasses - 1)
				{
					r.left = true;
					return;
				}
				// What was left out so far still has the pair's results in its buffers
				if (!same)
				{
					r.reuse = false;
					if (!cmShareOff.exchange(true))
						Log::Error("Flow scaling: XeFG recorded another pass {} than in the pair's first evaluation, every "
							"generated frame runs the flow nets from now on", pass);
				}
			}
		}

		dispatch(r.list, x, y, z);
	}

	// The hooks below run for every list of the class, the game's and other mods' too. Unless XeFG records into it
	// they only tail call the original, so hooks behind them see their caller's return address and no frame of the
	// dll's. The recording's work is in functions of its own, which keep the hooks free of anything needing a frame

	__declspec(noinline) ID3D12PipelineState* SetPipelineStateSeen(ID3D12GraphicsCommandList* list,
		ID3D12PipelineState* pso)
	{
		auto r = On(list);
		if (r)
		{
			r->pso = pso;
			r->splat = nullptr;
			std::scoped_lock guard(lock);
			auto it = shaders.find(pso);
			r->shader = it == shaders.end() ? nullptr : &it->second;
		}
		if (padSplat || (r && r->cm))
		{
			std::scoped_lock guard(splatLock);
			for (const auto& splat : splats)
			{
				if (splat.xefg.Get() != pso)
					continue;
				if (r)
					r->splat = &splat;
				if (padSplat && splat.padded)
					pso = splat.padded.Get();
				break;
			}
		}
		return pso;
	}

	void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso)
	{
		if (On(list) || padSplat)
			pso = SetPipelineStateSeen(list, pso);
		return setPipelineState(list, pso);
	}

	__declspec(noinline) void RootSignatureSeen(Recording& r, ID3D12RootSignature* rootSignature)
	{
		r.rootSignature = rootSignature;
		r.args.clear();
	}

	void STDMETHODCALLTYPE HookSetRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature)
	{
		if (auto r = On(list))
			RootSignatureSeen(*r, rootSignature);
		return setRootSignature(list, rootSignature);
	}

	__declspec(noinline) void ArgSeen(Recording& r, UINT i, D3D12_ROOT_PARAMETER_TYPE type, uint64_t value)
	{
		r.args[i] = { type, value };
	}

	void STDMETHODCALLTYPE HookSetTable(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE handle)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, handle.ptr);
		return setTable(list, i, handle);
	}

	__declspec(noinline) void ConstantsSeen(Recording& r, UINT i, UINT count, const void* values, UINT offset)
	{
		auto& a = r.args[i];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() < offset + count)
			a.constants.resize(offset + count);
		memcpy(a.constants.data() + offset, values, count * 4);
	}

	__declspec(noinline) void ConstantSeen(Recording& r, UINT i, UINT value, UINT offset)
	{
		auto& a = r.args[i];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() <= offset)
			a.constants.resize(offset + 1);
		a.constants[offset] = value;
	}

	void STDMETHODCALLTYPE HookSetConstant(ID3D12GraphicsCommandList* list, UINT i, UINT value, UINT offset)
	{
		if (auto r = On(list))
			ConstantSeen(*r, i, value, offset);
		return setConstant(list, i, value, offset);
	}

	void STDMETHODCALLTYPE HookSetConstants(ID3D12GraphicsCommandList* list, UINT i, UINT count, const void* values,
		UINT offset)
	{
		if (auto r = On(list))
			ConstantsSeen(*r, i, count, values, offset);
		return setConstants(list, i, count, values, offset);
	}

	void STDMETHODCALLTYPE HookSetCbv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_CBV, address);
		return setCbv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetSrv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_SRV, address);
		return setSrv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetUav(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_UAV, address);
		return setUav(list, i, address);
	}

	__declspec(noinline) void DispatchSeen(ID3D12GraphicsCommandList* list, Recording* r, UINT x, UINT y, UINT z)
	{
		if (r->cm)
			return CmDispatch(*r, x, y, z);
		if (Shared(*r, x, y, z))
			return;
		Retime(*r);

		if (r->sharp && r->shader && r->captured.empty())
		{
			const Layer layer = r->shader->layer;
			if (layer == Layer::Stem || layer == Layer::StemLow)
			{
				r->stem = { r->shader, r->rootSignature, r->pso, r->args, { x, y, z } };
				{
					std::scoped_lock guard(lock);
					r->mapped = !port.failed && RecordStem(*r) == Result::Done;
				}
				Plugin::motionMapRan = r->mapped;
				if (!r->mapped)
					return dispatch(list, x, y, z);
				// XeFG's state as it left it
				return Apply(list, r->rootSignature, r->pso, r->args);
			}
			else if (layer == Layer::Blend)
			{
				Result result;
				{
					const Capture blend{ r->shader, r->rootSignature, r->pso, r->args, { x, y, z } };
					const auto* words = Constants(blend);
					std::scoped_lock guard(lock);
					// A mapped stem's kernels are all there, whatever failed since
					result = port.failed && !r->mapped ? Result::Failed : RecordBlend(*r, blend);
					if (result == Result::Done && !port.failed)
						Plugin::cleanUiRan = RecordClean(*r, blend);
					if (r->stem.shader)
						r->stem.shader->blended = result == Result::Done && words && (*words)[15] == 0;
				}
				if (result == Result::Failed)
				{
					static bool logged = false;
					if (!std::exchange(logged, true))
						Log::Warn("Sharp blend: XeFG's passes weren't as expected, XeFG's own blend runs");
				}
				if (result != Result::Done)
					dispatch(list, x, y, z);
				else
					Apply(list, r->rootSignature, r->pso, r->args);
				r->blended = true;
				return;
			}
		}

		if (r->path == Path::None)
			return dispatch(list, x, y, z);

		// A dispatch that isn't of the part being captured: the part is incomplete and must run before it
		if (!r->captured.empty() &&
			(!r->shader || PartOf(r->shader->layer) != PartOf(r->captured.front().shader->layer)))
			Fail(*r, PartOf(r->captured.front().shader->layer));

		if (!r->shader || r->shader->layer >= Layer::FlowUp || partOff[PartOf(r->shader->layer)] ||
			!Ports(r->path, PartOf(r->shader->layer)))
			return dispatch(list, x, y, z);

		r->captured.push_back({ r->shader, r->rootSignature, r->pso, r->args, { x, y, z } });
		// The last dispatch of a part: a head, or the U-Net's second 35852
		const Layer layer = r->shader->layer;
		const bool unet = layer == Layer::UNet9 && r->captured.size() == UNetLayers;
		if (layer != Layer::CoarseHead && layer != Layer::RefineHead && !unet)
			return;

		auto result = Result::Failed;
		{
			std::scoped_lock guard(lock);
			if (!port.failed)
				result = layer == Layer::CoarseHead ? IsPart(r->captured, Layer::CoarseIn) ? RecordCoarse(*r) : Result::Failed :
					layer == Layer::RefineHead ? IsPart(r->captured, Layer::RefineIn) ? RecordRefine(*r) : Result::Failed :
					IsUNet(r->captured) ? RecordUNet(*r) : Result::Failed;
		}

		partPorted[PartOf(layer)] = result == Result::Done;
		if (result == Result::NotReady)
		{
			// The kernels are being created, XeFG's own shaders run meanwhile
			Replay(*r);
		}
		else if (result == Result::Failed)
		{
			Fail(*r, PartOf(layer));
			return;
		}

		r->captured.clear();
		// XeFG's state as it left it
		Apply(list, r->rootSignature, r->pso, r->args);
	}

	void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z)
	{
		if (auto r = On(list))
			return DispatchSeen(list, r, x, y, z);
		return dispatch(list, x, y, z);
	}

	void Hook(ID3D12GraphicsCommandList* list)
	{
		// ponytail: patches the shared vtable of each command list class XeFG records into for good, other lists pass
		// through
		static constexpr VtableHooks::Classes<Methods>::Hooks hooks{
			{ "SetPipelineState", &HookSetPipelineState }, { "SetComputeRootSignature", &HookSetRootSignature },
			{ "SetComputeRootDescriptorTable", &HookSetTable }, { "SetComputeRoot32BitConstant", &HookSetConstant },
			{ "SetComputeRoot32BitConstants", &HookSetConstants }, { "SetComputeRootConstantBufferView", &HookSetCbv },
			{ "SetComputeRootShaderResourceView", &HookSetSrv }, { "SetComputeRootUnorderedAccessView", &HookSetUav },
			{ "Dispatch", &HookDispatch },
		};
		const size_t count = listClasses.Size();
		if (!listClasses.Hook(list, D3D12Vtables::GraphicsCommandListMethods, hooks))
		{
			if (!off.exchange(true))
				Log::Warn("Network port: XeFG records into a command list class that can't be hooked ({} are), not ported", count);
		}
		else if (count > 0 && listClasses.Size() > count)
			Log::Info("Network port: XeFG records into another command list class ({} so far)", listClasses.Size());
	}

	// 0 in an environment variable of the dll's turns something off for good
	bool TurnedOff(const char* variable, const char* what)
	{
		char setting[8]{};
		const bool zero = GetEnvironmentVariableA(variable, setting, sizeof(setting)) && setting[0] == '0';
		if (zero)
			Log::Info("{} ({}=0)", what, variable);
		return zero;
	}

	bool OwnFlowTime()
	{
		static const bool own = TurnedOff("DLSSG_TO_XEFG_FLOW_TIME", "Interpolation time: XeFG's flow nets get the frame's time");
		return own;
	}

	// Until End, XeFG's splat on list is the dll's
	void PadSplat(ID3D12GraphicsCommandList* list)
	{
		static const bool own = TurnedOff("DLSSG_TO_XEFG_PADDED_SPLAT", "Half-res motion vectors: XeFG's own splat");
		if (own || !list)
			return;

		Hook(list);
		padSplat = true;
	}

	// Pairs XeFG released its pipeline of (only this list holds it): XeFG's previous contexts'
	void DropSplats()
	{
		std::scoped_lock guard(splatLock);
		std::erase_if(splats, [](const Splat& s) { s.xefg->AddRef(); return s.xefg->Release() == 1; });
	}

	// The same of the shaders, with lock held
	void DropShaders()
	{
		for (auto it = shaders.begin(); it != shaders.end();)
		{
			it->second.pso->AddRef();
			it = it->second.pso->Release() == 1 ? shaders.erase(it) : std::next(it);
		}
	}
} // namespace

void NetworkPort::OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* xefgRootSignature, const void* blob, size_t size)
{
	if (!pso || !blob || creatingKernel)
		return;

	const uint64_t hash = Fnv(blob, size);

	for (const auto& known : SplatShaders)
	{
		if (known.size != size || known.hash != hash)
			continue;

		ComPtr<ID3D12Device> device;
		if (FAILED(pso->GetDevice(IID_PPV_ARGS(&device))))
			return;

		const auto create = [&device](const void* signature, size_t signatureSize, std::span<const uint8_t> shader,
			ComPtr<ID3D12RootSignature>& rootSignature, ComPtr<ID3D12PipelineState>& pipeline)
			{
				D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
				desc.CS = { shader.data(), shader.size() };
				creatingKernel = true;
				const bool created = SUCCEEDED(device->CreateRootSignature(0, signature, signatureSize,
					IID_PPV_ARGS(&rootSignature))) && (desc.pRootSignature = rootSignature.Get(), true) &&
					SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline)));
				creatingKernel = false;
				return created;
			};

		Splat splat{ pso };

		// It runs under the root signature XeFG sets, which has to be the very one it's created with. The one in XeFG's shader
		// can be another: ReShade addons like RenoDX add parameters to those created through ReShade's device
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ xefgRootSignature, { known.padded.data(), known.padded.size() } };
		creatingKernel = true;
		const bool padded = xefgRootSignature && SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&splat.padded)));
		creatingKernel = false;

		if (!padded)
			Log::Warn("Padded motion vector splat: the pipeline couldn't be created, XeFG's own is used");

		if ((known.cmFlows || CmFlowsOnHlsl()) &&
			!create(XeFGFlowScale, sizeof(XeFGFlowScale), XeFGFlowScale, splat.scaleRootSignature, splat.scale))
			Log::Warn("Flow scaling: the pipeline couldn't be created, XeFG's flow nets get each frame's time");

		std::scoped_lock guard(splatLock);
		splats.push_back(std::move(splat));
		return;
	}

	if (off)
		return;
	const Known* known = nullptr;
	for (const auto& k : KnownShaders)
		if (k.size == size && !known && hash == k.hash)
			known = &k;

	{
		std::scoped_lock guard(lock);
		if (seen.size() < MaxSeen && !std::ranges::any_of(seen, [&](const Seen& s) { return s.size == size && s.hash == hash; }))
			seen.push_back({ size, hash, known != nullptr });
	}

	if (!known)
		return;

	Shader shader{ known->layer, known->clamp, {}, size == 6108, pso };
	ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
	const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc = nullptr;
	if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&deserializer))) ||
		FAILED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &desc)))
		return;

	for (UINT i = 0; i < desc->Desc_1_1.NumParameters; i++)
	{
		const auto& rp = desc->Desc_1_1.pParameters[i];
		Param param{ rp.ParameterType };
		if (rp.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
		{
			UINT offset = 0;
			for (UINT k = 0; k < rp.DescriptorTable.NumDescriptorRanges; k++)
			{
				const auto& range = rp.DescriptorTable.pDescriptorRanges[k];
				if (range.OffsetInDescriptorsFromTableStart != D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND)
					offset = range.OffsetInDescriptorsFromTableStart;
				param.ranges.push_back({ range.RangeType, range.BaseShaderRegister, range.NumDescriptors,
					range.RegisterSpace, offset });
				offset += range.NumDescriptors;
			}
		}
		else if (rp.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
			param.reg = rp.Constants.ShaderRegister, param.space = rp.Constants.RegisterSpace;
		else
			param.reg = rp.Descriptor.ShaderRegister, param.space = rp.Descriptor.RegisterSpace;
		shader.params.push_back(std::move(param));
	}

	ComPtr<ID3D12Device> device;
	for (const auto& stem : StemShaders)
		if (stem.low && stem.size == size && stem.hash == hash && SUCCEEDED(pso->GetDevice(IID_PPV_ARGS(&device))))
		{
			shader.map = true;
			shader.mapByDefault = MotionMapByDefault(device.Get());
			shader.inverted = stem.inverted;
		}

	std::scoped_lock guard(lock);
	shaders[pso] = std::move(shader);
}

void NetworkPort::Release(ID3D12Device* device)
{
	{
		// Their Vulkan objects can't outlive the device, whatever else keeps the pipelines alive. Not only when the port
		// ran on it: the splats are kept without it too
		std::scoped_lock guard(splatLock);
		std::erase_if(splats, [device](const Splat& s)
			{
				ComPtr<ID3D12Device> owner;
				return SUCCEEDED(s.xefg->GetDevice(IID_PPV_ARGS(&owner))) && owner.Get() == device;
			});
	}

	{
		std::scoped_lock guard(lock);
		if (port.device != device)
			return;

		port = Port{};
		generation++;
		shaders.clear();
	}

	// The kernels still queued are that device's, and so is the one the worker may be creating
	std::unique_lock guard(queue.mutex);
	queue.jobs.clear();
	queue.pending.clear();
	queue.total = queue.done = 0;
	queue.idle.wait(guard, [] { return !queue.busy; });
}

uint32_t NetworkPort::SubgroupSize(const void* blob)
{
	for (const auto& table : PortDotConvs)
		for (const auto& kind : table)
			for (const auto& conv : kind)
				if (conv.blob == blob)
					return conv.LANES;
	for (const auto& table : PortUNetDotLayers)
		for (const auto& sizeClass : table)
			for (const auto& layer : sizeClass)
				if (layer.blob == blob)
					return layer.LANES;
	return 32;
}

bool NetworkPort::MatricesFailed()
{
	std::scoped_lock guard(lock);
	return port.matrixTest == MatrixTest::Failed;
}

bool NetworkPort::CudaFailed(ID3D12Device* device)
{
	std::scoped_lock guard(lock);
	return port.device == device && (port.cudaFailed || port.cudaTest == CudaTest::Failed);
}

uint32_t NetworkPort::PortedParts()
{
	uint32_t count = 0;
	for (const auto& ported : partPorted)
		count += ported;
	return count;
}

NetworkPort::KernelProgress NetworkPort::Progress()
{
	const uint32_t total = queue.total, done = (std::min)(uint32_t(queue.done), total);
	return { done, total };
}

std::span<const uint8_t> NetworkPort::Replacement(ID3D12Device* device, const void* blob, size_t size)
{
	if (!blob)
		return {};

	for (const auto& stem : StemShaders)
	{
		if (stem.size != size || Fnv(blob, size) != stem.hash)
			continue;

		const bool own = !stemOff && OwnShaders(Plugin::options.rdna4Shaders, IsRdna4(device), "DLSSG_TO_XEFG_STEM");
		static int logged = -1;
		if (std::exchange(logged, int(own)) != int(own))
			Log::Info("Stem: {} shader", own ? "the dll's" : "XeFG's own");
		return own ? stem.own : std::span<const uint8_t>{};
	}

	if (!flowUnscaled)
		for (const auto& k : KnownShaders)
			if (k.layer == Layer::FlowUp && k.size == size && Fnv(blob, size) == k.hash)
				return XeFGFlowUp;

	return {};
}

void NetworkPort::ReplacementFailed(std::span<const uint8_t> replacement, const char* why)
{
	const bool flow = replacement.data() == XeFGFlowUp;
	Log::Warn("{}: {}, using XeFG's shader", flow ? "Flow upsample" : "Stem", why);
	(flow ? flowUnscaled : stemOff) = true;
}

void NetworkPort::Begin(ID3D12GraphicsCommandList* list, Path path, float time, Pair pair, bool paddedSplat, bool sharp,
	Bare bare)
{
	for (uint32_t part = 0; part < Parts; part++)
		if (!Ports(path, part))
			partPorted[part] = false;

	if (paddedSplat)
		PadSplat(list);
	DropSplats();

	{
		// Whatever this evaluation turns out to record, a pair's first one ends the flows of the pair before
		std::scoped_lock guard(lock);
		DropShaders();
		if (pair.first || !pair.key)
			pairFlows = {};
	}

	static const bool disabled = TurnedOff("DLSSG_TO_XEFG_PORT", "Network port: off");

	if (disabled)
		path = Path::None;
	if (OwnFlowTime())
		time = 0.0f;

	if (off || (path == Path::None && time <= 0.0f && !sharp) || !list)
		return;

	Hook(list);
	if (off)
		return;

	// Before XeFG sets anything on the list: the self-test leaves its own pipeline and root signature there
	if (path == Path::CooperativeMatrix && !MatricesTested(list))
		path = Path::None;
	// The same for the CUDA kernels' self-test, whose launches leave nothing on the list
	if (path == Path::Cuda && !CudaTested(list))
		path = Path::None;
	if (path == Path::None)
		for (auto& ported : partPorted)
			ported = false;
	if (path == Path::None && time <= 0.0f && !sharp)
		return;

	auto& r = current;
	r = Recording{ list, path, time };
	r.sharp = sharp;
	r.bare = bare;
	Plugin::cleanUiRan = false;
	recording = &r;

	std::scoped_lock guard(lock);
	if (time > 0.0f && !shareOff)
	{
		r.pair = pair.key;
		// The buffers hold flows of nets that ran at 0.5, which is what the flow upsample scales
		if (!pair.first && pair.key && pairFlows.key == pair.key && pairFlows.dispatches)
			r.reuse = true, r.retimed = 2, r.span = pairFlows.dispatches;
	}
	// Tensors of other sizes are surely done after a while
	if (port.retired.size() > 64)
		port.retired.erase(port.retired.begin(), port.retired.begin() + 32);
}

bool NetworkPort::CmFlowsOnHlsl()
{
	static const bool on = []
		{
			char setting[8]{};
			return GetEnvironmentVariableA("DLSSG_TO_XEFG_CM_FLOWS", setting, sizeof(setting)) && strcmp(setting, "18") == 0;
		}();
	return on;
}

float NetworkPort::BeginCm(ID3D12GraphicsCommandList* list, float time, Pair pair, bool paddedSplat)
{
	for (auto& ported : partPorted)
		ported = false;

	if (paddedSplat)
		PadSplat(list);
	DropSplats();

	const auto isStem = [](const auto& s) { return s.second.layer == Layer::Stem || s.second.layer == Layer::StemLow; };
	const auto scales = [](const Splat& s) { return s.scale != nullptr; };
	{
		std::scoped_lock guard(lock, splatLock);
		DropShaders();
		if (pair.first || !pair.key)
			cmPairFlows = {};

		// Without the two passes that need the time back XeFG keeps it
		if (!list || time <= 0.0f || OwnFlowTime() || cmOff || std::ranges::none_of(shaders, isStem) ||
			std::ranges::none_of(splats, scales))
			return 0.0f;
	}

	Hook(list);
	if (off)
		return 0.0f;
	BarrierHook::Install(list);

	auto& r = current;
	r = Recording{ list, Path::None, time };
	r.cm = true;
	r.first = pair.first;
	recording = &r;

	std::scoped_lock guard(lock);
	if (!cmShareOff)
	{
		r.pair = pair.key;
		r.reuse = !pair.first && pair.key && cmPairFlows.key == pair.key;
	}
	return 0.5f;
}

// XeFG makes what a pass wrote readable right after it. The splat's barriers wait with it
bool NetworkPort::TakeBarriers(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
{
	auto r = On(list);
	if (!r || !r->cm)
		return false;

	if (r->pending)
	{
		r->held.insert(r->held.end(), barriers, barriers + count);
		return true;
	}

	for (UINT i = 0; i < count && !r->passed; i++)
		if (barriers[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION &&
			barriers[i].Transition.StateBefore == D3D12_RESOURCE_STATE_UNORDERED_ACCESS &&
			barriers[i].Transition.StateAfter == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
			r->written = barriers[i].Transition.pResource;
	return false;
}

void NetworkPort::End()
{
	padSplat = false;

	if (recording && recording->cm)
	{
		auto& r = *std::exchange(recording, nullptr);
		if (r.pending)
			CmResolve(r, false);
		if (!r.passed && !r.before.empty())
			CmFail("XeFG's splat isn't one it knows");

		std::scoped_lock guard(lock);
		if (r.first && r.pair && r.shareable && !cmOff)
		{
			cmPairFlows.key = r.pair;
			std::ranges::copy(r.before | std::views::drop(1), cmPairFlows.pipelines.begin());
		}
		return;
	}

	if (recording && recording->pair)
	{
		auto& r = *recording;
		// XeFG never got to the flow upsample
		if (r.reuse && r.between)
			Unshare(r);

		std::scoped_lock guard(lock);
		if (!r.reuse && !r.between && r.span && r.retimed == 2 && r.scaled && !shareOff)
			pairFlows = { r.pair, r.span };
		else if (!r.left)
			pairFlows = {};
	}

	// An evaluation XeFG records nothing in, after a cut for one, has no stem either
	if (recording && recording->sharp && recording->stem.shader && !recording->blended)
	{
		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Warn("Sharp blend: XeFG's blend isn't one it knows, XeFG's own runs");
	}

	if (recording && !recording->captured.empty())
	{
		// XeFG stopped in the middle of a ported part: that part is XeFG's from here on, the others stay
		Log::Error("Network port: {} of XeFG's dispatches left over, recording them", recording->captured.size());
		partOff[PartOf(recording->captured.front().shader->layer)] = true;
		Replay(*recording);
		Apply(recording->list, recording->rootSignature, recording->pso, recording->args);
	}
	recording = nullptr;
}
