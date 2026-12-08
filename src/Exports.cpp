// The nvngx_dlssg exports. XeFG has no Vulkan API, on Vulkan it runs on D3D12OnVk, and so it does on vkd3d-proton
// where that gets it the network port's cooperative matrix kernels
#include "D3D12OnVk.h"
#include "FrameGenerator.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Plugin.h"
#include "Util.h"

#include <dxgi.h>

#include <atomic>
#include <map>
#include <vector>

#define NGX_EXPORT extern "C" __declspec(dllexport)

// vkd3d-proton's window to the Vulkan objects behind its D3D12 ones (vkd3d_device_vkd3d_ext.idl)
MIDL_INTERFACE("39da4e09-bd1c-4198-9fae-86bbe3be41fd")
ID3D12DXVKInteropDevice : public IUnknown
{
	virtual HRESULT STDMETHODCALLTYPE GetDXGIAdapter(REFIID iid, void** object) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetInstanceExtensions(UINT* count, const char** extensions) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetDeviceExtensions(UINT* count, const char** extensions) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetDeviceFeatures(const VkPhysicalDeviceFeatures2** features) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetVulkanHandles(VkInstance* instance, VkPhysicalDevice* physicalDevice,
		VkDevice* device) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetVulkanQueueInfo(ID3D12CommandQueue* queue, VkQueue* vkQueue, UINT32* family) = 0;
	virtual void STDMETHODCALLTYPE GetVulkanImageLayout(ID3D12Resource* resource, D3D12_RESOURCE_STATES state,
		VkImageLayout* layout) = 0;
	virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo(ID3D12Resource* resource, UINT64* handle, UINT64* offset) = 0;
	virtual HRESULT STDMETHODCALLTYPE LockCommandQueue(ID3D12CommandQueue* queue) = 0;
	virtual HRESULT STDMETHODCALLTYPE UnlockCommandQueue(ID3D12CommandQueue* queue) = 0;
};

MIDL_INTERFACE("902d8115-59eb-4406-9518-fe00f991ee65")
ID3D12DXVKInteropDevice1 : public ID3D12DXVKInteropDevice
{
	virtual HRESULT STDMETHODCALLTYPE GetVulkanResourceInfo1(ID3D12Resource* resource, UINT64* handle, UINT64* offset,
		VkFormat* format) = 0;
	virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandQueue(const D3D12_COMMAND_QUEUE_DESC* desc, UINT32 family,
		ID3D12CommandQueue** queue) = 0;
	virtual HRESULT STDMETHODCALLTYPE CreateInteropCommandAllocator(D3D12_COMMAND_LIST_TYPE type, UINT32 family,
		ID3D12CommandAllocator** allocator) = 0;
	virtual HRESULT STDMETHODCALLTYPE BeginVkCommandBufferInterop(ID3D12CommandList* list, VkCommandBuffer* commandBuffer) = 0;
	virtual HRESULT STDMETHODCALLTYPE EndVkCommandBufferInterop(ID3D12CommandList* list) = 0;
};

// The handle given out is ours, the caller hands it back untouched
struct FeatureHandle : NGXHandle
{
	std::shared_ptr<FrameGenerator> generator;

	// vkd3d-proton's device where the generator can run on a D3D12OnVk device over its Vulkan device (see
	// OnVkd3dVulkan), and whether it does
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12DXVKInteropDevice1> interop;
	bool onVulkan = false;
};

// The D3D12OnVk device the Vulkan exports' features run on, and the D3D12 ones' on vkd3d-proton: created by the
// first CreateFeature, over the game's Vulkan device or vkd3d-proton's
static D3D12OnVk::DeviceInfo vulkanInfo;
static ComPtr<ID3D12Device> vulkanDevice;

static void ReleaseVulkanDevice()
{
	if (vulkanDevice)
	{
		NetworkPort::Release(vulkanDevice.Get());
		D3D12OnVk::ReleaseHeld(vulkanDevice.Get());
	}

	vulkanDevice.Reset();
}

// FrameGenerator's view of the parameters where it runs on a D3D12OnVk device: the caller's resources become that
// device's, alive until the evaluation returns
class WrappedParameters : public NGXParameter
{
public:
	explicit WrappedParameters(NGXParameter& params) : params(params) {}

	void Set(const char* name, unsigned long long value) override { params.Set(name, value); }
	void Set(const char* name, float value) override { params.Set(name, value); }
	void Set(const char* name, double value) override { params.Set(name, value); }
	void Set(const char* name, unsigned int value) override { params.Set(name, value); }
	void Set(const char* name, int value) override { params.Set(name, value); }
	void Set(const char* name, ID3D11Resource* value) override { params.Set(name, value); }
	void Set(const char* name, ID3D12Resource* value) override { params.Set(name, value); }
	void Set(const char* name, void* value) override { params.Set(name, value); }

	NGXResult Get(const char* name, unsigned long long* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, float* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, double* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, unsigned int* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, int* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, ID3D11Resource** value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, void** value) const override { return params.Get(name, value); }

	void Reset() override { params.Reset(); }

protected:
	NGXParameter& params;
};

// vkd3d-proton's resources as the Vulkan images behind them. A resource asked for twice is the same wrapped image,
// which tracks the layout it is in
class Vkd3dParameters : public WrappedParameters
{
public:
	Vkd3dParameters(NGXParameter& params, ID3D12Device* device, ID3D12DXVKInteropDevice1* interop)
		: WrappedParameters(params), device(device), interop(interop) {}

	NGXResult Get(const char* name, ID3D12Resource** value) const override
	{
		ID3D12Resource* resource = nullptr;
		if (params.Get(name, &resource) != NGX_SUCCESS || !resource)
			return NGX_FAIL;

		auto& wrapped = resources[resource];
		if (!wrapped)
		{
			UINT64 image = 0, offset = 0;
			VkFormat format = VK_FORMAT_UNDEFINED;
			if (FAILED(interop->GetVulkanResourceInfo1(resource, &image, &offset, &format)) || !image)
				return NGX_FAIL;

			wrapped.Attach(D3D12OnVk::WrapImage(device, reinterpret_cast<VkImage>(image), format, resource->GetDesc(),
				[interop = interop, resource](D3D12_RESOURCE_STATES state)
				{
					VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
					interop->GetVulkanImageLayout(resource, state, &layout);
					return layout;
				}));
		}

		if (!wrapped)
			return NGX_FAIL;

		*value = wrapped.Get();
		return NGX_SUCCESS;
	}

private:
	ID3D12Device* device;
	ID3D12DXVKInteropDevice1* interop;
	mutable std::map<ID3D12Resource*, ComPtr<ID3D12Resource>> resources;
};

// The D3D12OnVk device over vkd3d-proton's Vulkan device, for a D3D12 device that is vkd3d-proton's and whose Vulkan
// device runs the network port's cooperative matrix kernels: XeFG's shaders are as fast through vkd3d-proton itself,
// but its D3D12 has no int8 wave matrices. Null for every other device. DLSSG_TO_XEFG_VKD3D_INTEROP=0 turns it off
static ID3D12Device* Vkd3dVulkanDevice(ID3D12Device* device, ComPtr<ID3D12DXVKInteropDevice1>& interop)
{
	char setting[8]{};
	if (GetEnvironmentVariableA("DLSSG_TO_XEFG_VKD3D_INTEROP", setting, sizeof(setting)) && setting[0] == '0')
		return nullptr;

	if (HRESULT hr = device->QueryInterface(IID_PPV_ARGS(&interop)); FAILED(hr))
	{
		Log::Debug("vkd3d-proton: no interop interface ({:X})", (uint32_t)hr);
		return nullptr;
	}

	D3D12OnVk::DeviceInfo info;
	// The Vulkan entry points vkd3d-proton's handles are from: Wine's own on Wine, which it loads in place of the loader
	auto vulkan = GetModuleHandleW(L"winevulkan.dll");
	if (!vulkan)
		vulkan = LoadLibraryW(L"vulkan-1.dll");

	info.getInstanceProcAddr = vulkan ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(
		GetProcAddress(vulkan, "vkGetInstanceProcAddr")) : nullptr;

	if (!info.getInstanceProcAddr || FAILED(interop->GetVulkanHandles(&info.instance, &info.physicalDevice, &info.device)) ||
		!info.device)
	{
		Log::Warn("vkd3d-proton: no Vulkan handles (vulkan-1.dll {})", (const void*)vulkan);
		interop.Reset();
		return nullptr;
	}

	// One game device at a time: a new one's features find the old one gone
	if (vulkanDevice && vulkanInfo.device != info.device)
		ReleaseVulkanDevice();

	if (!vulkanDevice)
	{
		// The device has to have enabled what the kernels use, which the GPU having it doesn't say
		const VkPhysicalDeviceFeatures2* features = nullptr;
		bool matrices = false, coordinates = false, subgroups = false;
		interop->GetDeviceFeatures(&features);

		for (auto next = static_cast<const VkBaseInStructure*>(features ? features->pNext : nullptr); next; next = next->pNext)
		{
			if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR)
				matrices = reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(next)->cooperativeMatrix;
			else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
			{
				auto f = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(next);
				subgroups = f->subgroupSizeControl && f->computeFullSubgroups;
			}
			else if (next->sType == static_cast<VkStructureType>(1000659000))
			{
				// VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT, its fifth feature
				coordinates = reinterpret_cast<const VkBool32*>(next + 1)[4];
			}
		}

		// RADV compiles SPIR-V by what the GPU can do, whatever the device enabled: vkd3d-proton only enables the
		// element coordinates from 3.2 on
		VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
		VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver };
		if (auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
			info.getInstanceProcAddr(info.instance, "vkGetPhysicalDeviceProperties2")))
			get(info.physicalDevice, &properties);

		const bool enabled = matrices && coordinates && subgroups;
		if (!enabled && driver.driverID != VK_DRIVER_ID_MESA_RADV)
		{
			Log::Info("vkd3d-proton: its Vulkan device has no cooperative matrices for the network port (matrices: {}, "
				"coordinates: {}, subgroup size: {}), XeFG runs on its D3D12", matrices, coordinates, subgroups);
			interop.Reset();
			return nullptr;
		}

		if (!enabled)
			Log::Info("vkd3d-proton: cooperative matrix features not enabled on its device (matrices: {}, coordinates: {}, "
				"subgroup size: {}), RADV takes them anyway", matrices, coordinates, subgroups);

		vulkanInfo = info;
		vulkanDevice.Attach(D3D12OnVk::CreateDevice(vulkanInfo));
	}

	if (!vulkanDevice || !D3D12OnVk::CooperativeMatrices(vulkanDevice.Get()))
	{
		interop.Reset();
		return nullptr;
	}

	static const bool logged = (Log::Info("vkd3d-proton: XeFG can run on its Vulkan device, for cooperative matrices"), true);
	return vulkanDevice.Get();
}

static NGXResult Init()
{
	static const bool logged = []
		{
			Log::Info("dlssg-to-xefg, XeFG replacing DLSS Frame Generation. Free software under GPLv3, if you paid for "
				"it you've been scammed");
			return true;
		}();

	return XeFG::Load() ? NGX_SUCCESS : NGX_FAIL_FEATURE_NOT_SUPPORTED;
}

// Where a feature on vkd3d-proton runs, by which side has int8 matrices to run XeFG's network on: only its Vulkan
// device (cooperative matrices) there, only its D3D12 (AMD's intrinsics or LinAlg) or neither there, and with both the
// tab's switch decides, which is only shown then
static bool OnVkd3dVulkan(const FeatureHandle& feature)
{
	const bool vulkan = feature.interop && vulkanDevice && !NetworkPort::MatricesFailed();
	const auto d3d12 = vulkan ? WaveMatrix::Prepare(feature.device.Get()) : WaveMatrix::Support{};
	const bool both = d3d12.amdIntrinsics || d3d12.linAlg;

	Plugin::vkd3dVulkanAvailable = both;
	return vulkan && (!both || Plugin::options.vkd3dVulkan);
}

static NGXResult CreateFrameGenerator(ID3D12Device* device, NGXHandle** handle)
{
	static std::atomic_uint32_t nextId = 1;

	// The XeFG context is created on the first evaluation, once the resources are known
	auto feature = new FeatureHandle{ { nextId++ } };
	feature->device = device;

	if (!D3D12OnVk::IsDevice(device) && Vkd3dVulkanDevice(device, feature->interop))
		feature->onVulkan = OnVkd3dVulkan(*feature);

	feature->generator = std::make_shared<FrameGenerator>(feature->onVulkan ? vulkanDevice.Get() : device);
	*handle = feature;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init(unsigned long long, const wchar_t*, ID3D12Device*, const void*, uint32_t)
{
	return Init();
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device*, uint32_t,
	const void*)
{
	return Init();
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown()
{
	DeferredDestroy::Collect(true);
	ReleaseVulkanDevice();
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*) { return NVSDK_NGX_D3D12_Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetScratchBufferSize(uint32_t, const NGXParameter*, size_t* size)
{
	if (!size)
		return NGX_FAIL_INVALID_PARAMETER;

	*size = 0;
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetFeatureRequirements(IDXGIAdapter*, const void*,
	NGXFeatureRequirement* requirement)
{
	if (!requirement)
		return NGX_FAIL_INVALID_PARAMETER;

	requirement->FeatureSupported = 0;
	requirement->MinHWArchitecture = 0;
	strcpy_s(requirement->MinOSVersion, "10.0.0");

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* cmdList, uint32_t feature,
	NGXParameter* params, NGXHandle** handle)
{
	if (!cmdList || !params || !handle)
		return NGX_FAIL_INVALID_PARAMETER;

	if (feature != NGX_FEATURE_FRAME_GENERATION || Init() != NGX_SUCCESS)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	ComPtr<ID3D12Device> device;
	if (FAILED(cmdList->GetDevice(IID_PPV_ARGS(&device))))
		return NGX_FAIL_PLATFORM_ERROR;

	return CreateFrameGenerator(device.Get(), handle);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle)
{
	if (!handle)
		return NGX_FAIL_INVALID_PARAMETER;

	auto feature = static_cast<FeatureHandle*>(handle);
	DeferredDestroy::Add(std::move(feature->generator));
	delete feature;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* cmdList, const NGXHandle* handle,
	NGXParameter* params, void*)
{
	if (!cmdList || !handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	DeferredDestroy::Collect();

	// The handle is ours, const only in NGX's signature
	auto feature = const_cast<FeatureHandle*>(static_cast<const FeatureHandle*>(handle));

	// A feature moves between vkd3d-proton's D3D12 and its Vulkan device with a new generator at the next pair's
	// first frame: for the tab's switch, and when the Vulkan device's matrices turn out not to be the kernels'
	if (const bool wanted = feature->interop && OnVkd3dVulkan(*feature);
		wanted != feature->onVulkan && params->GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1) <= 1)
	{
		Log::Info("vkd3d-proton: XeFG moves to its {}", wanted ? "Vulkan device" : "D3D12");
		DeferredDestroy::Add(std::move(feature->generator));
		feature->generator = std::make_shared<FrameGenerator>(wanted ? vulkanDevice.Get() : feature->device.Get());
		feature->onVulkan = wanted;
	}

	if (!feature->onVulkan)
		return feature->generator->Evaluate(cmdList, *params);

	// vkd3d-proton hands out the Vulkan command buffer its list records into, and takes its own state for lost
	if (!vulkanDevice)
		return NGX_FAIL_INVALID_PARAMETER;

	VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
	if (FAILED(feature->interop->BeginVkCommandBufferInterop(cmdList, &commandBuffer)) || !commandBuffer)
		return NGX_FAIL_PLATFORM_ERROR;

	ComPtr<ID3D12GraphicsCommandList> wrapped;
	wrapped.Attach(D3D12OnVk::WrapCommandBuffer(vulkanDevice.Get(), commandBuffer));

	Vkd3dParameters vkd3dParams(*params, vulkanDevice.Get(), feature->interop.Get());
	const NGXResult result = feature->generator->Evaluate(wrapped.Get(), vkd3dParams);
	D3D12OnVk::RestoreLayouts(wrapped.Get());
	feature->interop->EndVkCommandBufferInterop(cmdList);
	return result;
}

static NGXResult GetCurrentSettingsCallback(NGXHandle* handle, NGXParameter* params)
{
	if (!handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.MustCallEval", 1);
	params->Set("DLSSG.BurstCaptureRunning", 0);

	return NGX_SUCCESS;
}

static NGXResult EstimateVRAMCallback(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
	uint32_t, size_t* estimatedSize)
{
	// A guess, same as dlssg-to-fsr3
	if (estimatedSize)
		*estimatedSize = 300 * 1024 * 1024;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_PopulateParameters_Impl(NGXParameter* params)
{
	if (!params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.GetCurrentSettingsCallback", reinterpret_cast<void*>(&GetCurrentSettingsCallback));
	params->Set("DLSSG.EstimateVRAMCallback", reinterpret_cast<void*>(&EstimateVRAMCallback));
	params->Set("DLSSG.MultiFrameCountMax", (int)FrameGenerator::MaxFrames);
	// Asked before Init too (OptiScaler does when it loads this dll), XeFG is searched for once
	params->Set("FrameInterpolation.SupportsInterpolationTime", XeFG::Load() && XeFG::SupportsTime() ? 1 : 0);

	return NGX_SUCCESS;
}

// Vulkan, the same exports as OptiScaler calls them. Images become D3D12OnVk resources
class VulkanParameters : public WrappedParameters
{
public:
	VulkanParameters(NGXParameter& params, ID3D12Device* device) : WrappedParameters(params), device(device) {}

	NGXResult Get(const char* name, ID3D12Resource** value) const override
	{
		void* pointer = nullptr;
		if (params.Get(name, &pointer) != NGX_SUCCESS || !pointer)
			return NGX_FAIL;

		auto resource = static_cast<const NGXResourceVK*>(pointer);
		if (resource->Type != NGX_RESOURCE_VK_TYPE_IMAGE_VIEW)
			return NGX_FAIL;

		auto& info = resource->Resource.ImageViewInfo;
		ComPtr<ID3D12Resource> wrapped;
		wrapped.Attach(D3D12OnVk::WrapImage(device, info.Image, info.Format, info.Width, info.Height, resource->ReadWrite));
		if (!wrapped)
			return NGX_FAIL;

		*value = wrapped.Get();
		resources.push_back(std::move(wrapped));
		return NGX_SUCCESS;
	}

private:
	ID3D12Device* device;
	mutable std::vector<ComPtr<ID3D12Resource>> resources;
};

static NGXResult VulkanInit(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device,
	PFN_vkGetInstanceProcAddr getInstanceProcAddr, PFN_vkGetDeviceProcAddr getDeviceProcAddr)
{
	if (!getInstanceProcAddr)
	{
		getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
			GetProcAddress(LoadLibraryW(L"vulkan-1.dll"), "vkGetInstanceProcAddr"));
	}

	vulkanInfo = { getInstanceProcAddr, getDeviceProcAddr, instance, physicalDevice, device };
	return Init();
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, PFN_vkGetInstanceProcAddr getInstanceProcAddr,
	PFN_vkGetDeviceProcAddr getDeviceProcAddr, const void*, uint32_t)
{
	return VulkanInit(instance, physicalDevice, device, getInstanceProcAddr, getDeviceProcAddr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init_Ext(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, uint32_t, const void*)
{
	return VulkanInit(instance, physicalDevice, device, nullptr, nullptr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init_Ext2(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, PFN_vkGetInstanceProcAddr getInstanceProcAddr,
	PFN_vkGetDeviceProcAddr getDeviceProcAddr, uint32_t, const void*)
{
	return VulkanInit(instance, physicalDevice, device, getInstanceProcAddr, getDeviceProcAddr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Shutdown()
{
	DeferredDestroy::Collect(true);
	ReleaseVulkanDevice();
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Shutdown1(VkDevice) { return NVSDK_NGX_VULKAN_Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_GetScratchBufferSize(uint32_t feature, const NGXParameter* params, size_t* size)
{
	return NVSDK_NGX_D3D12_GetScratchBufferSize(feature, params, size);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_GetFeatureRequirements(VkInstance, VkPhysicalDevice, const void* info,
	NGXFeatureRequirement* requirement)
{
	return NVSDK_NGX_D3D12_GetFeatureRequirements(nullptr, info, requirement);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_CreateFeature1(VkDevice, VkCommandBuffer cmdBuffer, uint32_t feature,
	NGXParameter* params, NGXHandle** handle)
{
	if (!cmdBuffer || !params || !handle)
		return NGX_FAIL_INVALID_PARAMETER;

	if (feature != NGX_FEATURE_FRAME_GENERATION || Init() != NGX_SUCCESS || !vulkanInfo.device)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	if (!vulkanDevice)
		vulkanDevice.Attach(D3D12OnVk::CreateDevice(vulkanInfo));

	if (!vulkanDevice)
		return NGX_FAIL_PLATFORM_ERROR;

	return CreateFrameGenerator(vulkanDevice.Get(), handle);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_CreateFeature(VkCommandBuffer cmdBuffer, uint32_t feature, NGXParameter* params,
	NGXHandle** handle)
{
	return NVSDK_NGX_VULKAN_CreateFeature1(vulkanInfo.device, cmdBuffer, feature, params, handle);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_ReleaseFeature(NGXHandle* handle) { return NVSDK_NGX_D3D12_ReleaseFeature(handle); }

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_EvaluateFeature(VkCommandBuffer cmdBuffer, const NGXHandle* handle,
	NGXParameter* params, void*)
{
	if (!cmdBuffer || !handle || !params || !vulkanDevice)
		return NGX_FAIL_INVALID_PARAMETER;

	DeferredDestroy::Collect();

	ComPtr<ID3D12GraphicsCommandList> cmdList;
	cmdList.Attach(D3D12OnVk::WrapCommandBuffer(vulkanDevice.Get(), cmdBuffer));

	VulkanParameters vulkanParams(*params, vulkanDevice.Get());
	return static_cast<const FeatureHandle*>(handle)->generator->Evaluate(cmdList.Get(), vulkanParams);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_PopulateParameters_Impl(NGXParameter* params)
{
	return NVSDK_NGX_D3D12_PopulateParameters_Impl(params);
}
