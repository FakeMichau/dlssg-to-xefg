// vkd3d-proton's window to the Vulkan objects behind its D3D12 ones (vkd3d_device_vkd3d_ext.idl)
#pragma once

#include "Vk.h"

#include <Windows.h>
#include <d3d12.h>
#include <wrl/client.h>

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

// The command list behind ReShade's proxy (6.7 and later answer this IID with it), or the list itself. ReShade's device
// hands out proxies of its command lists and passes the interop interface through to vkd3d-proton, whose interop only
// takes the lists it made
inline Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> WithoutReShade(ID3D12GraphicsCommandList* list)
{
	constexpr GUID UnwrappedObject{ 0x7f2c9a11, 0x3b4e, 0x4d6a, { 0x81, 0x2f, 0x5e, 0x9c, 0xd3, 0x7a, 0x1b, 0x42 } };

	Microsoft::WRL::ComPtr<IUnknown> original;
	Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList> unwrapped;
	if (SUCCEEDED(list->QueryInterface(UnwrappedObject, &original)) && original && SUCCEEDED(original.As(&unwrapped)))
		return unwrapped;

	return list;
}

// The Vulkan entry point vkd3d-proton's handles are from: Wine's own on Wine, which it loads in place of the loader
inline PFN_vkGetInstanceProcAddr Vkd3dGetInstanceProcAddr()
{
	auto vulkan = GetModuleHandleW(L"winevulkan.dll");
	if (!vulkan)
		vulkan = LoadLibraryW(L"vulkan-1.dll");

	return vulkan ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(GetProcAddress(vulkan, "vkGetInstanceProcAddr")) : nullptr;
}
