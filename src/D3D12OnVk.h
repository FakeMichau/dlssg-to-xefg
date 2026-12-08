// A D3D12 device on top of a Vulkan device, with just enough of D3D12 for XeFG, FrameGenerator and the network port:
// compute work, copies, timestamps and the resources they use. Compute shaders are translated from DXIL to SPIR-V with
// dxil-spirv, linked in statically.
//
// Our own images always stay in VK_IMAGE_LAYOUT_GENERAL and every barrier is a full memory barrier. Wrapped images
// take the layouts matching the D3D12 states their barriers name.
//
// Nothing is submitted to the game's queues: every command list records into the wrapped command buffer of the
// evaluation in progress, queues and fences complete right away.
#pragma once

#include "Vk.h"

#include <d3d12.h>

#include <functional>

namespace D3D12OnVk
{
	struct DeviceInfo
	{
		PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
		PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr; // optional
		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
	};

	// nullptr on failure, the log says why
	ID3D12Device* CreateDevice(const DeviceInfo& info);

	// A command list recording into commandBuffer, which must be in the recording state. It can't be closed or reset.
	// Command lists the device creates record into it too while it's alive
	ID3D12GraphicsCommandList* WrapCommandBuffer(ID3D12Device* device, VkCommandBuffer commandBuffer);

	bool IsDevice(ID3D12Device* device);

	// The device takes compute shaders as SPIR-V too, for the dll's own kernels: binding N of set 0 is root parameter N
	// of the pipeline's root signature, push constants its root constants, subgroups are 32 invocations. Whether those
	// can use int8 16x16x16 cooperative matrices (VK_KHR_cooperative_matrix) and their element coordinates
	// (VK_EXT_cooperative_matrix_maintenance1). DLSSG_TO_XEFG_COOPERATIVE_MATRIX=0 says no
	bool CooperativeMatrices(ID3D12Device* device);

	// Releases what the device kept alive for command buffers the GPU may still run, once it's idle
	void ReleaseHeld(ID3D12Device* device);

	// A 2D image the caller owns. Its layout is whatever the D3D12 state of the first barrier on it says
	ID3D12Resource* WrapImage(ID3D12Device* device, VkImage image, VkFormat format, uint32_t width, uint32_t height,
		bool unorderedAccess);

	// A 2D image of another owner of the Vulkan device who tracks it in D3D12 states, with layouts of its own for them
	// (vkd3d-proton). desc: the owner's description of it. layout: the layout the owner has it in, in a state. The
	// first barrier on it takes it from there, RestoreLayouts gives it back
	ID3D12Resource* WrapImage(ID3D12Device* device, VkImage image, VkFormat format, const D3D12_RESOURCE_DESC& desc,
		std::function<VkImageLayout(D3D12_RESOURCE_STATES)> layout);

	// Returns every image wrapped with a layout function to its owner's layout of the state its barriers left it in.
	// Recorded into list, a wrapped command buffer's
	void RestoreLayouts(ID3D12GraphicsCommandList* list);
} // namespace D3D12OnVk
