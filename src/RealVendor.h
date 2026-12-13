#pragma once

#include <d3d12.h>

// XeFG picks its flow network shaders by the DXGI adapter's VendorId: AMD's set when it reads 0x1002, a slower generic
// one for any other vendor. Adapter spoofers (OptiScaler's, so that games offer DLSS) make an AMD GPU read as NVIDIA.
// While a Scope is alive on a thread, the adapter descriptions libxess_fg reads on it say 0x1002, if AMD's driver
// extension answers for the device, or for a D3D12OnVk device if its Vulkan device is AMD's. The game and OptiScaler see
// what they saw before.
// DLSSG_TO_XEFG_REAL_VENDOR=0 turns it off for good
namespace RealVendor
{
	// Around XeFG's context creation and init, on the creating thread. Installs the adapter hooks on first use
	class Scope
	{
	public:
		explicit Scope(ID3D12Device* device);
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

	private:
		bool active = false;
	};
} // namespace RealVendor
