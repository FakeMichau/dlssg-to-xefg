#include "RealVendor.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "Util.h"
#include "WaveMatrix.h"
#include "XeFG.h"

#include <Windows.h>
#include <dxgi1_6.h>
#include <intrin.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <mutex>

using Microsoft::WRL::ComPtr;

namespace
{
	constexpr UINT AmdVendorId = 0x1002;

	// vtable slots: IDXGIAdapter::GetDesc 8, IDXGIAdapter1::GetDesc1 10, IDXGIAdapter2::GetDesc2 11,
	// IDXGIAdapter4::GetDesc3 16
	enum Slot : size_t { GetDesc = 8, GetDesc1 = 10, GetDesc2 = 11, GetDesc3 = 16 };

	// What a patched vtable slot held before. Entries are only ever added, readers need no lock
	struct Original
	{
		void** vtable;
		size_t slot;
		void* function;
	};

	std::array<Original, 64> originals;
	std::atomic<size_t> originalCount = 0;
	std::mutex installMutex;
	thread_local int scopeDepth = 0;
	const bool disabled = [] {
		char setting[8]{};
		return GetEnvironmentVariableA("DLSSG_TO_XEFG_REAL_VENDOR", setting, sizeof(setting)) && setting[0] == '0';
	}();

	void* OriginalOf(void* adapter, size_t slot)
	{
		auto vtable = *reinterpret_cast<void***>(adapter);
		for (size_t i = 0, n = originalCount; i < n; i++)
		{
			if (originals[i].vtable == vtable && originals[i].slot == slot)
				return originals[i].function;
		}

		return nullptr;
	}

	// libxess_fg asks on the thread that creates its context, as observed. The game's and OptiScaler's calls, on that
	// thread or others, and XeFG contexts on other devices pass through
	__declspec(noinline) bool ForXeFG(void* returnAddress)
	{
		if (scopeDepth == 0)
			return false;

		return CalledFrom(GetModuleHandleW(XeFG::Library().path.c_str()), returnAddress);
	}

	template <class Desc, class Adapter>
	__declspec(noinline) HRESULT DescribeForXeFG(HRESULT(STDMETHODCALLTYPE* original)(Adapter*, Desc*), Adapter* self,
		Desc* desc)
	{
		HRESULT hr = original(self, desc);

		if (SUCCEEDED(hr))
			desc->VendorId = AmdVendorId;

		return hr;
	}

	// Only tail calls the original for everyone else's calls, so hooks behind it see their caller's return address and
	// no frame of the dll's
	template <class Desc, class Adapter, size_t SlotIndex>
	HRESULT STDMETHODCALLTYPE Describe(Adapter* self, Desc* desc)
	{
		auto original = reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(Adapter*, Desc*)>(OriginalOf(self, SlotIndex));

		if (desc && ForXeFG(_ReturnAddress()))
			return DescribeForXeFG(original, self, desc);

		return original(self, desc);
	}

	// Hooks the method behind interface pointer object, once per vtable
	template <class Interface, class Desc, size_t SlotIndex>
	void Patch(IUnknown* adapter)
	{
		ComPtr<Interface> object;
		if (FAILED(adapter->QueryInterface(IID_PPV_ARGS(&object))))
			return;

		auto vtable = *reinterpret_cast<void***>(object.Get());
		if (OriginalOf(object.Get(), SlotIndex) || originalCount >= originals.size())
			return;

		auto hook = reinterpret_cast<void*>(&Describe<Desc, Interface, SlotIndex>);
		if (vtable[SlotIndex] == hook)
			return;

		PinThisModule();
		originals[originalCount] = { vtable, SlotIndex, vtable[SlotIndex] };
		originalCount++;

		DWORD protection;
		VirtualProtect(&vtable[SlotIndex], sizeof(void*), PAGE_READWRITE, &protection);
		vtable[SlotIndex] = hook;
		VirtualProtect(&vtable[SlotIndex], sizeof(void*), protection, &protection);
	}

	void PatchAdapter(IUnknown* adapter)
	{
		Patch<IDXGIAdapter, DXGI_ADAPTER_DESC, GetDesc>(adapter);
		Patch<IDXGIAdapter1, DXGI_ADAPTER_DESC1, GetDesc1>(adapter);
		Patch<IDXGIAdapter2, DXGI_ADAPTER_DESC2, GetDesc2>(adapter);
		Patch<IDXGIAdapter4, DXGI_ADAPTER_DESC3, GetDesc3>(adapter);
	}

	// The adapter objects a caller gets from the device's LUID and from plain enumeration, as XeFG would
	void Install(ID3D12Device* device)
	{
		std::lock_guard lock(installMutex);
		ComPtr<IDXGIFactory1> factory;

		if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
			return;

		ComPtr<IDXGIFactory4> factory4;
		ComPtr<IDXGIAdapter1> adapter;

		if (SUCCEEDED(factory.As(&factory4)) &&
			SUCCEEDED(factory4->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))))
			PatchAdapter(adapter.Get());

		adapter.Reset();
		for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; i++, adapter.Reset())
			PatchAdapter(adapter.Get());

		ComPtr<IDXGIFactory6> factory6;
		if (SUCCEEDED(factory.As(&factory6)))
		{
			adapter.Reset();
			for (UINT i = 0; factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_UNSPECIFIED,
				IID_PPV_ARGS(&adapter)) == S_OK; i++, adapter.Reset())
				PatchAdapter(adapter.Get());
		}
	}
} // namespace

RealVendor::Scope::Scope(ID3D12Device* device)
{
	// A D3D12OnVk device says what its Vulkan device is, which adapter spoofers leave alone
	const bool amd = D3D12OnVk::IsDevice(device) ? D3D12OnVk::VendorId(device) == AmdVendorId
		: WaveMatrix::HasAmdExtension(device);
	if (disabled || !device || !amd)
		return;

	static std::once_flag logged;
	std::call_once(logged, [] { Log::Info("XeFG is shown the AMD adapter (VendorId 0x1002), whatever the game sees"); });

	Install(device);
	scopeDepth++;
	active = true;
}

RealVendor::Scope::~Scope()
{
	if (active)
		scopeDepth--;
}
