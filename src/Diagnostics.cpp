#include "Diagnostics.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "Util.h"
#include "Vkd3d.h"
#include "XeFG.h"

#include <Windows.h>
#include <Psapi.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
	std::string Narrow(const wchar_t* text)
	{
		std::string out;
		for (; text && *text; text++)
			out += *text < 128 ? (char)*text : '?';
		return out;
	}

	// From the loaded module's resources: version.dll may be a mod's
	std::string VersionOf(HMODULE module)
	{
		const HRSRC resource = FindResourceW(module, MAKEINTRESOURCEW(VS_VERSION_INFO), RT_VERSION);
		const HGLOBAL loaded = resource ? LoadResource(module, resource) : nullptr;
		const auto data = static_cast<const uint8_t*>(loaded ? LockResource(loaded) : nullptr);
		const DWORD size = data ? SizeofResource(module, resource) : 0;

		for (DWORD i = 0; i + sizeof(VS_FIXEDFILEINFO) <= size; i += 4)
		{
			VS_FIXEDFILEINFO info;
			memcpy(&info, data + i, sizeof(info));
			if (info.dwSignature == VS_FFI_SIGNATURE)
				return std::format("{}.{}.{}.{}", HIWORD(info.dwFileVersionMS), LOWORD(info.dwFileVersionMS),
					HIWORD(info.dwFileVersionLS), LOWORD(info.dwFileVersionLS));
		}

		return "without a version";
	}

	std::string Describe(HMODULE module)
	{
		return module ? std::format("{} {}", VersionOf(module), Narrow(ModulePath(module).c_str())) : "not loaded";
	}

	// Intel's D3D12 user mode driver (igd12umd64.dll, igd12um64xe2.dll..), whatever adapter the game is shown
	std::string IntelDriver()
	{
		HMODULE modules[1024];
		DWORD bytes = 0;
		if (!EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &bytes))
			return "?";

		for (size_t i = 0, n = std::min<size_t>(std::size(modules), bytes / sizeof(HMODULE)); i < n; i++)
			if (_wcsnicmp(ModulePath(modules[i]).filename().c_str(), L"igd12um", 7) == 0)
				return Describe(modules[i]);

		return "igd12um*.dll isn't loaded";
	}

	void LogBreadcrumbs(const D3D12_AUTO_BREADCRUMB_NODE1* node)
	{
		// Lists the GPU didn't finish. Intel's driver leaves them all at 0 operations done
		constexpr uint32_t MaxLists = 24;
		uint32_t shown = 0;

		for (; node && shown < MaxLists; node = node->pNext)
		{
			const uint32_t count = node->BreadcrumbCount;
			const uint32_t done = node->pLastBreadcrumbValue ? *node->pLastBreadcrumbValue : count;
			if (done >= count)
				continue;

			std::string operations;
			for (uint32_t i = done > 8 ? done - 8 : 0; i < std::min(count, done + 4); i++)
				operations += std::format("{}{}", i == done ? " >" : " ", (uint32_t)node->pCommandHistory[i]);

			Log::Error("DRED: list '{}' on queue '{}' at {} of {}, operations:{}", Narrow(node->pCommandListDebugNameW),
				Narrow(node->pCommandQueueDebugNameW), done, count, operations);
			shown++;
		}
	}

	void LogAllocations(const char* what, const D3D12_DRED_ALLOCATION_NODE1* node)
	{
		for (uint32_t i = 0; node && i < 32; node = node->pNext, i++)
			Log::Error("DRED:   {} '{}' (type {})", what, Narrow(node->ObjectNameW), (uint32_t)node->AllocationType);
	}

	bool IsVkd3d(ID3D12Device* device)
	{
		ComPtr<ID3D12DXVKInteropDevice> interop;
		return SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&interop)));
	}
} // namespace

void Diagnostics::ContextCreated(int32_t model, bool xmxNetwork, XmxUploads::Mode uploads)
{
	const HMODULE extension = GetModuleHandleW(L"igdext64.dll");
	if (!extension && !xmxNetwork)
		return;

	Log::Info("Model {}: libxess_fg {}", model, Describe(GetModuleHandleW(XeFG::Library().path.c_str())));
	Log::Info("Intel driver: {}", IntelDriver());
	Log::Info("Intel extension: {}", Describe(extension));

	if (xmxNetwork)
		Log::Info("XMX constant uploads: {} ({})", XmxUploads::Name(uploads), (int32_t)uploads);
}

namespace
{
	HMODULE ModuleOf(const void* address)
	{
		HMODULE module = nullptr;
		GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
			static_cast<LPCSTR>(address), &module);
		return module;
	}

	// igd12umd64.dll+A1C3DF, or the bare address outside of every module
	std::string Where(const void* address)
	{
		char path[MAX_PATH]{};
		const HMODULE module = ModuleOf(address);
		if (!module || !GetModuleFileNameA(module, path, sizeof(path)))
			return std::format("{:X}", reinterpret_cast<uintptr_t>(address));

		const char* name = strrchr(path, '\\');
		return std::format("{}+{:X}", name ? name + 1 : path, reinterpret_cast<uintptr_t>(address) - reinterpret_cast<uintptr_t>(module));
	}

	// The calling function's callers, without itself. Wine's walk has no guard of its own: a fault in it at a frame it can't
	// read comes again in the search for who handles that, over and over until the stack is used up, unless it ends here
	__declspec(noinline) USHORT Callers(void** frames, DWORD size)
	{
		__try
		{
			return CaptureStackBackTrace(2, size, frames, nullptr);
		}
		__except (EXCEPTION_EXECUTE_HANDLER)
		{
			return 0;
		}
	}

	// By the mark in the headers of Wine's own dlls: some builds hide wine_get_version
	bool OnWine()
	{
		constexpr char Mark[] = "Wine builtin DLL";
		const auto ntdll = reinterpret_cast<const char*>(GetModuleHandleW(L"ntdll.dll"));
		return memcmp(ntdll + sizeof(IMAGE_DOS_HEADER), Mark, sizeof(Mark)) == 0;
	}

	LONG CALLBACK OnException(EXCEPTION_POINTERS* info)
	{
		static std::atomic<DWORD> busy = 0;
		static std::atomic<uint32_t> reports = 0;
		const auto& record = *info->ExceptionRecord;
		const DWORD code = record.ExceptionCode;
		if (code != EXCEPTION_ACCESS_VIOLATION && code != EXCEPTION_ILLEGAL_INSTRUCTION && code != EXCEPTION_PRIV_INSTRUCTION &&
			code != EXCEPTION_IN_PAGE_ERROR && code != EXCEPTION_INT_DIVIDE_BY_ZERO)
			return EXCEPTION_CONTINUE_SEARCH;

		// One at a time, and none that happens while this one is written down
		DWORD nobody = 0;
		if (reports >= 3 || !busy.compare_exchange_strong(nobody, GetCurrentThreadId()))
			return EXCEPTION_CONTINUE_SEARCH;

		// Without this function itself: what follows is the system's dispatching, then the calls of the thread that failed
		void* frames[48];
		const USHORT count = Callers(frames, DWORD(std::size(frames)));
		const std::string at = Where(record.ExceptionAddress);
		const HMODULE self = ModuleOf(&busy), xefg = GetModuleHandleW(L"libxess_fg.dll");
		bool ours = _strnicmp(at.c_str(), "igd", 3) == 0 || _strnicmp(at.c_str(), "libxess", 7) == 0 || ModuleOf(record.ExceptionAddress) == self;
		std::string stack;
		for (USHORT i = 0; i < count; i++)
		{
			const HMODULE module = ModuleOf(frames[i]);
			ours |= module && (module == self || module == xefg);
			stack += (i ? " " : "") + Where(frames[i]);
		}

		if (ours && reports.fetch_add(1) < 3)
		{
			Log::Error("Exception {:08X} at {} on thread {}{}", uint32_t(code), at, GetCurrentThreadId(),
				code == EXCEPTION_ACCESS_VIOLATION && record.NumberParameters >= 2
					? std::format(", {} {:X}", record.ExceptionInformation[0] ? "writing" : "reading", uint64_t(record.ExceptionInformation[1])) : "");
			Log::Error("Calls: {}", stack);
		}

		busy = 0;
		return EXCEPTION_CONTINUE_SEARCH;
	}
} // namespace

void Diagnostics::CrashReports()
{
	// Even ended in Callers, a fault in Wine's walk would pass the game's handlers first
	if (OnWine())
		return;

	// Last, what the game's handlers resolve never gets here
	static const PVOID handler = AddVectoredExceptionHandler(0, OnException);
	(void)handler;
}

void Diagnostics::DeviceRemoved(ID3D12Device* device)
{
	if (D3D12OnVk::IsDevice(device))
		return;

	const HRESULT reason = device->GetDeviceRemovedReason();
	if (reason == S_OK)
		return;

	static std::atomic_bool logged = false;
	if (IsVkd3d(device) || logged.exchange(true))
		return;

	Log::Error("Device removed: {:08X}", (uint32_t)reason);

	ComPtr<ID3D12DeviceRemovedExtendedData1> dred;
	D3D12_DRED_AUTO_BREADCRUMBS_OUTPUT1 breadcrumbs{};
	D3D12_DRED_PAGE_FAULT_OUTPUT1 fault{};

	if (FAILED(device->QueryInterface(IID_PPV_ARGS(&dred))) || FAILED(dred->GetAutoBreadcrumbsOutput1(&breadcrumbs)))
	{
		Log::Info("DRED: nothing recorded, it wasn't on when the game created its device");
		return;
	}

	LogBreadcrumbs(breadcrumbs.pHeadAutoBreadcrumbNode);

	if (SUCCEEDED(dred->GetPageFaultAllocationOutput1(&fault)))
	{
		Log::Error("DRED: page fault at {:X}", fault.PageFaultVA);
		LogAllocations("alive", fault.pHeadExistingAllocationNode);
		LogAllocations("freed", fault.pHeadRecentFreedAllocationNode);
	}
}
