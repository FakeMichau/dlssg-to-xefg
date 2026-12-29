#pragma once

#include "XmxUploads.h"

#include <d3d12.h>

#include <cstdint>

// What a report from an Intel GPU has to say, in the log
namespace Diagnostics
{
	// An XeFG context is being created: XeFG, Intel's driver and its extension by version and path, and how the XMX
	// network's constants get to the GPU. Only where Intel's extension is loaded or for that network (xmxNetwork)
	void ContextCreated(int32_t model, bool xmxNetwork, XmxUploads::Mode uploads);

	// Logs why device was removed, once, when it is, with what DRED recorded where that is on (OptiScaler's D3D12DRED or
	// the game's own switch for it). Not on vkd3d-proton and D3D12OnVk, neither has it
	void DeviceRemoved(ID3D12Device* device);

	// From now on an access violation or the like is logged with where it happened and the calls that led there, as module and
	// offset, when it is this dll's business: its code or XeFG's among those calls, or the fault in Intel's driver or in XeFG.
	// Only what no vectored handler before it resolves, at most three times. Not on Wine
	void CrashReports();
} // namespace Diagnostics
