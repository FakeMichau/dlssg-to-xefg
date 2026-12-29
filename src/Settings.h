// The dll's environment variables, DLSSG_TO_XEFG_<name>, read here and nowhere else. A setting that can be made in more than
// one place has one order: its variable, then OptiScaler.ini (the tab's, Plugin.cpp's Load), then the default. A variable also
// holds against the tab, which shows the setting as fixed.
//
// STOCK=1          plain XeFG: every tweak, kernel and sharing of the dll's off, for a baseline (SpeedTest's XeFG alone). It beats
//                  the tweaks' own variables. The model, 16-bit HDR and how model 17's constants get to the GPU aren't its business
// MODEL            0 (Auto), 17, 18: the ini's Model
// VARIANT          0 to 6, Plugin::WaveMatrices: the ini's WaveMatrices
// TWEAKS           0: the four below off. They have no key in the ini and are on otherwise
// SHARP, CLEAN_UI, HALF_INPUTS, MOTION_MAP
//                  0, 1: one of the tweaks, whatever TWEAKS says
// CLEAN_UI_STRENGTH 0 to 200: the ini's CleanUiStrength, in %
// SHARPER_EDGE     0, 1: the ini's SharperEdge
// UI_INTERPOLATION 0, 1: the ini's UiInterpolation
// VKD3D_INTEROP    0, 1: the ini's Vkd3dVulkan, and 0 also makes no device over vkd3d-proton's Vulkan one
// CM_FLOWS         0, 1: the ini's CmFlows. 18, for development: model 18 goes the same way (NetworkPort::CmFlowsOnHlsl)
// CM_SHARP         0, 1: the ini's CmSharpBlend, model 17's sharp blend and motion map// XMX_UPLOADS      0 to 3, XMX_TIME_TEST 0, 1: the ini's XmxUploads and XmxTimeTest
//
// Without a key in the ini, to compare and for development:
// CLEAN_UI_OVERLAY 1: the tab's Show, next to Cleaner UI's strength
// SHARE_FLOWS, FLOW_TIME, PADDED_SPLAT, PORT
//                  0 turns off sharing the flow nets at 3X and 4X, running them at 0.5, the padded splat, the port's kernels
// NEW_PASSES       0, 1: NetworkPort::Choice's newPasses, which else goes by the GPU (NetworkPort::NewPasses)
// QUAD_UPS 0, 1; DOT 0, 1; DOT_WAVE 32, 64; CUDA 0; COOPERATIVE_MATRIX 0; COOP_RDNA3_EMU 1
//                  which kernels run
// KERNEL_SET       0, 1, 2, 3: one of NetworkPort::KernelSet instead of the GPU's own or turns of all, on RDNA2 through Vulkan
// EARLY_LOADS      0: the AMD intrinsics' first set of kernels, which only a test runs otherwise (RDNA4 on Windows)
// WMMA 0; WMMA_LAYOUT rdna4, rdna3, rdna3emu; WMMA_SELFTEST 0, fail
//                  AMD's intrinsics
// FAIL             what is made to fail, NetworkPort.cpp's FailOnPurpose
// PCI <vendor>:<device>, REAL_VENDOR 0
//                  what the GPU is taken for
// TEST             1: the tab's test starts with the first generated frames, higher: that many rounds
#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace Settings
{
	// What a variable is set to, name without DLSSG_TO_XEFG_
	std::optional<std::string> Variable(const char* name);

	// The same for one that is a switch, 0 is off
	std::optional<bool> Switch(const char* name);
	inline bool Off(const char* name) { return !Switch(name).value_or(true); }

	// and for a number
	std::optional<int32_t> Number(const char* name);

	// All that are set, "SHARP=0 TWEAKS=1", empty without any
	std::string Variables();
} // namespace Settings
