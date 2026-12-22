#include "Plugin.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Timing.h"
#include "Util.h"
#include "XeFG.h"
#include "optiscaler_plugin.h"

#include <format>
#include <mutex>
#include <string>

namespace
{
	const OptiPluginApi* api = nullptr;
	OptiPlugin* self = nullptr;

	std::mutex mutex;
	Plugin::Status status;
	ULONGLONG reportedAt = 0;

	// No real frame for this long and frame generation is off
	constexpr ULONGLONG IdleAfterMs = 1000;

	// DLSSG_TO_XEFG_SHARE_FLOWS, DLSSG_TO_XEFG_HALF_INPUTS and DLSSG_TO_XEFG_SHARP, 0 or 1, set the tab's switches
	// before OptiScaler's settings are read, for runs without the menu
	const bool environmentRead = []
		{
			char setting[8]{};
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_SHARE_FLOWS", setting, sizeof(setting)))
				Plugin::options.shareFlows = setting[0] != '0';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_HALF_INPUTS", setting, sizeof(setting)))
				Plugin::options.halfInputs = setting[0] != '0';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_SHARP", setting, sizeof(setting)))
				Plugin::options.sharpBlend = setting[0] != '0';
			return true;
		}();

	void Green(const char* text) { api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, text); }
	void Red(const char* text) { api->TextColored(1.0f, 0.45f, 0.4f, 1.0f, text); }

	void DrawStatus()
	{
		// The evaluations are timed while someone looks at the result
		Timing::TabDrawn();

		Plugin::Status current;
		bool active;
		{
			std::scoped_lock lock(mutex);
			current = status;
			active = reportedAt != 0 && GetTickCount64() - reportedAt < IdleAfterMs;
		}

		const auto state = XeFG::State();
		auto logTooltip = [] { api->ItemTooltip(ThisModulePath().replace_extension(L".log").string().c_str()); };

		api->Section("Status");

		if (state == XeFG::LoadState::Failed)
		{
			Red("No compatible libxess_fg.dll");
			logTooltip();
		}
		else if (active && current.failed && current.fp16)
		{
			Red("16-bit HDR isn't supported");
			api->Text("XeFG only supports SDR and HDR10, switch the game to one of them");
		}
		else if (active && current.failed)
		{
			Red("XeFG couldn't start");
			logTooltip();
		}
		else if (active)
		{
			Green(std::format("Generating {}x", current.generatedFrames + 1).c_str());
			api->Text(std::format("{}x{} \xC2\xB7 {}", current.width, current.height,
				current.hudless ? "HUDless UI" : "UI interpolated").c_str());
		}
		else
		{
			api->TextDisabled("Idle");
		}

		if (state != XeFG::LoadState::Loaded)
			return;

		const auto& library = XeFG::Library();
		auto line = std::format("XeFG {}.{}.{}", library.major, library.minor, library.patch);

		if (active && !current.failed)
		{
			// The default network, as far as the port's kernels don't run it instead of XeFG's shaders
			const uint32_t ported = current.xmxNetwork ? 0 : NetworkPort::PortedParts();
			line += current.xmxNetwork ? " \xC2\xB7 XMX network" : ported == NetworkPort::Parts ? " \xC2\xB7 network port"
				: ported ? std::format(" \xC2\xB7 network port ({} of {} parts)", ported, NetworkPort::Parts)
				: " \xC2\xB7 default network";
			if (current.waveMatrix == WaveMatrix::Path::AmdIntrinsics)
				line += " \xC2\xB7 WMMA (AMD)";
			else if (current.waveMatrix == WaveMatrix::Path::LinAlg)
				line += " \xC2\xB7 WMMA (LinAlg)";
			else if (current.waveMatrix == WaveMatrix::Path::CooperativeMatrix)
				line += " \xC2\xB7 cooperative matrices";
			else if (current.waveMatrix == WaveMatrix::Path::DotProduct)
				line += " \xC2\xB7 int8 dot products";
		}

		api->Text(line.c_str());
		api->ItemTooltip(std::format("{}\n{}", library.path.string(),
			library.knownBuild ? "Known build" : "Functions found by scanning").c_str());

		if (const auto time = Timing::Get(); active && !current.failed && time.generated)
		{
			api->Text(std::format("GPU time: {:.2f} ms per fake frame, {:.2f} ms per real frame", time.perGenerated,
				time.perReal).c_str());
			api->ItemTooltip("What frame generation takes on the GPU, the average of the last 60 real frames.\n"
							 "Measured while this menu is open. Compare settings with this, not with the frame rate.");
		}

		if (const auto progress = NetworkPort::Progress(); progress.total)
		{
			api->Text(std::format("Network port: preparing kernels {}/{}", progress.done, progress.total).c_str());
			api->ItemTooltip("Generated frames use XeFG's own shaders until the port's kernels are compiled");
		}
	}

	void DrawSettings()
	{
		api->Section("Settings");

		const bool noXmx = Plugin::xmx == Plugin::Xmx::Unsupported;
		bool xmxNetwork = Plugin::options.xmxNetwork && !noXmx;

		api->Disabled(noXmx);

		if (api->Checkbox("XMX network", &xmxNetwork))
		{
			Plugin::options.xmxNetwork = xmxNetwork;
			api->SetBool(self, "XmxNetwork", xmxNetwork);
		}

		api->ItemTooltip(noXmx ? "Only for Intel GPUs with XMX, on DX12"
							   : "XeFG's network for Intel GPUs with XMX.\nOff uses the one every other GPU gets.");
		api->Disabled(false);

		const bool noAmd = Plugin::amdIntrinsics == Plugin::Xmx::Unsupported;
		const bool noLinAlg = Plugin::linAlg == Plugin::Xmx::Unsupported;
		const bool noCooperative = Plugin::cooperativeMatrices != Plugin::Xmx::Supported;
		const bool noDot = Plugin::dotProducts != Plugin::Xmx::Supported;
		const bool none = noAmd && noLinAlg && noCooperative && noDot;
		bool networkPort = Plugin::options.networkPort;

		api->SameLine();
		api->Disabled(none);

		if (api->Checkbox("Network port", &networkPort))
		{
			Plugin::options.networkPort = networkPort;
			api->SetBool(self, "NetworkPort", networkPort);
		}

		api->ItemTooltip(none
			? "Needs int8 wave matrices or dot products, see Wave matrices"
			: "Runs whole parts of the default network with dlssg-to-xefg's own kernels on the wave matrices\n"
			  "picked below (the flow nets and the fusion U-Net), same output. Off: XeFG's shaders for them.");

		// The API's own ways only: Off and Auto, then AMD intrinsics and LinAlg on D3D12, cooperative matrices on Vulkan,
		// and int8 dot products on both
		using Plugin::WaveMatrices;
		const bool vulkan = Plugin::vulkan;
		const char* const d3d12Items[] = { "Off", "Auto", "AMD intrinsics", "LinAlg (SM 6.10)", "Int8 dot products" };
		const bool d3d12Disabled[] = { false, none, noAmd, noLinAlg, noDot };
		const char* const vulkanItems[] = { "Off", "Auto", "Cooperative matrices", "Int8 dot products" };
		const bool vulkanDisabled[] = { false, noCooperative && noDot, noCooperative, noDot };
		const int32_t dotItem = vulkan ? 3 : 4;
		const auto picked = Plugin::ForApi(Plugin::options.waveMatrices, vulkan);
		auto item = picked == WaveMatrices::CooperativeMatrix ? 2 : picked == WaveMatrices::DotProduct ? dotItem
			: static_cast<int32_t>(picked);

		if (api->Combo("Wave matrices", &item, vulkan ? vulkanItems : d3d12Items, vulkan ? 4 : 5,
			vulkan ? vulkanDisabled : d3d12Disabled))
		{
			const auto value = vulkan && item == 2 ? WaveMatrices::CooperativeMatrix
				: item == dotItem ? WaveMatrices::DotProduct : static_cast<WaveMatrices>(item);
			Plugin::options.waveMatrices = value;
			api->SetInt(self, "WaveMatrices", static_cast<int32_t>(value));
		}

		api->ItemTooltip(none
			? "Only for GPUs with int8 wave matrices, default network. DX12: AMD's driver extension (RDNA3, RDNA4)\n"
			  "or Shader Model 6.10 LinAlg (needs the 1.621 Agility SDK, OptiScaler's FsrAgilitySDKUpgrade).\n"
			  "Vulkan: VK_KHR_cooperative_matrix with VK_EXT_cooperative_matrix_maintenance1.\n"
			  "Both: int8 dot products (DX12: Shader Model 6.6)"
			: vulkan
			? "Runs the default network's flow nets and fusion U-Net on int8 cooperative matrices\n"
			  "or int8 dot products (the network port's kernels), same output.\n"
			  "Auto: cooperative matrices where they're there, else dot products on RDNA2 (RADV).\n"
			  "Off uses XeFG's own shaders. Recreates XeFG's context."
			: "Runs the default network's heaviest convolutions on int8 wave matrices, or its flow nets and\n"
			  "fusion U-Net on int8 dot products (the network port's kernels), same output.\n"
			  "Auto: dot products on RDNA2, else AMD's driver extension where it's there, else LinAlg.\n"
			  "Off uses XeFG's own shaders. Recreates XeFG's context.");
		api->Disabled(false);

		// Only there on vkd3d-proton whose Vulkan device runs the network port's kernels
		if (Plugin::vkd3dVulkanAvailable)
		{
			bool vkd3dVulkan = Plugin::options.vkd3dVulkan;

			if (api->Checkbox("Run on vkd3d-proton's Vulkan device", &vkd3dVulkan))
			{
				Plugin::options.vkd3dVulkan = vkd3dVulkan;
				api->SetBool(self, "Vkd3dVulkan", vkd3dVulkan);
			}

			api->ItemTooltip("XeFG runs on the Vulkan device behind vkd3d-proton's D3D12, on int8 cooperative\n"
							 "matrices or dot products. Off runs it on vkd3d-proton's D3D12, on that API's wave\n"
							 "matrices or dot products where it has them. Same output, Wave matrices below offers\n"
							 "the picked one's. Recreates XeFG's context.");
		}

		bool shareFlows = Plugin::options.shareFlows;

		if (api->Checkbox("Share flow nets between fake frames", &shareFlows))
		{
			Plugin::options.shareFlows = shareFlows;
			api->SetBool(self, "ShareFlows", shareFlows);
		}

		api->ItemTooltip("Improves performance at 3x and 4x but may introduce artifacting with objects that left\n"
						 "the screen between the two frames. Always active in 5x, 6x and constant fps mode.");

		// Where it can't apply nothing is halved whatever the setting says
		const bool halfUsable = Plugin::halfInputsUsable;
		bool halfInputs = halfUsable && Plugin::options.halfInputs;
		api->Disabled(!halfUsable);

		if (api->Checkbox("Half-res MVs and depth", &halfInputs))
		{
			Plugin::options.halfInputs = halfInputs;
			api->SetBool(self, "HalfInputs", halfInputs);
		}

		api->ItemTooltip("Only takes effect without upscaling or with native AA.\n"
						 "Edges of moving objects become less defined.");
		api->Disabled(false);

		bool sharpBlend = Plugin::options.sharpBlend;

		if (api->Checkbox("Sharper motion", &sharpBlend))
		{
			Plugin::options.sharpBlend = sharpBlend;
			api->SetBool(self, "SharpBlend", sharpBlend);
		}

		api->ItemTooltip("Keeps the detail of moving textures, such as a road at speed, that XeFG blurs.\n"
						 "Not for the XMX network.");

		// Without a HUDless image the UI is interpolated whatever the setting says
		const bool hudlessProvided = Plugin::hudlessProvided;
		bool uiInterpolation = !hudlessProvided || Plugin::options.uiInterpolation;
		api->Disabled(!hudlessProvided);

		if (api->Checkbox("UI interpolation", &uiInterpolation))
		{
			Plugin::options.uiInterpolation = uiInterpolation;
			api->SetBool(self, "UiInterpolation", uiInterpolation);
		}

		api->ItemTooltip(hudlessProvided
			? "The UI is interpolated together with the scene. Turn off to take it from the game's\n"
			  "HUDless image instead, so it isn't warped, if that image is correct."
			: "The UI is interpolated together with the scene.\n"
			  "The game gives no HUDless image to take it from instead.");
		api->Disabled(false);

		bool debugLines = Plugin::options.debugLines;

		if (api->Checkbox("Debug lines", &debugLines))
			Plugin::options.debugLines = debugLines;

		api->ItemTooltip("XeFG draws debug lines into the frames it generated. Not saved.");
	}

	void DrawTab(void*)
	{
		DrawStatus();
		DrawSettings();
	}
} // namespace

void Plugin::Report(const Status& reported)
{
	std::scoped_lock lock(mutex);
	status = reported;
	reportedAt = GetTickCount64();
}

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* optiApi, OptiPlugin* plugin)
{
	api = optiApi;
	self = plugin;

	Log::Info("OptiScaler plugin API version {}", api->version);

	Plugin::options.xmxNetwork = api->GetBool(self, "XmxNetwork", Plugin::options.xmxNetwork);
	Plugin::options.uiInterpolation = api->GetBool(self, "UiInterpolation", Plugin::options.uiInterpolation);
	Plugin::options.networkPort = api->GetBool(self, "NetworkPort", Plugin::options.networkPort);
	Plugin::options.shareFlows = api->GetBool(self, "ShareFlows", Plugin::options.shareFlows);
	Plugin::options.halfInputs = api->GetBool(self, "HalfInputs", Plugin::options.halfInputs);
	Plugin::options.sharpBlend = api->GetBool(self, "SharpBlend", Plugin::options.sharpBlend);
	Plugin::options.vkd3dVulkan = api->GetBool(self, "Vkd3dVulkan", Plugin::options.vkd3dVulkan);
	// Wmma=false is the older AMD WMMA checkbox, off
	const auto waveMatrices = api->GetInt(self, "WaveMatrices", api->GetBool(self, "Wmma", true)
		? (int32_t)Plugin::WaveMatrices::Auto : (int32_t)Plugin::WaveMatrices::Off);
	if (waveMatrices >= (int32_t)Plugin::WaveMatrices::Off && waveMatrices <= (int32_t)Plugin::WaveMatrices::DotProduct)
		Plugin::options.waveMatrices = static_cast<Plugin::WaveMatrices>(waveMatrices);

	return api->RegisterTab(self, "dlssg-to-xefg", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
