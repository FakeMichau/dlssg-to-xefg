#include "Plugin.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Timing.h"
#include "Util.h"
#include "XeFG.h"
#include "XeFGModel16.h"
#include "XeFGModels.h"
#include "optiscaler_plugin.h"

#include <cstdlib>
#include <format>
#include <iterator>
#include <mutex>
#include <span>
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

	void SetModel(int32_t model)
	{
		if (model == 0 || XeFGModels::Get(model).id == model)
			Plugin::options.model = model;
	}

	// "17, XMX"
	std::string ModelName(int32_t id)
	{
		const auto& model = XeFGModels::Get(id);
		return std::format("{}, {}", model.id, Plugin::hasXmx ? model.name : model.nameNoXmx);
	}

	void SetXmxUploads(int32_t mode)
	{
		if (mode >= 0 && mode <= 3)
			Plugin::options.xmxUploads = mode;
	}

	// DLSSG_TO_XEFG_SHARE_FLOWS, DLSSG_TO_XEFG_HALF_INPUTS, DLSSG_TO_XEFG_SHARP and DLSSG_TO_XEFG_CM_FLOWS, 0 or 1, set
	// the tab's switches (and the ini's CmFlows) before OptiScaler's settings are read, for runs without the menu.
	// DLSSG_TO_XEFG_MODEL, 0 (Auto) or 15 to 18, is the tab's Model.
	// DLSSG_TO_XEFG_XMX_UPLOADS, 0 to 3, and DLSSG_TO_XEFG_XMX_TIME_TEST, 0 or 1, are the ini's XmxUploads and XmxTimeTest
	const bool environmentRead = []
		{
			char setting[8]{};
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_SHARE_FLOWS", setting, sizeof(setting)))
				Plugin::options.shareFlows = setting[0] != '0';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_HALF_INPUTS", setting, sizeof(setting)))
				Plugin::options.halfInputs = setting[0] != '0';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_SHARP", setting, sizeof(setting)))
				Plugin::options.sharpBlend = setting[0] != '0';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_CM_FLOWS", setting, sizeof(setting)))
				Plugin::options.cmFlows = setting[0] != '0';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_MODEL", setting, sizeof(setting)))
				SetModel(atoi(setting));
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_XMX_UPLOADS", setting, sizeof(setting)))
				SetXmxUploads(setting[0] - '0');
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_XMX_TIME_TEST", setting, sizeof(setting)))
				Plugin::options.xmxTimeTest = setting[0] != '0';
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
			const auto& model = XeFGModels::Get(current.model);
			const uint32_t ported = model.ownKernels ? NetworkPort::PortedParts() : 0;
			line += std::format(" \xC2\xB7 model {}", ModelName(model.id));
			if (ported == NetworkPort::Parts)
				line += " \xC2\xB7 network port";
			else if (ported)
				line += std::format(" \xC2\xB7 network port ({} of {} parts)", ported, NetworkPort::Parts);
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

		// The network that ran last, the settings that aren't for it are grayed
		int32_t running;
		{
			std::scoped_lock lock(mutex);
			running = status.model;
		}
		const auto& model = XeFGModels::Get(running);
		const std::string notForModel = std::format("Not for model {}", ModelName(model.id));

		// OptiScaler's Disabled is one switch, not a stack: every block that sets it ends it before the next one
		if (Plugin::intel || Plugin::model16)
		{
			// Other GPUs than Intel's never run the CM ones and only see this with the file for 16
			static constexpr int32_t Intels[] = { 0, XeFGModels::Cm, XeFGModels::CmMultiFrame, XeFGModels::Hlsl,
				XeFGModels::HlslMultiFrame };
			static constexpr int32_t Others[] = { 0, XeFGModels::Hlsl, XeFGModels::HlslMultiFrame };
			const std::span<const int32_t> models = Plugin::intel ? std::span<const int32_t>(Intels) : Others;
			std::string names[std::size(Intels)];
			const char* items[std::size(Intels)];
			bool disabled[std::size(Intels)]{};
			int32_t item = 0;

			for (size_t i = 0; i < models.size(); i++)
			{
				const int32_t id = models[i];
				names[i] = id ? ModelName(id) : "Auto";
				items[i] = names[i].c_str();
				disabled[i] = id && (Plugin::ModelFailed(id) || (XeFGModels::Get(id).cm && !Plugin::cmModels) ||
					(id == XeFGModels::HlslMultiFrame && !Plugin::model16));
				if (id == Plugin::options.model)
					item = int32_t(i);
			}

			if (api->Combo("Model", &item, items, int32_t(models.size()), disabled))
			{
				Plugin::options.model = models[item];
				api->SetInt(self, "Model", models[item]);
				// The older checkbox, off means 18 where Model is Auto
				if (!api->GetBool(self, "XmxNetwork", true))
					api->SetBool(self, "XmxNetwork", true);
			}

			const bool xmx = Plugin::hasXmx;
			std::string tooltip = !Plugin::intel
				? "Which of XeFG's networks runs.\n"
				  "18: the default one, with all the speedups below.\n"
				: std::format("Which of XeFG's networks runs, 17 and 15 on {} (DX12 only).\n"
				  "17: the network every GPU can run as 18.\n"
				  "15: made for several fake frames per real one.\n",
				  xmx ? "the GPU's XMX units" : "Intel's own kernels");
			tooltip += Plugin::intel ? "16: the same as 15 for any GPU, without the speedups below.\n"
				: "16: made for several fake frames per real one, without the speedups below.\n";
			if (!Plugin::model16)
				tooltip += XeFGModel16::Available()
					? "It needs a file of Intel's that isn't here: igxess_fg.dll from Intel's driver 101.8531 or 101.8626, no\n"
					  "other version has it. It's in the Graphics folder of the extracted driver installer. Put it next to\n"
					  "this dll and restart the game, the log says what's wrong with one that is there.\n"
					: "It can't run with this libxess_fg.dll, or couldn't start.\n";
			tooltip += !Plugin::intel ? "Auto: 18.\n" : xmx ? "Auto: 17, or 18 where 17 can't run.\n"
				: "Auto: 17 where it runs, else 18 at 2x and 16 at 3x and up, a few seconds after the multiplier changed.\n";
			tooltip += "Changing it recreates XeFG's context at once. The grayed ones can't run here or couldn't start, see\n"
				"the log.";
			api->ItemTooltip(tooltip.c_str());
		}

		const bool noAmd = Plugin::amdIntrinsics == Plugin::Xmx::Unsupported;
		const bool noLinAlg = Plugin::linAlg == Plugin::Xmx::Unsupported;
		const bool noCooperative = Plugin::cooperativeMatrices != Plugin::Xmx::Supported;
		const bool noDot = Plugin::dotProducts != Plugin::Xmx::Supported;
		const bool none = noAmd && noLinAlg && noCooperative && noDot;
		bool networkPort = Plugin::options.networkPort;

		api->Disabled(none);

		if (api->Checkbox("Network port", &networkPort))
		{
			Plugin::options.networkPort = networkPort;
			api->SetBool(self, "NetworkPort", networkPort);
		}

		api->ItemTooltip(!model.ownKernels ? notForModel.c_str() : none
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

		api->ItemTooltip(!model.ownKernels ? notForModel.c_str() : none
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
		api->Disabled(!model.scaledFlows);

		if (api->Checkbox("Share flow nets between fake frames", &shareFlows))
		{
			Plugin::options.shareFlows = shareFlows;
			api->SetBool(self, "ShareFlows", shareFlows);
		}

		api->ItemTooltip(!model.scaledFlows ? notForModel.c_str()
			: model.cm ? "Improves performance at 3x and 4x, same image. Always active in 5x, 6x and constant fps mode."
			: "Improves performance at 3x and 4x but may introduce artifacting with objects that left\n"
			  "the screen between the two frames. Always active in 5x, 6x and constant fps mode.");
		api->Disabled(false);

		// Where it can't apply nothing is halved whatever the setting says
		const bool halfUsable = Plugin::halfInputsUsable;
		bool halfInputs = halfUsable && Plugin::options.halfInputs;
		api->Disabled(!halfUsable);

		if (api->Checkbox("Half-res MVs and depth", &halfInputs))
		{
			Plugin::options.halfInputs = halfInputs;
			api->SetBool(self, "HalfInputs", halfInputs);
		}

		api->ItemTooltip(!model.smallInputs ? notForModel.c_str()
			: "Only takes effect without upscaling or with native AA.\n"
			  "Edges of moving objects become less defined.");
		api->Disabled(false);

		bool sharpBlend = Plugin::options.sharpBlend;
		api->Disabled(!model.sharpBlend);

		if (api->Checkbox("Sharper motion", &sharpBlend))
		{
			Plugin::options.sharpBlend = sharpBlend;
			api->SetBool(self, "SharpBlend", sharpBlend);
		}

		api->ItemTooltip(!model.sharpBlend ? notForModel.c_str()
			: "Keeps the detail of moving textures, such as a road at speed, that XeFG blurs.");
		api->Disabled(false);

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

	Plugin::options.uiInterpolation = api->GetBool(self, "UiInterpolation", Plugin::options.uiInterpolation);
	SetModel(api->GetInt(self, "Model", Plugin::options.model));
	// XmxNetwork=false is the older checkbox: no CM model
	if (Plugin::options.model == 0 && !api->GetBool(self, "XmxNetwork", true))
		Plugin::options.model = XeFGModels::Hlsl;
	Plugin::options.cmFlows = api->GetBool(self, "CmFlows", Plugin::options.cmFlows);
	Plugin::options.networkPort = api->GetBool(self, "NetworkPort", Plugin::options.networkPort);
	Plugin::options.shareFlows = api->GetBool(self, "ShareFlows", Plugin::options.shareFlows);
	Plugin::options.halfInputs = api->GetBool(self, "HalfInputs", Plugin::options.halfInputs);
	Plugin::options.sharpBlend = api->GetBool(self, "SharpBlend", Plugin::options.sharpBlend);
	Plugin::options.vkd3dVulkan = api->GetBool(self, "Vkd3dVulkan", Plugin::options.vkd3dVulkan);
	SetXmxUploads(api->GetInt(self, "XmxUploads", Plugin::options.xmxUploads));
	Plugin::options.xmxTimeTest = api->GetBool(self, "XmxTimeTest", Plugin::options.xmxTimeTest);
	// Wmma=false is the older AMD WMMA checkbox, off
	const auto waveMatrices = api->GetInt(self, "WaveMatrices", api->GetBool(self, "Wmma", true)
		? (int32_t)Plugin::WaveMatrices::Auto : (int32_t)Plugin::WaveMatrices::Off);
	if (waveMatrices >= (int32_t)Plugin::WaveMatrices::Off && waveMatrices <= (int32_t)Plugin::WaveMatrices::DotProduct)
		Plugin::options.waveMatrices = static_cast<Plugin::WaveMatrices>(waveMatrices);

	return api->RegisterTab(self, "dlssg-to-xefg", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
