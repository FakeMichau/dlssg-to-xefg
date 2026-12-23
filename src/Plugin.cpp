#include "Plugin.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Timing.h"
#include "Util.h"
#include "XeFG.h"
#include "XeFGModel16.h"
#include "XeFGModels.h"
#include "optiscaler_plugin.h"

#include <algorithm>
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

	// The tab's variants, besides Auto
	constexpr const char* StockName = "Stock";
	constexpr const char* DotName = "DP4a (AMD)";
	constexpr const char* WmmaName = "WMMA (AMD)";
	constexpr const char* CoopName = "Coop matrix"; // in WMMA's place on Vulkan
	constexpr const char* CudaName = "Cuda (Nvidia)";
	constexpr const char* LinAlgName = "LinAlg (SM 6.10)";

	const char* VariantName(WaveMatrix::Path path)
	{
		switch (path)
		{
		case WaveMatrix::Path::DotProduct: return DotName;
		case WaveMatrix::Path::AmdIntrinsics: return WmmaName;
		case WaveMatrix::Path::CooperativeMatrix: return CoopName;
		case WaveMatrix::Path::Cuda: return CudaName;
		case WaveMatrix::Path::LinAlg: return LinAlgName;
		default: return StockName;
		}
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
			const auto& model = XeFGModels::Get(current.model);
			line += std::format(" \xC2\xB7 model {}", ModelName(model.id));

			if (model.ownKernels)
			{
				line += std::format(" \xC2\xB7 {}", VariantName(current.waveMatrix));
				// XeFG's own shaders run the other parts, all of them until the kernels are compiled
				if (const uint32_t ported = NetworkPort::PortedParts();
					current.waveMatrix != WaveMatrix::Path::None && ported < NetworkPort::Parts)
					line += std::format(" ({} of {} parts)", ported, NetworkPort::Parts);
			}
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
			api->Text(std::format("Variant: preparing kernels {}/{}", progress.done, progress.total).c_str());
			api->ItemTooltip("Generated frames use XeFG's own shaders until the variant's kernels are compiled");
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

		// Vulkan has cooperative matrices in place of D3D12's AMD intrinsics, and no LinAlg
		using Plugin::WaveMatrices;
		const bool vulkan = Plugin::vulkan;
		const bool noWmma = vulkan ? Plugin::cooperativeMatrices != Plugin::Xmx::Supported
			: Plugin::amdIntrinsics == Plugin::Xmx::Unsupported;
		const bool noLinAlg = vulkan || Plugin::linAlg == Plugin::Xmx::Unsupported;
		const bool noDot = Plugin::dotProducts != Plugin::Xmx::Supported;
		const bool noCuda = Plugin::cuda != Plugin::Xmx::Supported;
		const bool none = noWmma && noLinAlg && noDot && noCuda;

		const char* const items[] = { StockName, "Auto", DotName, vulkan ? CoopName : WmmaName, CudaName, LinAlgName };
		const WaveMatrices values[] = { WaveMatrices::Off, WaveMatrices::Auto, WaveMatrices::DotProduct,
			vulkan ? WaveMatrices::CooperativeMatrix : WaveMatrices::AmdIntrinsics, WaveMatrices::Cuda, WaveMatrices::LinAlg };
		const bool disabled[] = { false, none, noDot, noWmma, noCuda, noLinAlg };
		auto item = int32_t(std::ranges::find(values, Plugin::ForApi(Plugin::options.waveMatrices, vulkan)) - values);

		api->Disabled(none);

		if (api->Combo("Variant", &item, items, int32_t(std::size(items)), disabled))
		{
			Plugin::options.waveMatrices = values[item];
			// Still under the item's older name, for the settings people have
			api->SetInt(self, "WaveMatrices", static_cast<int32_t>(values[item]));
		}

		api->ItemTooltip(!model.ownKernels ? notForModel.c_str() : none
			? "This GPU or driver can't run any of dlssg-to-xefg's own kernels, so XeFG's shaders run"
			: vulkan
			? "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, DP4a on RDNA2, Coop matrix on RDNA3 and RDNA4.\n"
			  "DP4a: INT8 dot products.\n"
			  "Coop matrix: INT8 matrices, needs VK_EXT_cooperative_matrix_maintenance1.\n"
			  "Cuda: the tensor cores of Nvidia RTX GPUs, any driver.\n"
			  "LinAlg: DX12 only.\n"
			  "Changing it recreates XeFG's context."
			: "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, DP4a on RDNA2, WMMA on RDNA3 and RDNA4, else LinAlg.\n"
			  "DP4a: INT8 dot products.\n"
			  "WMMA: INT8 matrices.\n"
			  "Cuda: the tensor cores of Nvidia RTX GPUs, any driver.\n"
			  "LinAlg: INT8 matrices on any GPU that has them, DX12 only. Needs the 1.621 Agility SDK\n"
			  "(OptiScaler's FsrAgilitySDKUpgrade).\n"
			  "Changing it recreates XeFG's context.");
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

			api->ItemTooltip("XeFG runs on the Vulkan device behind vkd3d-proton's D3D12. Off runs it on vkd3d-proton's\n"
							 "D3D12. Same output, Variant above offers what the picked one has.\n"
							 "Recreates XeFG's context.");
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

		// Where it can't apply nothing is lowered whatever the setting says
		const bool halfUsable = Plugin::halfInputsUsable;
		bool halfInputs = halfUsable && Plugin::options.halfInputs;
		api->Disabled(!halfUsable);

		if (api->Checkbox("Lower res MVs and depth", &halfInputs))
		{
			Plugin::options.halfInputs = halfInputs;
			api->SetBool(self, "HalfInputs", halfInputs);
		}

		api->ItemTooltip(!model.smallInputs ? notForModel.c_str()
			: "Gives XeFG motion vectors and depth at half the output resolution, for better performance.\n"
			  "Takes effect where the game renders at up to 1.9x below the output resolution: native, native AA,\n"
			  "and upscaler presets like Quality and Balanced. From Performance (2x) on they're already that small.\n"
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
	Plugin::options.shareFlows = api->GetBool(self, "ShareFlows", Plugin::options.shareFlows);
	Plugin::options.halfInputs = api->GetBool(self, "HalfInputs", Plugin::options.halfInputs);
	Plugin::options.sharpBlend = api->GetBool(self, "SharpBlend", Plugin::options.sharpBlend);
	Plugin::options.vkd3dVulkan = api->GetBool(self, "Vkd3dVulkan", Plugin::options.vkd3dVulkan);
	SetXmxUploads(api->GetInt(self, "XmxUploads", Plugin::options.xmxUploads));
	Plugin::options.xmxTimeTest = api->GetBool(self, "XmxTimeTest", Plugin::options.xmxTimeTest);
	// Wmma=false is the older AMD WMMA checkbox, off
	const auto waveMatrices = api->GetInt(self, "WaveMatrices", api->GetBool(self, "Wmma", true)
		? (int32_t)Plugin::WaveMatrices::Auto : (int32_t)Plugin::WaveMatrices::Off);
	if (waveMatrices >= (int32_t)Plugin::WaveMatrices::Off && waveMatrices <= (int32_t)Plugin::WaveMatrices::Cuda)
		Plugin::options.waveMatrices = static_cast<Plugin::WaveMatrices>(waveMatrices);

	return api->RegisterTab(self, "dlssg-to-xefg", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
