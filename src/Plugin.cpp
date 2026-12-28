#include "Plugin.h"
#include "Build.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Settings.h"
#include "SpeedTest.h"
#include "Timing.h"
#include "Util.h"
#include "XeFG.h"
#include "XeFGModels.h"
#include "optiscaler_plugin.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <format>
#include <iterator>
#include <map>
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

	// A saved number that isn't there any more (15, 16) counts as Auto
	void SetModel(int32_t model) { Plugin::options.model = XeFGModels::Get(model).id == model ? model : 0; }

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

	const char* VariantName(WaveMatrix::Path path)
	{
		switch (path)
		{
		case WaveMatrix::Path::DotProduct: return DotName;
		case WaveMatrix::Path::AmdIntrinsics: return WmmaName;
		case WaveMatrix::Path::CooperativeMatrix: return CoopName;
		case WaveMatrix::Path::Cuda: return CudaName;
		default: return StockName;
		}
	}

	void SetXmxUploads(int32_t mode)
	{
		if (mode >= 0 && mode <= 3)
			Plugin::options.xmxUploads = mode;
	}

	// variable, 0 or 1, sets a tweak whatever its switch says, to compare them
	void SetTweak(std::atomic_bool& tweak, bool on, const char* variable)
	{
		tweak = !Plugin::options.stock && Settings::Switch(variable).value_or(on);
	}

	// The tab's Quality tweaks
	void SetQualityTweaks(bool on)
	{
		Plugin::options.qualityTweaks = on;
		SetTweak(Plugin::options.sharpBlend, on, "SHARP");
		SetTweak(Plugin::options.cleanUi, on, "CLEAN_UI");
	}

	// and its Performance tweaks
	void SetPerformanceTweaks(bool on)
	{
		Plugin::options.performanceTweaks = on;
		SetTweak(Plugin::options.halfInputs, on, "HALF_INPUTS");
		SetTweak(Plugin::options.motionMap, on, "MOTION_MAP");
	}

	// What OptiScaler.ini has for a key, the default without OptiScaler
	bool Saved(const char* key, bool byDefault) { return api ? api->GetBool(self, key, byDefault) : byDefault; }
	int32_t Saved(const char* key, int32_t byDefault) { return api ? api->GetInt(self, key, byDefault) : byDefault; }

	// What a setting starts with: its variable, else what's saved, else the default
	bool Start(const char* variable, const char* key, bool byDefault)
	{
		return Settings::Switch(variable).value_or(Saved(key, byDefault));
	}

	void SetCleanUiStrength(int32_t percent) { Plugin::options.cleanUiStrength = std::clamp(percent, 0, 200); }

	// All of Plugin::options but the debug lines. The one place where they come from, besides the tab
	void Load()
	{
		using Plugin::WaveMatrices;
		auto& options = Plugin::options;
		options.stock = Settings::Switch("STOCK").value_or(false);

		const auto model = Settings::Number("MODEL");
		SetModel(model.value_or(Saved("Model", 0)));
		// XmxNetwork=false is the older checkbox: no CM model
		if (!model && options.model == 0 && !Saved("XmxNetwork", true))
			options.model = XeFGModels::Hlsl;

		// Tweaks is the older switch for both. The ones before it, ShareFlows, HalfInputs and SharpBlend, and CleanUi, MotionMap,
		// UiByAlpha and UiGlide aren't read anymore
		const bool tweaks = Saved("Tweaks", true);
		SetQualityTweaks(!options.stock && Start("TWEAKS", "QualityTweaks", tweaks));
		SetPerformanceTweaks(!options.stock && Start("TWEAKS", "PerformanceTweaks", tweaks));
		SetCleanUiStrength(Settings::Number("CLEAN_UI_STRENGTH").value_or(Saved("CleanUiStrength", 100)));
		if (const auto overlay = Settings::Switch("CLEAN_UI_OVERLAY"))
			options.cleanUiOverlay = *overlay;
		SetTweak(options.shareFlows, true, "SHARE_FLOWS");
		SetTweak(options.cmFlows, Saved("CmFlows", true), "CM_FLOWS");
		SetTweak(options.cmSharpBlend, Saved("CmSharpBlend", true), "CM_SHARP");		options.uiInterpolation = Start("UI_INTERPOLATION", "UiInterpolation", true);
		options.vkd3dVulkan = Start("VKD3D_INTEROP", "Vkd3dVulkan", true);
		SetXmxUploads(Settings::Number("XMX_UPLOADS").value_or(Saved("XmxUploads", 2)));
		options.xmxTimeTest = Start("XMX_TIME_TEST", "XmxTimeTest", false);

		// Wmma=false is the older AMD WMMA checkbox, off. 3 was LinAlg, which is gone
		const auto variant = Settings::Number("VARIANT").value_or(Saved("WaveMatrices",
			int32_t(Saved("Wmma", true) ? WaveMatrices::Auto : WaveMatrices::Off)));
		if (options.stock)
			options.waveMatrices = WaveMatrices::Off;
		else if (variant >= int32_t(WaveMatrices::Off) && variant <= int32_t(WaveMatrices::Cuda))
			options.waveMatrices = variant == 3 ? WaveMatrices::Auto : WaveMatrices(variant);
	}

	// Without OptiScaler that's all, with it once more when it gives its API
	const bool loaded = (Load(), true);

	// The variable that holds a setting, empty where it's the tab's to change
	std::string Held(const char* variable)
	{
		const auto value = Settings::Variable(variable);
		return value ? std::format("DLSSG_TO_XEFG_{}={}", variable, *value) : "";
	}

	std::string HeldByStock() { return Plugin::options.stock ? Held("STOCK") : ""; }

	// The same for the tab's two tweaks, each of them two settings with a variable of their own
	std::string HeldTweaks(const char* first, const char* second)
	{
		std::string held = HeldByStock();
		if (held.empty())
			held = Held("TWEAKS");
		if (held.empty() && !Held(first).empty() && !Held(second).empty())
			held = Held(first) + " and " + Held(second);
		return held;
	}

	std::string Fixed(const std::string& held)
	{
		return held.empty() ? "" : std::format("Fixed by the environment variable {}.\n", held);
	}

	// The settings changed in the tab, by key: what they were before the first change and what they are. OptiScaler keeps them in
	// memory until the user saves its settings. The dll doesn't do that by itself, it would write all of OptiScaler's
	struct Change
	{
		std::string before, now;
	};
	std::map<std::string, Change> changes;
	ULONGLONG savedCheckedAt = 0;

	void Changed(const char* key, std::string before, std::string now)
	{
		changes.try_emplace(key, std::move(before)).first->second.now = std::move(now);
		savedCheckedAt = 0;
	}

	void Save(const char* key, bool value)
	{
		api->SetBool(self, key, value);
		Changed(key, value ? "false" : "true", value ? "true" : "false");
	}

	void Save(const char* key, int32_t before, int32_t value)
	{
		api->SetInt(self, key, value);
		Changed(key, std::to_string(before), std::to_string(value));
	}

	// Whether some of them aren't in OptiScaler.ini, which is above this dll's custom\<name>\dlssg. Looked at once a second.
	// Where it isn't there, or has no such key, what was before the first change counts as saved
	bool Unsaved()
	{
		static bool unsaved = false;
		if (changes.empty() || (savedCheckedAt && GetTickCount64() - savedCheckedAt < 1000))
			return !changes.empty() && unsaved;
		savedCheckedAt = GetTickCount64();

		static const auto folder = ThisModulePath().parent_path().parent_path();
		static const auto ini = folder.parent_path().parent_path() / L"OptiScaler.ini";
		static const auto section = L"Plugin." + folder.filename().wstring();

		unsaved = std::ranges::any_of(changes, [](const auto& change)
			{
				wchar_t text[64]{};
				GetPrivateProfileStringW(section.c_str(), std::filesystem::path(change.first).c_str(), L"", text,
					DWORD(std::size(text)), ini.c_str());
				std::string saved;
				for (const wchar_t* c = text; *c; c++)
					saved += *c < 128 ? char(std::tolower(int(*c))) : '?';
				return (saved.empty() || saved == "auto" ? change.second.before : saved) != change.second.now;
			});
		return unsaved;
	}

	void Green(const char* text) { api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, text); }
	void Yellow(const char* text) { api->TextColored(1.0f, 0.8f, 0.3f, 1.0f, text); }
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
		else if (active && current.failed)
		{
			Red(std::format("XeFG couldn't start{}{}", current.problem.empty() ? "" : ": ", current.problem).c_str());
			logTooltip();
		}
		else if (active)
		{
			if (current.problem.empty())
				Green(std::format("Generating {}x", current.generatedFrames + 1).c_str());
			else
			{
				Yellow(std::format("Not generating, real frames are repeated: {}", current.problem).c_str());
				logTooltip();
			}

			if (current.width)
				api->Text(std::format("{}x{} \xC2\xB7 {}{}", current.width, current.height,
					current.hudless ? "HUDless UI" : "UI interpolated", current.hdr16 ? " \xC2\xB7 16-bit HDR" : "").c_str());

			if (current.hdr16)
			{
				api->ItemTooltip("XeFG gets 16-bit HDR as HDR10 and its frames are converted back.\n"
								 "Real frames stay as the game made them.");
			}
		}
		else
		{
			api->TextDisabled("Idle");
		}

		api->TextDisabled(std::format("dlssg-to-xefg, {}", Build::Name()).c_str());

		if (Plugin::options.stock)
		{
			Yellow("Plain XeFG, without anything of dlssg-to-xefg");
			api->ItemTooltip(Fixed(HeldByStock()).c_str());
		}

		if (state != XeFG::LoadState::Loaded)
			return;

		const auto& library = XeFG::Library();
		auto line = std::format("XeFG {}.{}.{}", library.major, library.minor, library.patch);
		// The test changes what runs every few real frames
		const bool testing = SpeedTest::Running();

		if (active && !current.failed)
		{
			const auto& model = XeFGModels::Get(current.model);
			line += std::format(" \xC2\xB7 model {}", ModelName(model.id));

			if (model.ownKernels)
			{
				line += std::format(" \xC2\xB7 {}", VariantName(current.waveMatrix));
				// XeFG's own shaders run the other parts, all of them until the kernels are compiled
				if (const uint32_t ported = NetworkPort::PortedParts();
					current.waveMatrix != WaveMatrix::Path::None && ported < NetworkPort::Parts && !testing)
					line += std::format(" ({} of {} parts)", ported, NetworkPort::Parts);
			}
		}

		api->Text(line.c_str());
		api->ItemTooltip(std::format("{}\n{}", library.path.string(),
			library.knownBuild ? "Known build" : "Functions found by scanning").c_str());

		if (const auto time = Timing::Get(); active && !current.failed && time.generated && !testing)
		{
			api->Text(std::format("GPU time: {:.2f} ms per fake frame, {:.2f} ms per real frame", time.perGenerated,
				time.perReal).c_str());
			api->ItemTooltip("What frame generation takes on the GPU, the average of the last 60 real frames.\n"
							 "Measured while this menu is open. Compare settings with this, or better with the test below, not\n"
							 "with the frame rate.");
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
		// Other GPUs than Intel's never run 17
		if (Plugin::intel)
		{
			static constexpr int32_t Models[] = { 0, XeFGModels::Cm, XeFGModels::Hlsl };
			std::string names[std::size(Models)];
			const char* items[std::size(Models)];
			bool disabled[std::size(Models)]{};
			int32_t item = 0;

			for (size_t i = 0; i < std::size(Models); i++)
			{
				const int32_t id = Models[i];
				names[i] = id ? ModelName(id) : "Auto";
				items[i] = names[i].c_str();
				disabled[i] = id == XeFGModels::Cm && (Plugin::cmFailed || !Plugin::cmModel);
				if (id == Plugin::options.model)
					item = int32_t(i);
			}

			const std::string held = Held("MODEL");
			api->Disabled(!held.empty());

			if (api->Combo("Model", &item, items, int32_t(std::size(Models)), disabled))
			{
				Save("Model", Plugin::options.model.exchange(Models[item]), Models[item]);
				// The older checkbox, off means 18 where Model is Auto
				if (!api->GetBool(self, "XmxNetwork", true))
					Save("XmxNetwork", true);
			}

			api->ItemTooltip((Fixed(held) + std::format("Which of XeFG's networks runs. The image is the same but for Cleaner UI and the\n"
				"repair of edges with lower res MVs, see the tweaks below. Those are only for 18.\n"
				"17: on {}, DX12 only.\n"
				"18: the one every GPU can run, with all the speedups below.\n"
				"Auto: 17, or 18 where 17 can't run.\n"
				"Changing it recreates XeFG's context at once. A grayed 17 can't run here or couldn't start, see the log.",
				Plugin::hasXmx ? "the GPU's XMX units" : "Intel's own kernels")).c_str());
			api->Disabled(false);
		}

		// Vulkan has cooperative matrices in place of D3D12's AMD intrinsics
		using Plugin::WaveMatrices;
		const bool vulkan = Plugin::vulkan;
		const bool noWmma = vulkan ? Plugin::cooperativeMatrices != Plugin::Xmx::Supported
			: Plugin::amdIntrinsics == Plugin::Xmx::Unsupported;
		const bool noDot = Plugin::dotProducts != Plugin::Xmx::Supported;
		const bool noCuda = Plugin::cuda != Plugin::Xmx::Supported;
		const bool none = noWmma && noDot && noCuda;

		const char* const items[] = { StockName, "Auto", DotName, vulkan ? CoopName : WmmaName, CudaName };
		const WaveMatrices values[] = { WaveMatrices::Off, WaveMatrices::Auto, WaveMatrices::DotProduct,
			vulkan ? WaveMatrices::CooperativeMatrix : WaveMatrices::AmdIntrinsics, WaveMatrices::Cuda };
		const bool disabled[] = { false, none, noDot, noWmma, noCuda };
		std::string held = HeldByStock();
		if (held.empty())
			held = Held("VARIANT");
		// None of them runs without the port, whatever is picked
		const bool noPort = held.empty() && Settings::Off("PORT");
		if (noPort)
			held = Held("PORT");
		auto item = noPort ? 0 : int32_t(std::ranges::find(values, Plugin::ForApi(Plugin::options.waveMatrices, vulkan)) - values);

		api->Disabled(none || !held.empty());

		if (api->Combo("Variant", &item, items, int32_t(std::size(items)), disabled))
		{
			// Still under the item's older name, for the settings people have
			Save("WaveMatrices", int32_t(Plugin::options.waveMatrices.exchange(values[item])), int32_t(values[item]));
		}

		api->ItemTooltip((Fixed(held) + (!model.ownKernels ? notForModel : none
			? "This GPU or driver can't run any of dlssg-to-xefg's own kernels, so XeFG's shaders run"
			: vulkan
			? "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, DP4a on RDNA2, Coop matrix on RDNA3 and RDNA4.\n"
			  "DP4a: INT8 dot products.\n"
			  "Coop matrix: INT8 matrices, needs VK_EXT_cooperative_matrix_maintenance1.\n"
			  "Cuda: the tensor cores of Nvidia RTX GPUs, any driver.\n"
			  "Changing it recreates XeFG's context."
			: "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, DP4a on RDNA2, WMMA on RDNA3 and RDNA4, DP4a where vkd3d-proton has none.\n"
			  "DP4a: INT8 dot products.\n"
			  "WMMA: INT8 matrices.\n"
			  "Cuda: the tensor cores of Nvidia RTX GPUs, any driver.\n"
			  "Changing it recreates XeFG's context.")).c_str());
		api->Disabled(false);

		// Only there on vkd3d-proton whose Vulkan device runs the network port's kernels
		if (Plugin::vkd3dVulkanAvailable)
		{
			held = Held("VKD3D_INTEROP");
			api->Disabled(!held.empty());
			bool vkd3dVulkan = Plugin::options.vkd3dVulkan;

			if (api->Checkbox("Run on vkd3d-proton's Vulkan device", &vkd3dVulkan))
			{
				Plugin::options.vkd3dVulkan = vkd3dVulkan;
				Save("Vkd3dVulkan", vkd3dVulkan);
			}

			api->ItemTooltip((Fixed(held) + "XeFG runs on the Vulkan device behind vkd3d-proton's D3D12. Off runs it on vkd3d-proton's\n"
							 "D3D12. Same output, Variant above offers what the picked one has.\n"
							 "Recreates XeFG's context.").c_str());
			api->Disabled(false);
		}

		bool qualityTweaks = Plugin::options.qualityTweaks;
		held = HeldTweaks("SHARP", "CLEAN_UI");
		const bool sharpBlend = !model.cm || Plugin::options.cmSharpBlend;
		api->Disabled(!sharpBlend || !held.empty());

		if (api->Checkbox("Quality tweaks", &qualityTweaks))
		{
			SetQualityTweaks(qualityTweaks);
			Save("QualityTweaks", qualityTweaks);
		}

		const std::string cleanUi = !model.cleanUi ? notForModel + "."
			: !Plugin::options.uiInterpolation ? "Only for interpolated UI, turn on UI interpolation."
			: !Plugin::options.cleanUi ? "Off, Quality tweaks are off."
			: Plugin::options.cleanUiStrength == 0 ? "Off, its strength is 0."
			: Plugin::cleanUiRan ? "It ran in the last fake frame."
			: !Plugin::options.halfInputs ? "It needs MVs smaller than the output, here that may take Performance tweaks."
			: "It didn't run in the last fake frame.";
		// One of the two can be held alone
		const auto one = [&](const char* variable) -> std::string
			{
				const std::string own = Held(variable);
				return own.empty() || Plugin::options.stock || held.find(own) != held.npos ? "" : "  " + Fixed(own);
			};
		const std::string offFor17 = Held("CM_SHARP").empty() ? "Off for model 17: CmSharpBlend in OptiScaler.ini." : "Off for model 17: " + Held("CM_SHARP") + ".";
		api->ItemTooltip((Fixed(held) + (!sharpBlend ? offFor17 : std::format(
			"Sharper motion: keeps the detail of moving textures. Slightly slower.\n{}"
			"Cleaner UI: UI that stands still over a moving scene no longer fades or flickers in fake frames. Slightly slower.\n{}"
			"  {}", one("SHARP"), one("CLEAN_UI"), cleanUi))).c_str());
		api->Disabled(false);

		const int32_t strengthBefore = Plugin::options.cleanUiStrength;
		int32_t strength = strengthBefore;
		held = HeldByStock().empty() ? Held("CLEAN_UI_STRENGTH") : HeldByStock();
		const bool cleans = model.cleanUi && Plugin::options.cleanUi && Plugin::options.uiInterpolation;
		api->Disabled(!cleans || !held.empty());

		if (api->SliderInt("Cleaner UI strength", &strength, 0, 200, "%d%%"))
		{
			SetCleanUiStrength(strength);
			Save("CleanUiStrength", strengthBefore, Plugin::options.cleanUiStrength);
		}

		api->ItemTooltip((Fixed(held) + "How strongly Cleaner UI holds UI that stands still. 100% is the default, 0% is off.\n"
			"Higher finds more UI, like see-through panels, but may take parts of the scene for UI.\n"
			"Show colors what it finds.\n  " + cleanUi).c_str());
		api->Disabled(false);

		// The label is short, the slider's is on the line too
		api->SameLine();
		bool overlay = Plugin::options.cleanUiOverlay;
		api->Disabled(!cleans);

		if (api->Checkbox("Show", &overlay))
			Plugin::options.cleanUiOverlay = overlay;

		api->ItemTooltip(("Colors what Cleaner UI marked, only in fake frames, so it flickers. Not saved.\n"
			"Green: UI that is held. Yellow: marked too, but it changes or is next to UI, XeFG interpolates it.\n"
			"Purple: a see-through panel, taken off the scene and put back. Blue: scene that a copy of the UI is kept out of.\n  " + cleanUi).c_str());
		api->Disabled(false);

		bool performanceTweaks = Plugin::options.performanceTweaks;
		held = HeldTweaks("HALF_INPUTS", "MOTION_MAP");
		api->Disabled(!held.empty());

		if (api->Checkbox("Performance tweaks", &performanceTweaks))
		{
			SetPerformanceTweaks(performanceTweaks);
			Save("PerformanceTweaks", performanceTweaks);
		}

		std::string performance = Fixed(held) + "Lower res MVs and depth: half the output's, if upscaling less than 2x. ";
		// 17 has no splat for the depth that the repair takes
		performance += model.cm ? "Slightly faster, edges of\nmoving things are a little less accurate.\n"
			: "Where the game gives them at\nthe output's size the motion map repairs the edges. Off: the game's size, 10-30% more GPU time\n"
			  "there, 5-10% when upscaling.\n";
		performance += one("HALF_INPUTS");
		if (sharpBlend)
			performance += std::format("Motion map: looks motion up once per motion vector instead of once per pixel, for the same image.\n"
				"Faster, needs Quality tweaks and MVs smaller than the output.\n{}  {}\n", one("MOTION_MAP"),
				!Plugin::options.sharpBlend ? "Off, Quality tweaks are off."
				: Plugin::motionMapRan ? "It ran in the last fake frame." : "It didn't run in the last fake frame.");
		performance += Plugin::options.stock ? "" : "Fake frames also share their flow nets at 3x and up, which is always on whatever this is set to.";
		api->ItemTooltip(performance.c_str());
		api->Disabled(false);

		// Without a HUDless image the UI is interpolated whatever the setting says
		const bool hudlessProvided = Plugin::hudlessProvided;
		bool uiInterpolation = !hudlessProvided || Plugin::options.uiInterpolation;
		held = Held("UI_INTERPOLATION");
		api->Disabled(!hudlessProvided || !held.empty());

		if (api->Checkbox("UI interpolation", &uiInterpolation))
		{
			Plugin::options.uiInterpolation = uiInterpolation;
			Save("UiInterpolation", uiInterpolation);
		}

		api->ItemTooltip((Fixed(held) + (hudlessProvided
			? "The UI is interpolated together with the scene. Turn off to take it from the game's\n"
			  "HUDless image instead, so it isn't warped, if that image is correct."
			: "The UI is interpolated together with the scene.\n"
			  "The game gives no HUDless image to take it from instead.")).c_str());
		api->Disabled(false);

		bool debugLines = Plugin::options.debugLines;

		if (api->Checkbox("Debug lines", &debugLines))
			Plugin::options.debugLines = debugLines;

		api->ItemTooltip("XeFG draws debug lines into the frames it generated. Not saved.");

		// Last, what's above must not move under the mouse
		if (Unsaved())
			Yellow("Changed for this session only. To keep it press Save Settings (Save INI) in OptiScaler's menu.");
	}

	void CopyText(const std::string& text)
	{
		// Plain enough for both: the GPU's name is the only part that isn't the dll's
		const int size = MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, nullptr, 0);
		const HGLOBAL memory = size > 0 ? GlobalAlloc(GMEM_MOVEABLE, size * sizeof(wchar_t)) : nullptr;
		if (!memory)
			return;

		MultiByteToWideChar(CP_UTF8, 0, text.c_str(), -1, static_cast<wchar_t*>(GlobalLock(memory)), size);
		GlobalUnlock(memory);

		bool set = false;
		if (OpenClipboard(nullptr))
		{
			EmptyClipboard();
			set = SetClipboardData(CF_UNICODETEXT, memory) != nullptr;
			CloseClipboard();
		}
		// The clipboard owns it otherwise
		if (!set)
			GlobalFree(memory);
	}

	void DrawTest()
	{
		api->Section("Please test");
		const auto view = SpeedTest::Get();

		if (!view.stopped.empty())
		{
			Red("The game stopped last time while model 17 was being tested");
			api->ItemTooltip(view.stopped.c_str());
			api->Text("If it crashed or froze, please post this line, it's the most useful report there is:");
			if (api->Button("Copy the line##stopped"))
				CopyText(view.stopped);
			api->SameLine();
			if (api->Button("Dismiss"))
				SpeedTest::ForgetStopped();
			api->Separator();
		}

		if (view.state == SpeedTest::State::Idle)
		{
			api->Text("What each speedup is worth on your GPU, measured in about a minute while you play.");
			api->Text("The numbers people post decide what gets turned on for GPUs like theirs.");
			if (api->Button(view.line.empty() ? "Run test" : "Run it again##Run test"))
				SpeedTest::Start();
			api->ItemTooltip("Close the menu and keep playing, in a scene that stays about the same. The image may change a little\n"
							 "every few frames. It ends by itself and your settings stay as they are.");
			if (!view.message.empty())
				api->TextDisabled(view.message.c_str());
		}
		else
		{
			api->Text(view.state == SpeedTest::State::Waiting ? "Waiting for fake frames, close the menu and play"
				: view.state == SpeedTest::State::Preparing ? "Preparing, keep playing"
				: std::format("Testing, {:.0f}%, about {} s left, keep playing", view.progress * 100.0f, view.seconds).c_str());
			if (api->Button("Stop"))
				SpeedTest::Stop();
		}

		if (!view.line.empty())
		{
			api->Separator();
			api->TextDisabled(view.what.c_str());
			for (const auto& row : view.rows)
			{
				if (row.ms)
					api->Text(std::format("{}: {:.2f} ms per real frame{}{}", row.name, row.ms, row.difference.empty() ? "" : ", ",
						row.difference).c_str());
				else
					Yellow(std::format("{}: {}", row.name, row.difference).c_str());
			}
			api->Text(std::format("Noise: {}{}", view.noise, view.noisy ? ", run it again in a steadier scene if you can" : "").c_str());
			api->ItemTooltip("How far the same settings are apart when they're measured twice. Smaller differences say nothing.");
			const std::string lines = view.passes.empty() ? view.line : view.line + "\n" + view.passes;
			if (api->Button("Copy"))
				CopyText(lines);
			api->ItemTooltip(lines.c_str());
			api->SameLine();
			api->Text("Please post both lines with the game's name, on Discord or at");
			api->Text("github.com/FakeMichau/dlssg-to-xefg/issues");
			if (Plugin::cmModel)
				api->Text("Run it once with Model on 17 and once on 18, and post both lines.");
		}
	}

	void DrawTab(void*)
	{
		DrawStatus();
		DrawSettings();
		DrawTest();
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

	Load();

	return api->RegisterTab(self, "dlssg-to-xefg", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
