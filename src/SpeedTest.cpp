#include "SpeedTest.h"
#include "Build.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Plugin.h"
#include "RealVendor.h"
#include "Settings.h"
#include "Util.h"
#include "Vkd3d.h"
#include "XeFGModels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <format>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <utility>

using namespace SpeedTest;

namespace
{
	// A variant stays for Hold sets and only the last Counted of them count: some of the options change what a frame keeps for
	// the next pair. Not 4: XeFG's cost can alternate in steps of 4 real frames
	constexpr uint32_t Hold = 5, Counted = 3;
	constexpr ULONGLONG MeasureMs = 30000;
	constexpr size_t LeastRounds = 8;
	// Without a set for this long the game stopped generating
	constexpr ULONGLONG GapMs = 5000;
	constexpr ULONGLONG PrepareLimitMs = 120000;
	// Sets to wait for the last times, longer than GpuTimer keeps them
	constexpr uint32_t ReadingSets = 100;

	struct Variant
	{
		std::string name;
		Tweaks tweaks;
		uint32_t ran = 0;   // as Preparing found it
		bool steady = true; // and in this cycle of it always the same
		bool seen = false;
		size_t base = 0; // the variant its difference is against
		std::string failure;  // why its frames aren't generated, while preparing
		uint32_t failures = 0; // sets it happened in while measuring, the last one's reason is failure then
	};

	// One variant's times in one round
	struct Times
	{
		double sum = 0.0;
		uint32_t count = 0;
		double Mean() const { return sum / count; }
	};

	struct Tag
	{
		size_t round;
		size_t variant;
		uint32_t intervals;
	};

	// The settings a test compares with: when one changes it's over
	struct Settings
	{
		Tweaks tweaks;
		Plugin::WaveMatrices waveMatrices;
		int32_t model;
		bool uiInterpolation;
		bool vkd3dVulkan;
		bool debugLines;

		bool operator==(const Settings&) const = default;
	};

	std::mutex mutex; // guards all below
	std::atomic<State> state = State::Idle;
	size_t fixedRounds = 0; // DLSSG_TO_XEFG_TEST's

	const void* generator = nullptr;
	Settings settings;
	Situation situation;
	// Only with model 17, to tell a lost GPU from a game that goes on. Never destroyed: a game that exits during a test may have
	// unloaded D3D12 before
	auto& cmDevice = *new Microsoft::WRL::ComPtr<ID3D12Device>;
	XmxUploads::Mode uploadMode = XmxUploads::Mode::XeFG;
	XmxUploads::Counts uploads;
	std::string header; // the line's first part
	std::vector<Row> failed; // the variants that weren't measured, and why

	std::vector<Variant> variants;
	std::vector<size_t> order;
	std::vector<std::vector<Times>> rounds;
	std::map<uint64_t, Tag> tags; // real frames whose times are still to come
	uint64_t firstFrame = 1, lastFrame = 0; // the test's
	uint64_t frame = 0;
	uint32_t step = 0;     // sets of the cycle or round so far
	size_t current = 0;    // variant
	bool inSet = false;    // its end hasn't come
	uint32_t readingSets = 0;
	uint32_t random = 12345;
	ULONGLONG lastSetAt = 0, startedAt = 0;

	// The last test's
	std::string message, resultLine, resultWhat, resultNoise;
	bool noisy = false;
	std::vector<Row> resultRows;

	std::string stopped;
	bool stoppedRead = false;

	// DLSSG_TO_XEFG_TEST=1 runs the test with the first generated frames, for runs without the menu. A higher number: that many
	// rounds, however long they take
	const bool environmentRead = []
		{
			const int rounds = ::Settings::Number("TEST").value_or(0);
			if (rounds > 0)
				state = State::Waiting;
			if (rounds > 1)
				fixedRounds = size_t(rounds);
			return true;
		}();

	Tweaks Own()
	{
		const auto& o = Plugin::options;
		Tweaks tweaks;
		tweaks.sharpBlend = o.sharpBlend;
		tweaks.cleanUi = o.cleanUi;
		tweaks.halfInputs = o.halfInputs;
		tweaks.motionMap = o.motionMap;
		tweaks.shareFlows = o.shareFlows;
		tweaks.cmFlows = o.cmFlows;
		tweaks.cmSharpBlend = o.cmSharpBlend;
		return o.stock ? XeFGAlone(tweaks) : tweaks;
	}

	Settings CurrentSettings()
	{
		const auto& o = Plugin::options;
		return { Own(), o.waveMatrices, o.model, o.uiInterpolation, o.vkd3dVulkan, o.debugLines };
	}

	bool Cm() { return XeFGModels::Get(situation.model).cm; }

	std::filesystem::path NotePath() { return ThisModulePath().replace_extension(L".test.txt"); }

	// Model 17 has hung GPUs, which ends the game before anything can be posted. So the test on it leaves a note of what it's
	// about to run, on the disk before that is recorded, and takes it back at its end. A start that finds one shows it
	void Note(const std::string& stage)
	{
		const std::string text = std::format("{} | the game stopped during the test, at: {} | uploads mode {} ({})\n", header, stage,
			(int32_t)uploadMode, XmxUploads::Name(uploadMode));
		const HANDLE file = CreateFileW(NotePath().c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr, CREATE_ALWAYS,
			FILE_ATTRIBUTE_NORMAL | FILE_FLAG_WRITE_THROUGH, nullptr);
		if (file == INVALID_HANDLE_VALUE)
			return;
		DWORD written = 0;
		WriteFile(file, text.data(), DWORD(text.size()), &written, nullptr);
		CloseHandle(file);
	}

	// The test is over, whichever way
	void Reset()
	{
		// After a lost GPU the note is what's left of it
		if (cmDevice && cmDevice->GetDeviceRemovedReason() == S_OK)
			DeleteFileW(NotePath().c_str());
		cmDevice.Reset();
		state = State::Idle;
		generator = nullptr;
		situation = {};
		variants.clear();
		order.clear();
		rounds.clear();
		tags.clear();
		inSet = false;
	}

	void End(std::string why)
	{
		Log::Info("Test: {}", why);
		message = std::move(why);
		Reset();
	}

	const char* Route(ID3D12Device* device)
	{
		if (D3D12OnVk::IsDevice(device))
			return Plugin::vkd3dVulkanAvailable ? "Vulkan through vkd3d-proton" : "Vulkan";
		Microsoft::WRL::ComPtr<ID3D12DXVKInteropDevice> interop;
		return SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&interop))) ? "D3D12 on vkd3d-proton" : "D3D12";
	}

	// What the network runs on
	std::string Kernels(uint32_t ran)
	{
		const auto& model = XeFGModels::Get(situation.model);
		if (!model.ownKernels)
			return Plugin::hasXmx ? model.name : model.nameNoXmx;

		uint32_t parts = 0;
		for (uint32_t part = 0; part < NetworkPort::Parts; part++)
			parts += (ran & NetworkPort::RanPart << part) != 0;
		if (!parts)
			return "XeFG's shaders";
		return parts == NetworkPort::Parts ? NetworkPort::PathName(situation.path)
			: std::format("{} ({} of {} parts)", NetworkPort::PathName(situation.path), parts, NetworkPort::Parts);
	}

	std::string Header(uint32_t ran)
	{
		const uint32_t ids = RealVendor::PciIds(situation.device);
		// Whatever the user's environment holds is in every number
		const std::string variables = ::Settings::Variables();
		return std::format("dlssg-to-xefg {} | {:04x}:{:04x} {} | {} | {}x{} {}X{} | model {}, {}{}{}", Build::Name(), ids >> 16,
			ids & 0xFFFF, RealVendor::Name(situation.device), Route(situation.device), situation.width, situation.height,
			situation.frames + 1, situation.hdr16 ? ", 16-bit HDR" : "", situation.model, Kernels(ran), variables.empty() ? "" : " | variables: ",
			variables);
	}

	// The variants that may differ here, Preparing finds out which of them do. None needs another XeFG context
	void MakeVariants()
	{
		const Tweaks now = settings.tweaks;
		variants.clear();
		const auto add = [&](const char* name, auto&& change)
			{
				Variant variant{ name, now };
				change(variant.tweaks);
				variants.push_back(std::move(variant));
			};

		add("now", [](Tweaks&) {});
		add("now again", [](Tweaks&) {});

		if (Cm())
		{
			add("XeFG's splat", [](Tweaks& t) { t.paddedSplat = false; });
			add("inputs as given", [](Tweaks& t) { t.halfInputs = false; });
			add("no motion map", [](Tweaks& t) { t.motionMap = false; });
			add("no sharp blend", [](Tweaks& t) { t.sharpBlend = false; });
			// Last while preparing: switching changes the constants whose uploads are suspected of the hangs
			add("no sharing", [](Tweaks& t) { t.cmFlows = false; });
			return;
		}

		add("XeFG alone", [](Tweaks& t) { t = XeFGAlone(t); });
		add("kernels only", [](Tweaks& t) { const bool kernels = t.kernels; t = XeFGAlone(t); t.kernels = kernels; });
		// Cleaner UI brings the map along, and runs on the sharp blend's output
		add("no motion map", [](Tweaks& t) { t.motionMap = t.cleanUi = false; });
		add("no sharp blend", [](Tweaks& t) { t.sharpBlend = t.cleanUi = false; });
		add("inputs as given", [](Tweaks& t) { t.halfInputs = false; });
		add("no Cleaner UI", [](Tweaks& t) { t.cleanUi = false; });
		add("no sharing", [](Tweaks& t) { t.shareFlows = t.share = false; });
	}

	// Drops the variants that run the same as what they're compared with, or whose frames aren't generated
	void Prune()
	{
		const uint32_t now = variants[0].ran;
		const auto find = [](const char* name)
			{ return size_t(std::ranges::find(variants, name, &Variant::name) - variants.begin()); };

		std::vector<std::string> same;
		const auto drop = [&](size_t i) { same.push_back(variants[i].name); };
		failed.clear();
		// Where Cleaner UI runs, the two others that go without it are against that: against now they'd be a sum of two
		const size_t clean = find("no Cleaner UI"), alone = find("XeFG alone");
		const bool cleans = (now & NetworkPort::RanClean) && variants[clean].failure.empty();
		for (size_t i = 2; i < variants.size(); i++)
		{
			auto& v = variants[i];
			if (!v.failure.empty())
			{
				failed.push_back({ v.name, 0.0f, "didn't generate, " + v.failure });
				Log::Warn("Test: {} didn't generate: {}", v.name, v.failure);
				drop(i);
				continue;
			}
			if (cleans && (v.name == "no motion map" || v.name == "no sharp blend"))
				v.base = clean;
			if (v.ran == variants[v.base].ran || (v.name == "kernels only" && v.ran == variants[alone].ran))
				drop(i);
		}

		const std::string base = clean < variants.size() ? variants[clean].name : "";
		std::erase_if(variants, [&](const Variant& v) { return std::ranges::find(same, v.name) != same.end(); });
		for (auto& v : variants)
			if (v.base)
				v.base = find(base.c_str());
	}

	std::string Percent(double ratio)
	{
		const double percent = (ratio - 1.0) * 100.0;
		return std::abs(percent) < 9.95 ? std::format("{:+.1f}%", percent) : std::format("{:+.0f}%", percent);
	}

	// The mean without the lowest and the highest fifth
	double Trimmed(std::vector<double> values)
	{
		std::ranges::sort(values);
		const size_t cut = values.size() / 5;
		double sum = 0.0;
		for (size_t i = cut; i < values.size() - cut; i++)
			sum += values[i];
		return sum / double(values.size() - 2 * cut);
	}

	// A variant's times in one round. "now" is both of its turns
	Times InRound(const std::vector<Times>& round, size_t variant)
	{
		Times times = round[variant];
		if (variant == 0)
			times.sum += round[1].sum, times.count += round[1].count;
		return times;
	}

	std::string Ran(uint32_t ran)
	{
		static constexpr std::pair<uint32_t, const char*> Names[] = { { NetworkPort::RanPart * 7, "kernels" },
			{ NetworkPort::RanSharp, "sharp blend" }, { NetworkPort::RanMap, "motion map" }, { NetworkPort::RanClean, "Cleaner UI" },
			{ NetworkPort::RanSplat, "padded splat" }, { NetworkPort::RanQuarters, "quarters" }, { NetworkPort::RanScaled, "flows scaled" },
			{ NetworkPort::RanShared, "flows shared" }, { RanLowered, "inputs lowered" } };
		std::string text;
		for (const auto& [bits, name] : Names)
			if (ran & bits)
				text += (text.empty() ? "" : ", ") + std::string(name);
		return text.empty() ? "nothing of the dll's" : text;
	}

	// The times are in
	void Finish()
	{
		// Each round's ratio by itself: the scene and the GPU's clocks change over the test, hardly within a round
		std::vector<double> ms, again;
		for (const auto& round : rounds)
		{
			if (const Times now = InRound(round, 0); now.count)
				ms.push_back(now.Mean());
			if (round[0].count && round[1].count)
				again.push_back(round[1].Mean() / round[0].Mean());
		}

		if (again.size() < 3)
			return End("The GPU's time couldn't be measured, there is no result");

		// How far the same settings are apart: what the two turns of them differ by, or could have by chance
		const double mean = Trimmed(again);
		double spread = 0.0;
		for (const double ratio : again)
			spread += (ratio - mean) * (ratio - mean);
		spread = std::sqrt(spread / double(again.size() - 1) / double(again.size()));
		const double noise = (std::max)(std::abs(mean - 1.0), 2.0 * spread) * 100.0;

		resultRows = { { "now", float(Trimmed(ms)), "" } };
		resultWhat = header;
		resultLine = header;
		if (Cm())
		{
			const std::string failure = NetworkPort::CmFailure(situation.device), sharpFailure = NetworkPort::CmSharpFailure(situation.device);
			const bool sharp = variants[0].ran & NetworkPort::RanSharp, map = variants[0].ran & NetworkPort::RanMap;
			resultLine += std::format(" | uploads mode {}: {} redirected, {} copied | flow scaling {} | sharp blend {} | XeFG sees {:04x}",
				(int32_t)uploadMode, uploads.redirected, uploads.corrected + uploads.passed, failure.empty() ? "fine" : "failed: " + failure,
				!sharpFailure.empty() ? "failed: " + sharpFailure : !sharp ? "off" : map ? "fine, with the motion map" : "fine, without the motion map",
				RealVendor::ShownVendor(situation.device));
		}
		// Sets of the measuring whose frames weren't generated, which aren't in the times
		const auto failures = [](const Variant& v)
			{ return v.failures ? std::format(" ({} times not generated: {})", v.failures, v.failure) : ""; };
		variants[0].failures += variants[1].failures;
		if (variants[0].failure.empty())
			variants[0].failure = variants[1].failure;
		resultLine += std::format(" | now {:.2f} ms{}", resultRows[0].ms, failures(variants[0]));
		resultRows[0].difference = failures(variants[0]);
		Log::Info("Test: now {:.3f} ms, {} rounds. Ran: {}", resultRows[0].ms, rounds.size(), Ran(variants[0].ran));

		for (size_t i = 2; i < variants.size(); i++)
		{
			const auto& variant = variants[i];
			std::vector<double> ratios, times;
			for (const auto& round : rounds)
				if (const Times base = InRound(round, variant.base); base.count && round[i].count)
					ratios.push_back(round[i].Mean() / base.Mean()), times.push_back(round[i].Mean());
			if (ratios.size() < 3)
			{
				failed.push_back({ variant.name, 0.0f, "not measured" + failures(variant) });
				continue;
			}

			std::string difference = Percent(Trimmed(ratios));
			if (variant.base)
				difference += " over " + variants[variant.base].name;
			difference += failures(variant);
			Log::Info("Test: {} {:.3f} ms, {}. Ran: {}", variant.name, Trimmed(times), difference, Ran(variant.ran));
			resultLine += std::format(" | {} {}", variant.name, difference);
			resultRows.push_back({ variant.name, float(Trimmed(times)), std::move(difference) });
		}

		resultNoise = std::format("{:.1f}%", noise);
		noisy = noise > 2.0;
		for (const auto& row : failed)
		{
			resultLine += std::format(" | {} {}", row.name, row.difference);
			resultRows.push_back(row);
		}
		resultLine += " | noise " + resultNoise;
		Log::Info("{}", resultLine);
		message.clear();
		Reset();
	}

	// No set for a while: the game stopped generating, whoever notices first
	bool GoneQuiet(ULONGLONG now)
	{
		if (state <= State::Waiting || now - lastSetAt <= GapMs)
			return false;
		if (state == State::Reading)
			Finish();
		else
			End("The game stopped generating frames before the test was done");
		return true;
	}

	void Shuffle()
	{
		for (size_t i = order.size(); i > 1; i--)
		{
			random = random * 1664525u + 1013904223u;
			std::swap(order[i - 1], order[(random >> 16) % i]);
		}
	}

	// A cycle of Preparing is through: whether every variant ran the same in it as in the one before, with nothing being compiled
	bool Steady()
	{
		const bool steady = std::ranges::all_of(variants, [](const Variant& v) { return v.steady && v.seen; });
		for (auto& v : variants)
			v.steady = true;
		return steady;
	}

	// The GPU is a few frames behind: it may still have been at the variant before
	std::string Stage(size_t before)
	{
		return std::format("{} after {}, {}", variants[current].name, variants[before].name,
			state == State::Preparing ? "preparing" : std::format("round {}", rounds.size()));
	}

	// The variant of the set that begins
	void Advance(ULONGLONG now)
	{
		if (step == order.size() * Hold)
		{
			step = 0;
			if (state == State::Preparing && Steady())
			{
				if (const auto& now = variants[0].failure.empty() ? variants[1] : variants[0]; !now.failure.empty())
					return End("The frames aren't generated any more: " + now.failure);
				Prune();
				header = Header(variants[0].ran);
				order.resize(variants.size());
				for (size_t i = 0; i < order.size(); i++)
					order[i] = i;
				current = 0;
				state = State::Measuring;
				startedAt = now;
			}
			else if (state == State::Preparing && now - startedAt > PrepareLimitMs)
				return End("What runs didn't settle in two minutes, the test needs a steadier scene");
			else if (state == State::Measuring &&
				(fixedRounds ? rounds.size() >= fixedRounds : rounds.size() >= LeastRounds && now - startedAt >= MeasureMs))
			{
				state = State::Reading;
				readingSets = 0;
				return;
			}

			if (state == State::Measuring)
			{
				Shuffle();
				rounds.emplace_back(variants.size());
			}
		}

		const size_t before = std::exchange(current, order[step / Hold]);
		if (step % Hold == 0 && Cm())
			Note(Stage(before));
		step++;
	}
} // namespace

Tweaks SpeedTest::XeFGAlone(Tweaks tweaks)
{
	tweaks.sharpBlend = tweaks.cleanUi = tweaks.motionMap = tweaks.halfInputs = false;
	tweaks.shareFlows = tweaks.cmFlows = tweaks.kernels = tweaks.paddedSplat = tweaks.share = false;
	tweaks.ownFlows = true;
	return tweaks;
}

bool SpeedTest::Running() { return state != State::Idle; }

Tweaks SpeedTest::BeginSet(const void* caller, uint64_t realFrame)
{
	const Tweaks own = Own();
	if (state == State::Idle)
		return own;

	std::scoped_lock lock(mutex);
	const ULONGLONG now = GetTickCount64();
	if (state == State::Waiting)
	{
		// The first sets are the user's own, they tell what there is to test
		generator = caller;
		settings = CurrentSettings();
		frame = realFrame;
		lastSetAt = now;
		situation = {};
		return own;
	}

	if (state == State::Idle || caller != generator || GoneQuiet(now))
		return own;

	lastSetAt = now;
	if (CurrentSettings() != settings)
	{
		End("A setting changed, the test stopped");
		return own;
	}

	// The last set's end never came
	if (inSet && state == State::Preparing)
		variants[current].steady = false;
	inSet = false;

	if (state == State::Reading)
	{
		if (tags.empty() || ++readingSets > ReadingSets)
			Finish();
		return own;
	}

	Advance(now);
	if (state != State::Preparing && state != State::Measuring)
		return own;

	frame = lastFrame = realFrame;
	inSet = true;
	return variants[current].tweaks;
}

void SpeedTest::Captured(const void* caller, const Situation& now)
{
	if (state == State::Idle)
		return;

	std::scoped_lock lock(mutex);
	if (state == State::Idle || caller != generator)
		return;

	if (state == State::Waiting)
	{
		situation = now;
		return;
	}

	if (now.context != situation.context || now.device != situation.device || now.frames != situation.frames ||
		now.width != situation.width || now.height != situation.height || now.model != situation.model || now.path != situation.path)
		End("XeFG was recreated or the number of generated frames changed, the test stopped");
}

void SpeedTest::EndSet(const void* caller, bool complete, const std::string& failure, uint32_t ran, uint32_t intervals)
{
	if (state == State::Idle)
		return;

	std::scoped_lock lock(mutex);
	if (state == State::Idle || caller != generator)
		return;

	if (situation.uploads)
	{
		uploadMode = situation.uploads->GetMode();
		uploads = situation.uploads->Total();
	}

	if (state == State::Waiting)
	{
		if (!complete || !situation.context)
			return;

		message.clear();
		header = Header(ran);
		Log::Info("Test: starting");
		if (Cm())
		{
			cmDevice = situation.device;
			Note("the start");
		}

		MakeVariants();
		order.resize(variants.size());
		for (size_t i = 0; i < order.size(); i++)
			order[i] = i;
		step = 0;
		current = 0;
		firstFrame = lastFrame = frame + 1;
		startedAt = GetTickCount64();
		state = State::Preparing;
		return;
	}

	if (!inSet)
		return;
	inSet = false;

	const uint32_t part = (step - 1) % Hold;
	if (part < Hold - Counted)
		return;

	auto& variant = variants[current];
	complete = complete && NetworkPort::Progress().total == 0;
	if (state == State::Preparing)
	{
		// One that fails each time for the same reason is as steady as one that runs
		variant.steady = variant.steady && (complete || !failure.empty()) && variant.seen && variant.ran == ran && variant.failure == failure;
		variant.seen = true;
		variant.ran = ran;
		variant.failure = failure;
	}
	else if (!failure.empty())
	{
		variant.failures++;
		variant.failure = failure;
	}
	// One that ran something else, after a cut or while a menu took the HUDless image away, isn't of its variant
	else if (complete && variant.ran == ran)
		tags[frame] = { rounds.size() - 1, current, intervals };
}

void SpeedTest::Gone(const void* caller)
{
	std::scoped_lock lock(mutex);
	if (state > State::Waiting && caller == generator)
		End("The game turned frame generation off, the test stopped");
}

void SpeedTest::Shutdown()
{
	std::scoped_lock lock(mutex);
	if (state > State::Waiting)
		End("The game shut frame generation down, the test stopped");
}

bool SpeedTest::Timed(uint64_t timedFrame, float ms, uint32_t intervals)
{
	std::scoped_lock lock(mutex);
	if (const auto tag = tags.find(timedFrame); tag != tags.end())
	{
		if (tag->second.intervals == intervals)
		{
			auto& times = rounds[tag->second.round][tag->second.variant];
			times.sum += ms;
			times.count++;
		}
		tags.erase(tag);
	}
	return timedFrame >= firstFrame && timedFrame <= lastFrame;
}

void SpeedTest::Start()
{
	std::scoped_lock lock(mutex);
	if (state != State::Idle)
		return;
	message.clear();
	resultRows.clear();
	resultLine.clear();
	state = State::Waiting;
}

void SpeedTest::Stop()
{
	std::scoped_lock lock(mutex);
	if (state != State::Idle)
		End("Stopped");
}

View SpeedTest::Get()
{
	std::scoped_lock lock(mutex);
	const ULONGLONG now = GetTickCount64();
	GoneQuiet(now);

	if (!std::exchange(stoppedRead, true) && state == State::Idle)
	{
		std::ifstream file(NotePath());
		if (std::getline(file, stopped))
			Log::Warn("Test: the last one didn't get to its end. {}", stopped);
	}

	View view;
	view.state = state;
	if (view.state == State::Measuring)
	{
		const float least = float(rounds.size() - 1) / float(fixedRounds ? fixedRounds : LeastRounds);
		view.progress = (std::min)(1.0f, fixedRounds ? least : (std::min)(least, float(now - startedAt) / float(MeasureMs)));
	}
	view.message = message;
	view.rows = resultRows;
	view.what = resultWhat;
	view.noise = resultNoise;
	view.noisy = noisy;
	view.line = resultLine;
	view.stopped = stopped;
	return view;
}

void SpeedTest::ForgetStopped()
{
	std::scoped_lock lock(mutex);
	stopped.clear();
	if (!cmDevice)
		DeleteFileW(NotePath().c_str());
}
