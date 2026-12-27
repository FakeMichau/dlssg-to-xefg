#include "Log.h"
#include "Build.h"
#include "Util.h"

#include <Windows.h>

#include <cstdint>
#include <fstream>
#include <map>
#include <mutex>

void Log::Write(std::string_view level, std::string_view message)
{
	static std::mutex mutex;
	static std::ofstream file = []
		{
			std::ofstream log(ThisModulePath().replace_extension(L".log"), std::ios::trunc);
			log << "dlssg-to-xefg " << Build::Name() << "\n";
			return log;
		}();

	SYSTEMTIME now;
	GetLocalTime(&now);
	auto line = std::format("[{:02}:{:02}:{:02}.{:03}] [{}] {}\n", now.wHour, now.wMinute, now.wSecond,
		now.wMilliseconds, level, message);

	std::scoped_lock lock(mutex);
	OutputDebugStringA(line.c_str());
	file << line << std::flush;
}

void Log::Counted(std::string_view level, const std::string& message)
{
	// Messages with something in them that is new every time would only fill it
	constexpr size_t MaxMessages = 200;
	static std::mutex mutex;
	static std::map<std::string, uint64_t> counts;
	uint64_t count = 0, next = 1;
	{
		std::scoped_lock lock(mutex);
		if (counts.size() == MaxMessages && !counts.contains(message))
			return;
		count = ++counts[message];
		if (counts.size() == MaxMessages && count == 1)
			Write("warn", "The next message is the last new one of those that can come with every frame");
	}

	while (next < count)
		next *= 10;
	if (next == count)
		Write(level, count == 1 ? message : std::format("{} ({} times so far)", message, count));
}
