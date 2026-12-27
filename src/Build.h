// Which build this is: the release's number and commit, both set by .github/workflows/release.yml
#pragma once

#include <string>

namespace Build
{
#define BUILD_TEXT_(x) #x
#define BUILD_TEXT(x) BUILD_TEXT_(x)
	inline constexpr const char* Number = BUILD_TEXT(BUILD_NUMBER);
	inline constexpr const char* Commit = BUILD_TEXT(BUILD_COMMIT);
#undef BUILD_TEXT
#undef BUILD_TEXT_

	// "build 31 (deab695)", "dev build" for one that isn't a release
	inline std::string Name()
	{
		const std::string number = Number;
		return number == "dev" ? "dev build" : "build " + number + " (" + Commit + ")";
	}
} // namespace Build
