#include "Settings.h"

#include <Windows.h>

#include <cstdlib>
#include <string_view>

namespace
{
	constexpr std::string_view Prefix = "DLSSG_TO_XEFG_";
}

std::optional<std::string> Settings::Variable(const char* name)
{
	char value[64]{};
	const DWORD length = GetEnvironmentVariableA((std::string(Prefix) + name).c_str(), value, sizeof(value));
	if (!length || length >= sizeof(value))
		return std::nullopt;
	return value;
}

std::optional<bool> Settings::Switch(const char* name)
{
	const auto value = Variable(name);
	return value ? std::optional(value->front() != '0') : std::nullopt;
}

std::optional<int32_t> Settings::Number(const char* name)
{
	const auto value = Variable(name);
	return value ? std::optional<int32_t>(atoi(value->c_str())) : std::nullopt;
}

std::string Settings::Variables()
{
	std::string text;
	const auto all = GetEnvironmentStringsW();
	for (const wchar_t* entry = all; entry && *entry; entry += wcslen(entry) + 1)
	{
		std::string narrow;
		for (const wchar_t* c = entry; *c; c++)
			narrow += *c < 128 ? char(*c) : '?';
		if (narrow.starts_with(Prefix))
			text += (text.empty() ? "" : " ") + narrow.substr(Prefix.size());
	}
	if (all)
		FreeEnvironmentStringsW(all);
	return text;
}
