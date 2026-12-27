// XeFG's networks and what of this dll runs with each. Everything that depends on which one runs asks this table
#pragma once

#include <cstdint>
#include <iterator>

namespace XeFGModels
{
	// XeFG's own numbers. The CM one needs Intel's D3D12 driver extension, the HLSL one runs on any GPU
	enum Id : int32_t
	{
		Cm = 17,
		Hlsl = 18, // 17's network and weights, XeFG's default
	};

	struct Model
	{
		int32_t id;
		const char* name;      // in the tab
		const char* nameNoXmx; // the same on a GPU without XMX: Intel's Meteor Lake runs the CM kernels on dot products
		bool cm;               // CM kernels: only Intel GPUs, with the driver's D3D12 extension
		// The dll's kernels for its layers: wave matrices (WaveMatrix) and the network port (NetworkPort)
		bool ownKernels;
		bool cleanUi; // Cleaner UI. Both have the sharp blend and its motion map
	};

	// Of the CM one's passes only the splat and the stem are HLSL and known to the dll
	inline constexpr Model All[] = {
		{ Cm, "XMX", "Intel", true, false, false },
		{ Hlsl, "default", "default", false, true, true },
	};

	// The default one for a number that isn't in the table
	constexpr const Model& Get(int32_t id)
	{
		for (const Model& model : All)
		{
			if (model.id == id)
				return model;
		}

		return All[std::size(All) - 1];
	}

	static_assert(Get(0).id == Hlsl);
} // namespace XeFGModels
