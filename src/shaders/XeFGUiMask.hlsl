// Cleaner UI: which cells of 8x8 pixels have interface in the two real frames, a bit each. Where a pixel of the shown frame
// isn't as in the game's image without interface (the HUD-less color), once per pair of real frames. After the cells come
// the same with those of the cells around them, so that one read tells whether there's interface near a pixel.
//
// GROW 1: the second pass, which writes those
#if GROW
#define RS "RootConstants(num32BitConstants=2, b0), UAV(u0)"
cbuffer Constants : register(b0) { uint2 size; };
RWByteAddressBuffer mask : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint2 cells = (size + 7) / 8;
	if (any(id.xy >= cells))
		return;

	uint found = 0;
	[unroll] for (int i = 0; i < 9; i++)
	{
		const int2 cell = clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, 0, int2(cells) - 1);
		found |= mask.Load((cell.y * cells.x + cell.x) << 2);
	}

	mask.Store((cells.x * (cells.y + id.y) + id.x) << 2, found);
}
#else
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), " \
	"DescriptorTable(SRV(t2)), DescriptorTable(SRV(t3)), UAV(u0)"

cbuffer Constants : register(b0) { uint2 size; };
Texture2D<float4> shown0 : register(t0); // previous and next
Texture2D<float4> shown1 : register(t1);
Texture2D<float4> bare0 : register(t2);
Texture2D<float4> bare1 : register(t3);
RWByteAddressBuffer mask : register(u0);

#include "UiApart.hlsli"

groupshared uint found;

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	if (index == 0)
		found = 0;
	GroupMemoryBarrierWithGroupSync();

	const int3 p = int3(min(id.xy, size - 1), 0);
	const uint here = (Apart(shown0.Load(p).rgb, bare0.Load(p).rgb) ? 1 : 0) | (Apart(shown1.Load(p).rgb, bare1.Load(p).rgb) ? 2 : 0);
	if (here)
		InterlockedOr(found, here);
	GroupMemoryBarrierWithGroupSync();

	if (index == 0)
		mask.Store((group.y * ((size.x + 7) / 8) + group.x) << 2, found);
}
#endif
