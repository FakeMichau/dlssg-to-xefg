// Cleaner UI: where the two real frames have interface, once per pair of them, for SharpBlend.hlsl's CLEAN. A pixel has some
// where the shown frame isn't as in the game's image without interface (the HUD-less color). Four passes, by PASS:
// 0: a word for each cell of 8x8 pixels with the bits below, and how much of what moves has any
// 1: by that, whether the image is of use at all. One of another frame, or from before the game's last effects, isn't as the
//    shown frame wherever something moves, and all of that would be taken for interface
// 2: for 16x16 pixels with interface that isn't the same in both frames, whether it changes in its place, as a number does, or
//    goes somewhere, with the scene or on its own: then the network's blend moves it along
// 3: after the cells, the same with the bits of the cells around them, so that one read tells what is near a pixel. All 0
//    where the image isn't of use, and then the blend's second pass does nothing
//
// That an image has to be checked, by how much of what moves differs, and that interface which changes in its place is best shown
// as it is in the nearer real frame, is from Valarck's fork

static const uint InPrevious = 1, InNext = 2, Changes = 4, Stays = 8;

RWByteAddressBuffer mask : register(u0);
RWByteAddressBuffer check : register(u1);

// check's words
static const uint Moving = 0, Differing = 4;  // cells of this pair where the scene moves, and of those the ones with interface
static const uint Wait = 8;                   // good pairs that are still needed for the image to be used again
static const uint Share = 12;                 // of what moves that differs, in %, of the last pair that told
static const uint Pairs = 16;                 // that told, since ever

#define SRVS "DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), DescriptorTable(SRV(t2)), DescriptorTable(SRV(t3)), "

#if PASS == 0 || PASS == 2
Texture2D<float4> shown0 : register(t0); // previous and next
Texture2D<float4> shown1 : register(t1);
Texture2D<float4> bare0 : register(t2);
Texture2D<float4> bare1 : register(t3);

#include "UiApart.hlsli"

float Most(float3 v) { return max(max(v.x, v.y), v.z); }
#endif

#if PASS != 2
cbuffer Constants : register(b0) { uint2 size; };
#endif

#if PASS == 0
groupshared uint found;

[RootSignature("RootConstants(num32BitConstants=2, b0), " SRVS "UAV(u0), UAV(u1)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	static const uint Moves = 64;

	if (index == 0)
		found = 0;
	GroupMemoryBarrierWithGroupSync();

	const int3 p = int3(min(id.xy, size - 1), 0);
	const float3 shownA = shown0.Load(p).rgb, shownB = shown1.Load(p).rgb, bareA = bare0.Load(p).rgb, bareB = bare1.Load(p).rgb;
	const bool hasA = Apart(shownA, bareA), hasB = Apart(shownB, bareB);
	const float behind = Most(abs(bareB - bareA));
	uint here = (hasA ? InPrevious : 0) | (hasB ? InNext : 0) | (behind > 0.03 ? Moves : 0);

	// More than by the scene that may show through
	if (hasA != hasB || (hasA && Most(abs(shownB - shownA)) > behind + 0.03))
		here |= Changes;
	if (here)
		InterlockedOr(found, here);
	GroupMemoryBarrierWithGroupSync();

	if (index != 0)
		return;

	const uint2 cells = (size + 7) / 8;
	const uint cell = group.y * cells.x + group.x;
	mask.Store(cell << 2, found & ~Moves);
	uint before;
	if (found & Moves)
	{
		check.InterlockedAdd(Moving, 1, before);
		if (found & (InPrevious | InNext))
			check.InterlockedAdd(Differing, 1, before);
	}
}
#elif PASS == 1
[RootSignature("RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)")]
[numthreads(1, 1, 1)]
void main()
{
	const uint2 cells = (size + 7) / 8, counts = check.Load2(Moving);
	check.Store2(Moving, uint2(0, 0));

	// While hardly anything moves any image looks right, and does no harm
	if (counts.x * 16 < cells.x * cells.y)
		return;

	const uint waited = check.Load(Wait);
	check.Store(Wait, counts.y * 5 > counts.x * 2 ? 60 : waited - min(waited, 1));
	check.Store(Share, (counts.y * 100 + counts.x - 1) / counts.x);
	check.Store(Pairs, check.Load(Pairs) + 1);
}
#elif PASS == 2
// The constants of SharpBlend.hlsl's MAP
cbuffer Constants : register(b0)
{
	uint2 size, pad0;
	uint4 pad1, pad2, pad3;
	int2 vectorSize;
	uint2 pad4;
	uint4 pad5;
	float2 toOutput, cellOffset;
	float toPrevious;
	uint3 pad6;
	uint4 pad7;
	uint pad8, flowWidth;
	uint2 flowSize, flowOutput;
	float2 texel;
	float flowScale, time;
};

ByteAddressBuffer flows : register(t4);
RWByteAddressBuffer map : register(u2);
SamplerState linearClamp : register(s0);

#include "XeFGMotionMap.hlsli"

// Interface as numbers to compare, a texel for 2x2 pixels: none is 0, and it's from 1 to 2 by its light
static const int Window = 16, Range = 2, Side = Window + 2 * Range, Small = 2 * Range + 1, Ways = 6;
static const float Explained = 0.6; // of what differs in place, what may be left for it to have gone somewhere
static const float Overlap = 0.4;   // of the interface of both frames, what has to be in the same place for it to change there
groupshared float layerA[Side * Side], layerB[Side * Side];
groupshared float sums[64][Ways];
groupshared float shifted[2 * Small * Small];
groupshared float along[Ways];
groupshared uint compared, fromNext;
groupshared float2 ways[Ways];

// Texel i of the window, in the layers
uint Texel(uint i) { return (i / Window + Range) * Side + i % Window + Range; }
// and of every second one, as on a chessboard
uint Second(uint i) { const uint y = i / (Window / 2); return (y + Range) * Side + i % (Window / 2) * 2 + (y & 1) + Range; }

float Layer(Texture2D<float4> shown, Texture2D<float4> bare, float2 position)
{
	const float2 at = position / float2(size);
	const float3 s = shown.SampleLevel(linearClamp, at, 0).rgb;
	return Apart(s, bare.SampleLevel(linearClamp, at, 0).rgb) ? 1.0 + dot(saturate(s), float3(0.25, 0.5, 0.25)) : 0.0;
}

// How far the scene goes from the previous frame to the next at a place, in pixels, by the motion map
float2 Way(float2 at)
{
	at = clamp(at, 0.5, float2(size) - 0.5);
	const uint cell = MapAt(clamp(int2(floor(texel * at * float2(vectorSize) + cellOffset)), -1, vectorSize)), code = map.Load(cell << 2);
	float2 motion = Unpacked(code);
	if (int(code) >= int(Hole))
	{
		const uint2 more = map.Load2((2 * (MapPlane() + cell)) << 2);
		motion = code == Hole ? asfloat(more) : Unpacked(more.x);
	}
	return -(1.0 + toPrevious) * motion * toOutput;
}

[RootSignature("RootConstants(num32BitConstants=46, b0), " SRVS "DescriptorTable(SRV(t4)), UAV(u0), UAV(u1), UAV(u2), "
	"StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, "
	"addressW=TEXTURE_ADDRESS_CLAMP)")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	const uint2 cells = (size + 7) / 8;
	const uint4 around = (min(group.y * 2 + uint4(0, 0, 1, 1), cells.y - 1) * cells.x + min(group.x * 2 + uint4(0, 1, 0, 1), cells.x - 1)) << 2;
	uint i, k;

	// Most tiles. The same for all of the group: other tiles only add Stays, to their own cells
	[branch] if (!((mask.Load(around.x) | mask.Load(around.y) | mask.Load(around.z) | mask.Load(around.w)) & Changes) || check.Load(Wait))
		return;

	// The tile and 8 pixels around it, and as far as it may have gone on its own
	const float2 middle = float2(group.xy * 16 + 8), corner = middle - float(Window) + 1.0;

	for (i = index; i < Side * Side; i += 64)
	{
		const float2 at = corner + 2.0 * (float2(i % Side, i / Side) - float(Range));
		layerA[i] = Layer(shown0, bare0, at);
		layerB[i] = Layer(shown1, bare1, at);
	}
	GroupMemoryBarrierWithGroupSync();

	float a = 0, b = 0, common = 0;
	for (i = index; i < Window * Window; i += 64)
	{
		a += layerA[Texel(i)];
		b += layerB[Texel(i)];
		common += min(layerA[Texel(i)], layerB[Texel(i)]);
	}
	sums[index][0] = a;
	sums[index][1] = b;
	sums[index][2] = common;
	GroupMemoryBarrierWithGroupSync();

	if (index == 0)
	{
		a = 0, b = 0, common = 0;
		for (i = 0; i < 64; i++)
			a += sums[i][0], b += sums[i][1], common += sums[i][2];
		compared = common >= Overlap * (a + b - common) ? Window * Window / 2 : 0;
		// Of the frame that has more of it here: in the other one it's elsewhere, and nothing is found as well anywhere
		fromNext = b >= a;
	}
	GroupMemoryBarrierWithGroupSync();

	// A few pixels on its own, as interface that sways. Two threads for each way
	if (index < 2 * Small * Small)
	{
		const uint way = index / 2;
		const int from = (int(way / Small) - Range) * Side + int(way % Small) - Range;
		float cost = 0;
		for (i = index & 1; i < compared; i += 2)
			cost += abs(layerB[Second(i)] - layerA[Second(i) - from]);
		shifted[index] = cost;
	}

	// Or with the scene: by its motion here and next to it, since a name is over what it goes with, and by the optical flow
	if (index < Ways)
	{
		static const float2 Places[Ways] = { float2(0, 0), float2(0, 48), float2(0, -48), float2(48, 0), float2(-48, 0), float2(0, 0) };
		if (index < Ways - 1)
			ways[index] = Way(middle + Places[index]);
		else
		{
			const uint2 at = min(uint2(float2(flowSize - 1) / float2(flowOutput - 1) * middle), flowSize - 1);
			const uint2 v = flows.Load2((flowWidth * at.y + at.x) << 3);
			ways[index] = flowScale * float2(f16tof32(v.y) - f16tof32(v.x), f16tof32(v.y >> 16) - f16tof32(v.x >> 16));
		}
	}
	GroupMemoryBarrierWithGroupSync();

	float costs[Ways];
	[unroll] for (k = 0; k < Ways; k++)
		costs[k] = 0;
	for (i = index; i < compared; i += 64)
	{
		const uint cell = Second(i);
		const float2 at = corner + 2.0 * (float2(cell % Side, cell / Side) - float(Range));
		[unroll] for (k = 0; k < Ways; k++)
			costs[k] += fromNext ? abs(layerB[cell] - Layer(shown0, bare0, at - ways[k])) : abs(layerA[cell] - Layer(shown1, bare1, at + ways[k]));
	}
	[unroll] for (k = 0; k < Ways; k++)
		sums[index][k] = costs[k];
	GroupMemoryBarrierWithGroupSync();

	if (index < Ways)
	{
		float sum = 0;
		for (i = 0; i < 64; i++)
			sum += sums[i][index];
		along[index] = sum;
	}
	GroupMemoryBarrierWithGroupSync();

	if (index != 0 || !compared)
		return;

	const float still = shifted[Small * Small - 1] + shifted[Small * Small]; // the middle way's two
	float least = still;
	for (i = 0; i < Small * Small; i++)
		least = min(least, shifted[2 * i] + shifted[2 * i + 1]);
	for (i = 0; i < Ways; i++)
		least = min(least, along[i]);

	if (least >= Explained * still)
	{
		uint before;
		mask.InterlockedOr(around.x, Stays, before);
		mask.InterlockedOr(around.y, Stays, before);
		mask.InterlockedOr(around.z, Stays, before);
		mask.InterlockedOr(around.w, Stays, before);
	}
}
#else
[RootSignature("RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint2 cells = (size + 7) / 8;
	if (any(id.xy >= cells))
		return;

	uint found = 0;
	[branch] if (!check.Load(Wait))
		[unroll] for (int i = 0; i < 9; i++)
		{
			const int2 cell = clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, 0, int2(cells) - 1);
			found |= mask.Load((cell.y * cells.x + cell.x) << 2);
		}

	mask.Store((cells.x * (cells.y + id.y) + id.x) << 2, found);
}
#endif
