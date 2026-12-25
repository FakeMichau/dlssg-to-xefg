// Cleaner UI: where the two real frames have interface, once per pair of them, for SharpBlend.hlsl's CLEAN. A pixel has some
// where the shown frame isn't as in the game's image without interface (the HUD-less color), or where the alpha of an image
// the dll made itself says so (UiBare.hlsl, made). Four passes, by PASS:
// 0: a word for each cell of 8x8 pixels with the bits below, and how much of what moves has any
// 1: by that, whether the image is of use at all. One of another frame, or from before the game's last effects, isn't as the
//    shown frame wherever something moves, and all of that would be taken for interface
// 2: for 16x16 pixels with interface that isn't the same in both frames, whether it changes in its place, as a number does, or
//    goes somewhere, with the scene or on its own: then the network's blend moves it along
// 3: after the cells, the same with the bits of the cells around them, so that one read tells what is near a pixel. All 0
//    where the image isn't of use, and then the blend's second pass does nothing
// 4: in place of 2 for an image the dll made, whose alpha is exact: what isn't the same in both frames is as in the nearer
//    one, without a tile having to say so. A tile says what else it may be. It goes with the scene, or sways: the network
//    moves that along (Moves). Or it goes further on its own, as a compass that turns over a scene going another way: the
//    network loses that, and as in the nearer frame it would jump. Where it goes to is found here, and the blend's second
//    pass puts it where it is at the frame's time (Glides, the way in a third word per cell, a fourth has it for the cells
//    next to those too)
// 5: after 4, three times: the tiles of one thing would each say something else, and it would come apart. So each takes
//    what the surest of the tiles around it says
//
// That an image has to be checked, by how much of what moves differs, and that interface which changes in its place is best shown
// as it is in the nearer real frame, is from Valarck's fork

static const uint InPrevious = 1, InNext = 2, Changes = 4, Stays = 8, Glides = 16, Moves = 32;

RWByteAddressBuffer mask : register(u0);
RWByteAddressBuffer check : register(u1);

// check's words
static const uint Moving = 0, Differing = 4;  // cells of this pair where the scene moves, and of those the ones with interface
static const uint Wait = 8;                   // good pairs that are still needed for the image to be used again
static const uint Share = 12;                 // of what moves that differs, in %, of the last pair that told
static const uint Pairs = 16;                 // that told, since ever
static const uint Flashing = 20;              // cells of this pair that are much lighter or darker in the next frame, of the dll's own image

#define SRVS "DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), DescriptorTable(SRV(t2)), DescriptorTable(SRV(t3)), "

#if PASS == 0 || PASS == 2 || PASS == 4
Texture2D<float4> shown0 : register(t0); // previous and next
Texture2D<float4> shown1 : register(t1);
Texture2D<float4> bare0 : register(t2);
Texture2D<float4> bare1 : register(t3);

#include "UiApart.hlsli"

float Most(float3 v) { return max(max(v.x, v.y), v.z); }
#endif

#if PASS == 0
cbuffer Constants : register(b0) { uint2 size; uint made; };
#elif PASS == 1 || PASS == 3
cbuffer Constants : register(b0) { uint2 size; };
#endif

#if PASS == 0
groupshared uint found;
groupshared int lighter;

[RootSignature("RootConstants(num32BitConstants=3, b0), " SRVS "UAV(u0), UAV(u1)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	static const uint Moves = 64;

	if (index == 0)
		found = 0, lighter = 0;
	GroupMemoryBarrierWithGroupSync();

	const int3 p = int3(min(id.xy, size - 1), 0);
	const float4 shownA = shown0.Load(p), shownB = shown1.Load(p), bareA = bare0.Load(p), bareB = bare1.Load(p);
	const bool hasA = Covered(shownA, bareA, made), hasB = Covered(shownB, bareB, made);
	const float behind = Most(abs(bareB.rgb - bareA.rgb));
	uint here = (hasA ? InPrevious : 0) | (hasB ? InNext : 0) | (behind > 0.03 ? Moves : 0);

	// More than by the scene that may show through. Through the dll's own image none does, but at the interface's edge (an
	// alpha of 2/3), where the scene behind isn't known well enough to tell
	const bool edge = made && (abs(bareA.a - 2.0 / 3.0) < 0.17 || abs(bareB.a - 2.0 / 3.0) < 0.17);
	if (hasA != hasB || (hasA && !edge && Most(abs(shownB.rgb - shownA.rgb)) > (made ? 0.0 : behind) + 0.03))
		here |= Changes;
	if (here)
		InterlockedOr(found, here);
	// By how much the cell as a whole is: a scene that moves leaves that about the same
	if (made)
		InterlockedAdd(lighter, int(round(256.0 * dot(bareB.rgb - bareA.rgb, float3(0.25, 0.5, 0.25)))));
	GroupMemoryBarrierWithGroupSync();

	if (index != 0)
		return;

	const uint2 cells = (size + 7) / 8;
	const uint cell = group.y * cells.x + group.x;
	mask.Store(cell << 2, found & ~Moves);
	mask.Store((2 * cells.x * cells.y + cell) << 2, 0); // where its interface goes, pass 4's
	uint before;
	if (found & Moves)
	{
		check.InterlockedAdd(Moving, 1, before);
		if (found & (InPrevious | InNext))
			check.InterlockedAdd(Differing, 1, before);
	}
	if (abs(lighter) >= 64 * 64)
		check.InterlockedAdd(Flashing, 1, before);
}
#elif PASS == 1
[RootSignature("RootConstants(num32BitConstants=2, b0), UAV(u0), UAV(u1)")]
[numthreads(1, 1, 1)]
void main()
{
	const uint2 cells = (size + 7) / 8, counts = check.Load2(Moving);
	const uint flashing = check.Load(Flashing);
	check.Store2(Moving, uint2(0, 0));
	check.Store(Flashing, 0);

	// While hardly anything moves any image looks right, and does no harm
	if (counts.x * 16 < cells.x * cells.y)
		return;

	// A flash, or a cut: what the dll's own image has behind the interface is of before it. For this pair it isn't used
	const uint waited = check.Load(Wait), flash = flashing * 5 > cells.x * cells.y * 2;
	check.Store(Wait, counts.y * 5 > counts.x * 2 ? 60 : max(waited - min(waited, 1), flash));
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
#elif PASS == 4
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
	uint glides, flowWidth; // its second bit: what goes on its own is looked for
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
static const int Far = 16, All = Ways + Far; // ways it may have gone further on its own, and all there are to try at once
static const int Wide = 32, Spaced = 4;     // where to is looked for in Wide x Wide places, so many pixels apart
static const int Texels = Window * Window / 2;
static const float Explained = 0.6; // of what differs in place, what may be left for it to have gone somewhere
static const float Better = 0.8;    // and of what the network's ways leave, for it to have gone on its own
static const float Same = 0.02;     // texels that differ by less are the same
groupshared float layerA[Side * Side], layerB[Side * Side];
groupshared float sums[64][All];
groupshared float shifted[2 * Small * Small];
groupshared float along[All];
groupshared float2 ways[All];
groupshared uint fromNext, tries;
groupshared float gone;
groupshared float2 found;

// Texel i of the window, in the layers
uint Texel(uint i) { return (i / Window + Range) * Side + i % Window + Range; }
// and of every second one, as on a chessboard
uint Second(uint i) { const uint y = i / (Window / 2); return (y + Range) * Side + i % (Window / 2) * 2 + (y & 1) + Range; }

float Layer(Texture2D<float4> shown, Texture2D<float4> bare, float2 position)
{
	const float2 at = position / float2(size);
	return bare.SampleLevel(linearClamp, at, 0).a > 0.0 ? 1.0 + dot(saturate(shown.SampleLevel(linearClamp, at, 0).rgb), float3(0.25, 0.5, 0.25)) : 0.0;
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

// What is left of what differs in place when the other frame's interface is taken a way from here, for the first so many
// ways. Texels that are the same in both frames have gone nowhere: what is next to them isn't held against a way by them
void Left(uint index, float2 corner, uint count)
{
	float costs[All];
	uint i, k;
	for (k = 0; k < All; k++)
		costs[k] = 0;

	for (i = index; i < Texels; i += 64)
	{
		const uint cell = Second(i);
		if (abs(layerB[cell] - layerA[cell]) <= Same)
			continue;

		const float2 at = corner + 2.0 * (float2(cell % Side, cell / Side) - float(Range));
		for (k = 0; k < count; k++)
			costs[k] += fromNext ? abs(layerB[cell] - Layer(shown0, bare0, at - ways[k])) : abs(layerA[cell] - Layer(shown1, bare1, at + ways[k]));
	}

	for (k = 0; k < All; k++)
		sums[index][k] = costs[k];
}

[RootSignature("RootConstants(num32BitConstants=46, b0), " SRVS "DescriptorTable(SRV(t4)), UAV(u0), UAV(u1), UAV(u2), "
	"StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, "
	"addressW=TEXTURE_ADDRESS_CLAMP)")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	const int2 cells = int2((size + 7) / 8), tiles = (cells + 1) / 2;
	const uint4 around = (min(group.y * 2 + uint4(0, 0, 1, 1), cells.y - 1) * cells.x + min(group.x * 2 + uint4(0, 1, 0, 1), cells.x - 1)) << 2;
	// What the tile says, for pass 5: how it goes, and how sure that is. Nothing: it has nothing that differs
	const uint said = (4 * cells.x * cells.y + 2 * (tiles.x * group.y + group.x)) << 2;
	uint i, k;

	[branch] if (!((mask.Load(around.x) | mask.Load(around.y) | mask.Load(around.z) | mask.Load(around.w)) & Changes) || check.Load(Wait))
	{
		if (index == 0)
			mask.Store2(said, uint2(0, 0));
		return;
	}

	// The tile and 8 pixels around it, and as far as it may have gone by a few pixels
	const float2 middle = float2(group.xy * 16 + 8), corner = middle - float(Window) + 1.0;

	for (i = index; i < Side * Side; i += 64)
	{
		const float2 at = corner + 2.0 * (float2(i % Side, i / Side) - float(Range));
		layerA[i] = Layer(shown0, bare0, at);
		layerB[i] = Layer(shown1, bare1, at);
	}
	GroupMemoryBarrierWithGroupSync();

	// A few pixels, as interface that sways. Two threads for each way
	if (index < 2 * Small * Small)
	{
		const uint way = index / 2;
		const int from = (int(way / Small) - Range) * Side + int(way % Small) - Range;
		float cost = 0;
		for (i = index & 1; i < Texels; i += 2)
			if (abs(layerB[Second(i)] - layerA[Second(i)]) > Same)
				cost += abs(layerB[Second(i)] - layerA[Second(i) - from]);
		shifted[index] = cost;
	}

	// Further: where one frame has interface and the other none it has left, or come, and from the middle of the one to the
	// middle of the other is about its way. And which frame has more of it in the tile
	float moments[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
	for (i = index; i < Wide * Wide; i += 64)
	{
		const float2 from = float(Spaced) * (float2(i % Wide, i / Wide) - float(Wide / 2) + 0.5);
		const float inA = Layer(shown0, bare0, middle + from) > 0.0, inB = Layer(shown1, bare1, middle + from) > 0.0;
		const float lost = max(inA - inB, 0.0), new1 = max(inB - inA, 0.0);
		moments[0] += lost, moments[1] += lost * from.x, moments[2] += lost * from.y;
		moments[3] += new1, moments[4] += new1 * from.x, moments[5] += new1 * from.y;
	}
	for (i = index; i < Window * Window; i += 64)
	{
		moments[6] += layerA[Texel(i)];
		moments[7] += layerB[Texel(i)];
	}
	for (k = 0; k < 8; k++)
		sums[index][k] = moments[k];
	GroupMemoryBarrierWithGroupSync();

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

	if (index == Ways)
	{
		for (k = 0; k < 8; k++)
			moments[k] = 0;
		for (i = 0; i < 64; i++)
			for (k = 0; k < 8; k++)
				moments[k] += sums[i][k];

		// Of the frame that has more of it here: in the other one it's elsewhere
		fromNext = moments[7] >= moments[6];

		// As much left as came, enough of it to have a middle, and to another place. The tile that the middle of what left
		// is in sees most of it, and tries
		const float less = min(moments[0], moments[3]), more = max(moments[0], moments[3]);
		const bool told = less >= 4.0 && 3.0 * less >= more;
		const float2 left = told ? float2(moments[1], moments[2]) / moments[0] : 0.0;
		const float2 whole = told ? float2(moments[4], moments[5]) / moments[3] - left : 0.0;
		tries = (glides & 2) && told && dot(whole, whole) >= 16.0 && all(abs(left) <= 8.0) ? All : Ways;
		for (k = 0; k < Far; k++)
			ways[Ways + k] = whole * float(k + 1) / float(Far);
	}
	GroupMemoryBarrierWithGroupSync();

	Left(index, corner, tries);
	GroupMemoryBarrierWithGroupSync();

	if (index < All)
	{
		float sum = 0;
		for (i = 0; i < 64; i++)
			sum += sums[i][index];
		along[index] = sum;
	}
	GroupMemoryBarrierWithGroupSync();

	// What the scene's ways leave stays in along[], the ways are needed again
	float network = 0;
	if (index == 0)
	{
		network = along[0];
		for (i = 1; i < Ways; i++)
			network = min(network, along[i]);

		uint best = Ways;
		for (i = Ways; i < tries; i++)
			if (along[i] < along[best])
				best = i;

		gone = tries == All ? along[best] : -1.0;
		found = ways[best];
	}

	// Nearer to where it has gone, which is only about on the way from middle to middle: around the best of the ways tried, 4
	// pixels apart, then 2, then 1
	[unroll] for (uint round = 0; round < 3; round++)
	{
		GroupMemoryBarrierWithGroupSync();

		if (index < 8)
			ways[index] = found + float(4u >> round) * (float2((index + (index >= 4)) % 3, (index + (index >= 4)) / 3) - 1.0);
		GroupMemoryBarrierWithGroupSync();

		Left(index, corner, gone >= 0.0 ? 8 : 0);
		GroupMemoryBarrierWithGroupSync();

		if (index < 8)
		{
			float sum = 0;
			for (i = 0; i < 64; i++)
				sum += sums[i][index];
			along[index] = sum;
		}
		GroupMemoryBarrierWithGroupSync();

		if (index == 0 && gone >= 0.0)
			for (k = 0; k < 8; k++)
				if (along[k] < gone)
					gone = along[k], found = ways[k];
	}

	if (index != 0)
		return;

	const float still = shifted[Small * Small - 1] + shifted[Small * Small]; // the middle way's two
	for (i = 0; i < Small * Small; i++)
		network = min(network, shifted[2 * i] + shifted[2 * i + 1]);

	// On its own, where that fits and better than what the network would move it by. Or the network moves it. Or neither
	// fits: then it changes in its place. Each the surer the more of it the tile sees, and the less is left
	uint code = Stays;
	float sure = 0.5 * network;
	if (gone >= 0.0 && gone < Explained * still && gone < Better * network)
	{
		const float2 way = clamp(found, -255.0, 255.0);
		code = 0x80000000 | (uint(int(round(way.x * 8.0))) & 0xFFF) | ((uint(int(round(way.y * 8.0))) & 0xFFF) << 12);
		sure = 1.5 * (still - gone);
	}
	else if (network < Explained * still)
	{
		code = Moves;
		sure = still - network;
	}

	mask.Store2(said, uint2(code, asuint(max(sure, 1e-6))));
}
#elif PASS == 5
// What the tiles said, from each to the ones next to it, turn times: all of a thing goes the way its surest tile says. In
// the last turn the cells get it
cbuffer Constants : register(b0) { uint2 size; uint turn, last; };

[RootSignature("RootConstants(num32BitConstants=4, b0), UAV(u0), UAV(u1)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const int2 cells = int2((size + 7) / 8), tiles = (cells + 1) / 2;
	if (any(int2(id.xy) >= tiles))
		return;

	const uint from = (4 + (turn & 1)) * cells.x * cells.y, to = (5 - (turn & 1)) * cells.x * cells.y;
	uint2 said = mask.Load2((from + 2 * (tiles.x * id.y + id.x)) << 2);

	[branch] if (said.y)
		[unroll] for (int i = 0; i < 9; i++)
		{
			const int2 tile = clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, 0, tiles - 1);
			const uint2 theirs = mask.Load2((from + 2 * (tiles.x * tile.y + tile.x)) << 2);
			if (asfloat(theirs.y) > asfloat(said.y))
				said = theirs;
		}

	mask.Store2((to + 2 * (tiles.x * id.y + id.x)) << 2, said);

	[branch] if (last && said.y && said.x != Stays)
	{
		// What goes on its own is in every place on its way, to the tile or from it, and a cell further: its inside may be
		// all one color, and have no tile to say so
		const bool moves = said.x == Moves;
		const float2 way = moves ? 0.0 : float2(int2(uint2(said.x << 20, said.x << 8)) >> 20) / 8.0;
		const int steps = int(ceil(length(way) / 8.0)), wide = moves ? 2 : 4;

		for (int step = -steps; step <= steps; step++)
		{
			const int2 first = int2(floor((float2(id.xy * 16 + 8) + way * (float(step) / float(max(steps, 1)))) / 8.0 + 0.5)) - wide / 2;

			for (int k = 0; k < wide * wide; k++)
			{
				const int2 cell = first + int2(k % wide, k / wide);
				if (any(cell < 0) || any(cell >= cells))
					continue;

				uint before;
				mask.InterlockedOr((cells.x * cell.y + cell.x) << 2, moves ? Moves : Glides, before);
				if (!moves)
					mask.InterlockedCompareExchange((cells.x * (2 * cells.y + cell.y) + cell.x) << 2, 0, said.x, before);
			}
		}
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

	// And where a cell's interface goes is where the next cell's does
	uint found = 0, way = 0;
	[branch] if (!check.Load(Wait))
	{
		way = mask.Load((cells.x * (2 * cells.y + id.y) + id.x) << 2);
		[unroll] for (int i = 0; i < 9; i++)
		{
			const int2 cell = clamp(int2(id.xy) + int2(i % 3, i / 3) - 1, 0, int2(cells) - 1);
			found |= mask.Load((cell.y * cells.x + cell.x) << 2);
			if (!way)
				way = mask.Load((cells.x * (2 * cells.y + cell.y) + cell.x) << 2);
		}
	}

	mask.Store((cells.x * (cells.y + id.y) + id.x) << 2, found);
	mask.Store((cells.x * (3 * cells.y + id.y) + id.x) << 2, way);
}
#endif
