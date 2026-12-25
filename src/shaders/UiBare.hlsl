// Cleaner UI in games that give no image without interface (the HUD-less color): this makes one, once per real frame, from
// what many engines leave in the back buffer's alpha and from the game's motion vectors.
//
// Where the interface is: the alpha says how much of a pixel it covers. Unreal Engine's is 0 where there's none, Crimson
// Desert's a half, and both are 1 under all of it. base is the alpha most of the frame has, FrameGenerator finds it by
// COUNT's numbers.
//
// What is behind it: what the image of the frame before has at the place the pixel's motion vector points to. The scene
// goes on behind the interface, so what is under it now was beside it before, or under it with something from even earlier.
// Where that place is off the screen, or there's no frame before, the image gets what the frame shows next to the
// interface instead. That is a guess, and still better for a warp to find there than the interface itself.
//
// Not all the alpha covers is interface. Crimson Desert's also holds the scene's own, at the render size in the top left
// of the frame, and a name over a character goes along with the scene. So a cell of 8x8 pixels tells, whenever the scene
// moves behind it, whether what is covered in it stays in its place or goes where the motion vectors say, and scores keeps
// that from frame to frame. A cell isn't believed next to one whose cover went, and is believed near ones whose cover
// stayed: what moves on its own, as a compass does, has nothing to tell by, and counts when it's with the rest of the
// interface. How near: Reach cells in the top left of the frame, as far as the size the game renders at, which is where
// the scene's alpha is, and what is dark or sways in the wind there tells nothing either. Far cells in the rest of the
// frame, if no cover went anywhere near. Not any distance: a marker in the middle of the scene, far from the rest, is
// large enough for the network to move it well, and has the scene in its gaps.
//
// A cell reads what the others were in the frame before, which no cell writes now: the same frames give the same image.
//
// Only what is all but opaque counts, with the pixels on its edge. Under a panel that lets the scene through the image would
// have to be exact to take the panel off, and it isn't: those stay the network's.
//
// The image's alpha: 0 where it is the shown frame, 1 where it's what was behind the interface, Guessed where that is a
// guess, Edge at the interface's edge, which lets some of the scene through.
//
// COUNT 1: the alphas of every fourth pixel per axis, counted by their 8 bits

static const float Guessed = 1.0 / 3.0, Edge = 2.0 / 3.0; // codes of two bits too

Texture2D<float4> shown : register(t0);

float Most(float3 v) { return max(max(v.x, v.y), v.z); }

#if COUNT
cbuffer Constants : register(b0) { uint2 size; };

RWByteAddressBuffer counts : register(u1);

[RootSignature("RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0)), UAV(u1)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const uint2 p = id.xy * 4 + 2;
	if (any(p >= size))
		return;

	// saturate is also what turns NaN into 0
	uint before;
	counts.InterlockedAdd(uint(saturate(shown.Load(int3(p, 0)).a) * 255.0 + 0.5) << 2, 1, before);
}
#else
cbuffer Constants : register(b0)
{
	uint2 size;         // of the frames
	uint2 vectorBase;   // the motion vectors' region in their texture
	uint2 vectorSize;
	float2 vectorScale; // a vector in pixels of the frames, from a pixel to where it was in the frame before
	uint2 rendered;     // the size the game renders the scene at
	float base;         // the alpha of a pixel without interface
	uint history;       // there is a frame before, with an image made here
	uint frame;         // counts the images, from 1
};

Texture2D<float4> before : register(t1);     // the frame before
Texture2D<float4> bareBefore : register(t2); // and its image
Texture2D<float2> vectors : register(t3);
RWTexture2D<float4> bare : register(u0);
// A word per cell: below 0 what it covers went with the scene, above it stayed. Twice, this frame's and the one before's by
// turns
RWByteAddressBuffer scores : register(u1);
SamplerState linearClamp : register(s0);

static const float Opaque = 0.8;  // of a pixel covered: the 3 of two bits, not their 2
static const float Moving = 4.0;  // pixels a frame, from where on a cell tells whether it goes with the scene
static const int Step = 4, Steps = 24; // how far a guess looks for the scene, in pixels and times that
static const int Stayed = 2;      // the score of a cell whose cover is interface for sure
static const int Went = -2;       // and of one whose cover goes with the scene: twice in a row, interface that moves on
                                  // its own may go about the scene's way for a frame
static const int Reach = 5;       // how many cells from one of those a cell is believed
static const int Far = 24;        // and how many outside of what the game renders the scene in

groupshared uint covers, told, stills, moveds;
groupshared bool believed;

// How much of a pixel the interface covers, by its alpha. Half a code of 8 bits isn't any
float Cover(float alpha)
{
	return alpha > base + 0.002 ? saturate((alpha - base) / (1.0 - base)) : 0.0;
}

bool Finite(float2 v) { return all((asuint(v) & 0x7F800000) != 0x7F800000); }

// What the frame shows next to the interface a pixel is in: the nearest along a way, a step further in to be off its edge.
// Through a panel that only dims it the scene is still about what it is
bool Beside(int2 p, float2 way, out float3 color)
{
	color = 0;

	for (int k = 1; k <= Steps; k++)
	{
		const int2 at = p + int2(round(way * float(k * Step)));
		if (any(at < 0) || any(at >= int2(size)))
			return false;

		if (Cover(shown.Load(int3(at, 0)).a) <= Opaque)
		{
			const int2 further = clamp(p + int2(round(way * float((k + 1) * Step))), 0, int2(size) - 1);
			const float4 inner = shown.Load(int3(further, 0));
			color = Cover(inner.a) <= Opaque ? inner.rgb : shown.Load(int3(at, 0)).rgb;
			return true;
		}
	}

	return false;
}

[RootSignature("RootConstants(num32BitConstants=13, b0), DescriptorTable(SRV(t0, numDescriptors=4), UAV(u0)), UAV(u1), "
	"StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, addressV=TEXTURE_ADDRESS_CLAMP, "
	"addressW=TEXTURE_ADDRESS_CLAMP)")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	if (index == 0)
		covers = 0, told = 0, stills = 0, moveds = 0;
	GroupMemoryBarrierWithGroupSync();

	const int2 p = int2(min(id.xy, size - 1));
	const float4 here = shown.Load(int3(p, 0));
	const float cover = Cover(here.a);
	bool covered = cover > Opaque;
	float2 motion = 0;
	bool known = false;

	[branch] if (cover > 0.0)
	{
		// The edge of something opaque is interface too, what only dims the scene isn't
		if (!covered)
			[unroll] for (int i = 0; i < 9; i++)
				covered = covered || Cover(shown.Load(int3(clamp(p + int2(i % 3, i / 3) - 1, 0, int2(size) - 1), 0)).a) > Opaque;

		if (covered)
			InterlockedAdd(covers, 1);

		motion = vectors.Load(int3(vectorBase + min(uint2((float2(p) + 0.5) * float2(vectorSize) / float2(size)), vectorSize - 1), 0));
		known = history && Finite(motion);
		motion = known ? motion * vectorScale : 0.0;
		const float2 from = float2(p) + 0.5 + motion;
		known = known && all(from >= 0.5) && all(from <= float2(size) - 0.5);

		// Whether what is covered stays, as interface does, or goes with the scene
		[branch] if (known && cover > Opaque && dot(motion, motion) >= Moving * Moving)
		{
			const float still = Most(abs(here.rgb - before.Load(int3(p, 0)).rgb));
			const float moved = Most(abs(here.rgb - before.SampleLevel(linearClamp, from / float2(size), 0).rgb));
			InterlockedAdd(told, 1);
			InterlockedAdd(stills, uint(still * 1024.0));
			InterlockedAdd(moveds, uint(moved * 1024.0));
		}
	}
	GroupMemoryBarrierWithGroupSync();

	if (index == 0)
	{
		const int2 cells = int2((size + 7) / 8);
		const uint count = uint(cells.x * cells.y), now = (frame & 1) * count, then = count - now;
		const uint cell = uint(cells.x * group.y + group.x);
		int score = int(scores.Load((then + cell) << 2));

		if (told >= 4)
		{
			if (10 * moveds < 7 * stills && stills > told * 20)
				score = max(score - 1, -6);
			else if (2 * stills < moveds && moveds > told * 20)
				score = min(score + 1, 6);
		}
		// What is gone leaves nothing to tell by
		else if (!covers)
			score -= sign(score);

		scores.Store((now + cell) << 2, uint(score));

		// At the edge of a place that goes with the scene too little may tell, and in a dark one nothing does
		bool none = true, noneNear = true, some = false;
		[branch] if (covers)
			for (int y = -Reach; y <= Reach; y++)
				for (int x = -Reach; x <= Reach; x++)
				{
					const int2 other = clamp(int2(group.xy) + int2(x, y), 0, cells - 1);
					const int theirs = all(other == int2(group.xy)) ? score : int(scores.Load((then + uint(cells.x * other.y + other.x)) << 2));
					none = none && (theirs > Went || abs(x) > 1 || abs(y) > 1);
					noneNear = noneNear && theirs > Went;
					some = some || theirs >= Stayed;
				}

		// A game that renders at the frames' size has no rest of the frame. Every other cell: interface whose cover stayed
		// is more than one
		[branch] if (covers && none && noneNear && !some && any(group.xy * 8 >= rendered + 8))
			for (int y = -Far; y <= Far; y += 2)
				for (int x = -Far; x <= Far; x += 2)
				{
					const int2 other = clamp(int2(group.xy) + int2(x, y), 0, cells - 1);
					some = some || int(scores.Load((then + uint(cells.x * other.y + other.x)) << 2)) >= Stayed;
				}
		// There a thing is the network's whole, if some of its cover went: it moves that well, and half of it believed is
		// worse than none
		believed = covers && (all(group.xy * 8 < rendered + 8) ? none : noneNear) && some;
	}
	GroupMemoryBarrierWithGroupSync();

	if (any(id.xy >= size))
		return;

	float4 result = float4(here.rgb, 0.0);

	[branch] if (covered && believed)
	{
		[branch] if (known)
		{
			const float2 at = (float2(p) + 0.5 + motion) / float2(size);
			const float3 was = bareBefore.SampleLevel(linearClamp, at, 0).rgb;
			const bool guessed = any(abs(bareBefore.GatherAlpha(linearClamp, at) - Guessed) < 0.17);

			result = float4(was, cover <= Opaque ? Edge : guessed ? Guessed : 1.0);
		}
		else
		{
			// Where the scene goes to: what is there was here, more or less
			const float far = length(motion);
			const float2 way = far >= 1.0 ? -motion / far : float2(1.0, 0.0);
			// With no scene in reach it's still interface, and what is behind it the pixel itself: no worse than without this
			float3 beside;
			const bool found = cover > Opaque && (Beside(p, way, beside) || Beside(p, -way, beside));
			result = float4(found ? beside : here.rgb, cover <= Opaque ? Edge : Guessed);
		}
	}

	bare[p] = result;
}
#endif
