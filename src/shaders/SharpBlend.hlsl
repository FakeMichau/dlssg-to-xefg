// XeFG's last pass (its 6032 byte shader) with the detail of moving textures kept: "Sharper motion" in the tab.
//
// XeFG's generated frame is a per pixel blend, with weights from its network, of the two real frames warped along its
// optical flow, the same two warped along the game's motion vectors, and the two as they are. Textures in motion lose
// detail there for three reasons:
// - each warp is one bilinear sample, which at half a pixel removes the finest detail altogether;
// - with motion vectors smaller than the output XeFG takes the vector of a diagonal neighbour where that is nearer to
//   the camera. On a road seen from a car that is every pixel, and in perspective the neighbour's motion is another
//   one: the two frames are moved apart by a good part of a pixel and then averaged;
// - on fine noise like asphalt the optical flow is more than a pixel off, and the network still gives it a share.
//
// Here the two warps along the motion vectors are sampled again, with Catmull-Rom's sharpness and the vector of the
// pixel that really lands here. Where they fit each other better than the other pairs do, and show the same picture but
// for the detail, they take over the others' shares. The network's weights and flows stay what they are.
//
// It runs in place of XeFG's pass and has to stay cheap:
// - a thread is a 2x2 quad, with one vector, one comparison and one read of the features (which are half size);
// - Catmull-Rom is a bilinear sample b plus f(1 - f) times what it differs from the mean of its neighbours a pixel to
//   each side, per axis. With one vector the quad's pixels share those: 12 samples instead of 20. They are also what
//   the two frames are compared by;
// - what the network gives no share isn't read, and quads that don't move, or have something next to them that moves
//   differently, are blended from XeFG's own warps: its choice of vectors is made for edges.
//
// HALF 1: colors in 16-bit floats, cheaper

#if HALF
#define real half
#define real2 half2
#define real3 half3
#else
#define real float
#define real2 float2
#define real3 float3
#endif

cbuffer Constants : register(b0)
{
	uint2 size; // of the output
	int2 outBase;
	int2 previousBase, nextBase; // the two real frames in their textures
	int2 previousSize, nextSize;
	float2 previousTexel, nextTexel; // 1 / their textures' sizes
	int2 vectorSize, vectorBase;
	uint splatWidth, splatHeight;
	float2 vectorScale; // the game's vectors to splat cells, for the way from the generated frame to the next
	float2 cellSize;    // of the splat, in output pixels
	float2 cellOffset;
	float toPrevious;   // the way to the previous frame / the way to the next
	uint sameSize;      // the motion vectors have the output's size
	int2 backBase, uiBase;
	int2 hudlessBase;
	uint uiMode;
	uint separate;      // next along the vectors is in warped3 (10-bit outputs), not in the others' alphas
};

SamplerState linearClamp : register(s0);
Texture2D<float4> previous : register(t0);
Texture2D<float4> next : register(t1);
Texture2D<float2> vectors : register(t2);
Texture2D<float> dither : register(t3);
ByteAddressBuffer splat : register(t4); // XeFG's: the vector that lands on a cell, x of all cells and then y, 0: none
Texture2D<uint4> features : register(t5);
Texture2D<float4> warped0 : register(t6);     // previous along the flow, alpha: red of next along the vectors
Texture2D<float4> warped1 : register(t7);     // next along the flow, alpha: green
Texture2D<float4> warped2 : register(t8);     // previous along the vectors, alpha: blue
StructuredBuffer<uint4> weights : register(t9);
StructuredBuffer<float4> scales : register(t10);
StructuredBuffer<float4> biases : register(t11);
Texture2D<float4> hudless : register(t12);
Texture2D<float4> ui : register(t13);
Texture2D<float4> back : register(t14);
Texture2D<float4> warped3 : register(t15);
RWTexture2D<float4> output : register(u0);

#define TABLE(r) "DescriptorTable(SRV(" #r ")), "
#define RS "RootConstants(num32BitConstants=38, b0), " TABLE(t0) TABLE(t1) TABLE(t2) TABLE(t3) TABLE(t4) TABLE(t5) \
	TABLE(t6) TABLE(t7) TABLE(t8) TABLE(t9) TABLE(t10) TABLE(t11) TABLE(t12) TABLE(t13) TABLE(t14) TABLE(t15) \
	"DescriptorTable(UAV(u0)), StaticSampler(s0, filter=FILTER_MIN_MAG_MIP_LINEAR, addressU=TEXTURE_ADDRESS_CLAMP, " \
	"addressV=TEXTURE_ADDRESS_CLAMP, addressW=TEXTURE_ADDRESS_CLAMP)"

// The blend's weights, in the order of XeFG's: previous among the vectors' warps, the vectors' among all warps, previous
// among the flow's, previous among the unwarped, the warps among everything
enum { VectorsPrevious, Vectors, FlowPrevious, StillPrevious, Warps, Shares };

static const float Sharpness = 1.5;        // times f(1 - f), 1 is Catmull-Rom
static const float Still = 0.25;           // output pixels between the real frames up to which nothing moves
static const real Used = 0.95;             // a share from which on the rest isn't read
static const float Noise = 12.0 / 65025.0; // squared difference of two pixels that are the same
static const float Coarse = 16.0 / 255.0;  // difference of two pairs' means up to which only their detail differs
static const float3 Luma = float3(0.299, 0.587, 0.114);

// How far the motion of a cell next to one that moves like this can be from it on the same surface, in output pixels. A
// road in perspective changes by about half a pixel from cell to cell, whatever the resolution
float Alike(float2 motion) { return min(0.5 + 0.08 * length(motion), 1.5); }

float2 Cell(uint x, uint y) { return float2(f16tof32(x), f16tof32(y)); }

// The quad's motion to the next frame in splat cells. edge: something that moves differently is next to it, or nothing
// lands here
float2 Motion(int2 corner, out bool edge)
{
	const float2 texel = 1.0 / float2(size), middle = float2(corner) + 1.0;
	const float2 position = middle * texel * float2(vectorSize) + cellOffset;
	const int2 cell = clamp(int2(floor(position)), 0, vectorSize - 1);
	const uint plane = splatWidth * splatHeight;
	uint x, y;

	[branch] if (sameSize)
	{
		const uint at = splatWidth * corner.y + corner.x;
		const uint4 xs = uint4(splat.Load2(at << 2), splat.Load2((at + splatWidth) << 2));
		const uint4 ys = uint4(splat.Load2((at + plane) << 2), splat.Load2((at + plane + splatWidth) << 2));
		const float4 dx = f16tof32(xs) - f16tof32(xs.x), dy = f16tof32(ys) - f16tof32(ys.x);
		const float limit = Alike(Cell(xs.x, ys.x) * cellSize);
		edge = any(dx * dx + dy * dy > limit * limit) || any(xs == 0);
		x = xs.x;
		y = ys.x;
	}
	else
	{
		const uint at = splatWidth * cell.y + cell.x;
		x = splat.Load(at << 2);
		y = splat.Load((at + plane) << 2);
		// The cells XeFG picks from
		const uint4 around = splatWidth * uint4(max(cell.yy - 1, 0), min(cell.yy + 1, vectorSize.yy - 1)) +
			uint4(max(cell.x - 1, 0), min(cell.x + 1, vectorSize.x - 1), max(cell.x - 1, 0), min(cell.x + 1, vectorSize.x - 1));
		const uint4 xs = uint4(splat.Load(around.x << 2), splat.Load(around.y << 2), splat.Load(around.z << 2),
			splat.Load(around.w << 2));
		const uint4 ys = uint4(splat.Load((around.x + plane) << 2), splat.Load((around.y + plane) << 2),
			splat.Load((around.z + plane) << 2), splat.Load((around.w + plane) << 2));
		const float4 dx = (f16tof32(xs) - f16tof32(x)) * cellSize.x, dy = (f16tof32(ys) - f16tof32(y)) * cellSize.y;
		const float limit = Alike(Cell(x, y) * cellSize);
		edge = x == 0 || any(xs == 0) || any(dx * dx + dy * dy > limit * limit);
	}

	float2 motion = Cell(x, y);
	bool hole = x == 0;

	if (!hole)
	{
		// Towards the frame's border XeFG goes from the splat to the cell's own vector, dithered
		const float2 landing = abs((middle - cellSize * motion) * 2.0 * texel - 1.0);
		const float border = max(landing.x, landing.y);

		[branch] if (border > 0.9)
		{
			const float2 here = abs(middle * 2.0 * texel - 1.0);
			const float fade = saturate((max(here.x, here.y) - 0.8) * 5.0 + 0.25) * 0.099;
			hole = 1.0 - saturate((border - 0.9 - fade) / (0.1 - fade)) < dither.Load(int3(corner & 30, 0));
		}
	}

	if (hole)
		motion = vectors.Load(int3(vectorBase + cell, 0)) * vectorScale;

	// The splat's vector is that of a pixel that lands near here. The one that lands exactly here started at
	// position - motion: the vectors there, of the texels that move about the same, so nothing comes from across an edge
	uint2 texels;
	vectors.GetDimensions(texels.x, texels.y);
	const float2 start = position - motion - 0.5, f = frac(start);
	const float2 at = (clamp(floor(start), 0.0, float2(vectorSize - 2)) + float2(vectorBase) + 1.0) / float2(texels);
	const float4 x4 = vectors.GatherRed(linearClamp, at) * vectorScale.x;
	const float4 y4 = vectors.GatherGreen(linearClamp, at) * vectorScale.y;
	const float4 dx = (x4 - motion.x) * cellSize.x, dy = (y4 - motion.y) * cellSize.y;
	const float limit = Alike(motion * cellSize);
	const float4 share = float4(1 - f.x, f.x, f.x, 1 - f.x) * float4(f.y, f.y, 1 - f.y, 1 - f.y) *
		(dx * dx + dy * dy < limit * limit);
	const float total = dot(share, 1.0);

	edge = edge || total < 0.999;
	return total > 0.05 ? float2(dot(x4, share), dot(y4, share)) / total : motion;
}

// The samples of a moved quad and the ones next to it: 4x4 without the corners
struct Quad
{
	real3 samples[4][4];
	real2 sharpen;
};

bool Corner(uint x, uint y) { return (x == 0 || x == 3) && (y == 0 || y == 3); }

Quad Warp(Texture2D<float4> frame, float2 position, int2 base, int2 extent, float2 texel)
{
	const float2 low = (float2(base) + 0.5001) * texel, high = (float2(base + extent) - 0.5001) * texel;
	const float2 uv = position * texel, f = frac(position - 0.5);
	const float4 x = clamp(uv.x + float4(-1, 0, 1, 2) * texel.x, low.x, high.x);
	const float4 y = clamp(uv.y + float4(-1, 0, 1, 2) * texel.y, low.y, high.y);

	Quad quad;
	quad.sharpen = real2(Sharpness * f * (1.0 - f));

	[unroll] for (uint j = 0; j < 4; j++)
		[unroll] for (uint i = 0; i < 4; i++)
			quad.samples[j][i] = Corner(i, j) ? real3(0, 0, 0)
				: real3(frame.SampleLevel(linearClamp, float2(x[i], y[j]), 0).rgb);

	return quad;
}

// Pixel (x, y) of the quad, sharpened as far as its neighbours' range and a quarter more. mean: with its neighbours
real3 Sharp(Quad quad, uint x, uint y, out real3 mean)
{
	const real3 c = quad.samples[y + 1][x + 1];
	const real3 l = quad.samples[y + 1][x], r = quad.samples[y + 1][x + 2];
	const real3 u = quad.samples[y][x + 1], d = quad.samples[y + 2][x + 1];
	const real3 row = l + r, column = u + d;
	const real3 low = min(c, min(min(l, r), min(u, d))), high = max(c, max(max(l, r), max(u, d)));
	const real3 margin = real(0.25) * (high - low);

	mean = (c + row + column) * real(0.2);
	return clamp(c + quad.sharpen.x * (c - real(0.5) * row) + quad.sharpen.y * (c - real(0.5) * column), low - margin,
		high + margin);
}

float Smooth(float x) { x = saturate(x); return x * x * (3.0 - 2.0 * x); }

// XeFG's UI modes
float3 WithUi(float3 color, int2 p)
{
	if (uiMode == 2)
		return lerp(color, back.Load(int3(p + backBase, 0)).rgb, Smooth(ui.Load(int3(p + uiBase, 0)).a * 10.0));

	if (uiMode == 3)
	{
		const float4 over = ui.Load(int3(p + uiBase, 0));
		return color * (1.0 - over.a) + over.rgb;
	}

	if (uiMode == 4 || uiMode == 5)
	{
		float3 scene = hudless.Load(int3(p + hudlessBase, 0)).rgb;
		const float3 shown = back.Load(int3(p + backBase, 0)).rgb;

		if (uiMode == 5)
		{
			const float4 over = ui.Load(int3(p + uiBase, 0));
			scene = scene * (1.0 - over.a) + over.rgb;
			color = color * (1.0 - over.a) + over.rgb;
		}

		return shown + (1.0 - Smooth(length(scene - shown) * 20.0)) * (color - scene);
	}

	return color;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	const int2 corner = id.xy * 2;

	if (any(uint2(corner) >= size))
		return;

	bool edge;
	const float2 motion = Motion(corner, edge) * cellSize;
	// Whether to warp again
	const bool moves = dot(motion, motion) * (1.0 + toPrevious) * (1.0 + toPrevious) > Still * Still && !edge;

	// The network's last layer
	const uint4 feature = features.Load(int3(id.xy, 0));
	real w[4][Shares];
	uint i, k;

	[unroll] for (i = 0; i < 4; i++)
		[unroll] for (k = 0; k < Shares; k++)
		{
			const uint4 g = weights[i + 4 * k];
			const int sum = dot4add_i8packed(feature.w, g.w, dot4add_i8packed(feature.z, g.z,
				dot4add_i8packed(feature.y, g.y, dot4add_i8packed(feature.x, g.x, 0))));
			w[i][k] = real(1.0 / (1.0 + exp(-(float(sum) * scales[k][i] + biases[k][i]))));
		}

	const bool flowUsed = !moves ||
		min(min(w[0][Vectors], w[1][Vectors]), min(w[2][Vectors], w[3][Vectors])) < Used;
	const bool stillUsed = !moves || min(min(w[0][Warps], w[1][Warps]), min(w[2][Warps], w[3][Warps])) < Used;

	// Previous (0) and next (1) along the flow, along the vectors and as they are
	real3 flow0[4], flow1[4], moved0[4], moved1[4], still0[4], still1[4], detail[4];

	[unroll] for (i = 0; i < 4; i++)
		flow0[i] = flow1[i] = moved0[i] = moved1[i] = still0[i] = still1[i] = detail[i] = real3(0, 0, 0);

	[branch] if (flowUsed)
	{
		[unroll] for (i = 0; i < 4; i++)
		{
			const int3 p = int3(corner + int2(i & 1, i >> 1), 0);
			const float4 a = warped0.Load(p), b = warped1.Load(p);
			flow0[i] = real3(a.rgb);
			flow1[i] = real3(b.rgb);
			moved1[i] = real3(a.a, b.a, 0);
		}
	}

	[branch] if (stillUsed)
	{
		[unroll] for (i = 0; i < 4; i++)
		{
			const int2 p = corner + int2(i & 1, i >> 1);
			still0[i] = real3(previous.Load(int3(p + previousBase, 0)).rgb);
			still1[i] = real3(next.Load(int3(p + nextBase, 0)).rgb);
		}
	}

	// What goes from the flow's warps to the vectors', and from the unwarped frames to the warps
	float toVectors = 0, toWarps = 0;
	// The share of previous in the detail, and how far it counts
	float sharper = 0, alike = 0;

	[branch] if (!moves)
	{
		[unroll] for (i = 0; i < 4; i++)
		{
			const int3 p = int3(corner + int2(i & 1, i >> 1), 0);
			const float4 c = warped2.Load(p);
			moved0[i] = real3(c.rgb);
			moved1[i].b = real(c.a);
			if (separate)
				moved1[i] = real3(warped3.Load(p).rgb);
		}
	}
	else
	{
		const Quad quad0 = Warp(previous, float2(corner + previousBase) + 0.5 + motion * toPrevious, previousBase,
			previousSize, previousTexel);
		const Quad quad1 = Warp(next, float2(corner + nextBase) + 0.5 - motion, nextBase, nextSize, nextTexel);
		float flowError = 0, stillError = 0, movedError = 0;
		float3 flowMean = 0, movedMean = 0;

		[unroll] for (i = 0; i < 4; i++)
		{
			real3 mean0, mean1;
			moved0[i] = Sharp(quad0, i & 1, i >> 1, mean0);
			moved1[i] = Sharp(quad1, i & 1, i >> 1, mean1);
			detail[i] = (moved0[i] - mean0) - (moved1[i] - mean1);

			const real3 flowDifference = flow0[i] - flow1[i], stillDifference = still0[i] - still1[i];
			flowError += dot(flowDifference, flowDifference) / 4.0;
			stillError += dot(stillDifference, stillDifference) / 4.0;
			flowMean += lerp(flow1[i], flow0[i], w[i][FlowPrevious]) / 4.0;
			movedMean += lerp(mean1, mean0, w[i][VectorsPrevious]) / 4.0;
		}

		// In 32 bits, the sums of squares are small
		float sum0 = 0, sum1 = 0, square0 = 0, square1 = 0, product = 0;

		[unroll] for (i = 0; i < 4; i++)
			[unroll] for (k = 0; k < 4; k++)
				if (!Corner(k, i))
				{
					const real3 difference = quad0.samples[i][k] - quad1.samples[i][k];
					const real luma0 = dot(quad0.samples[i][k], real3(Luma)), luma1 = dot(quad1.samples[i][k], real3(Luma));
					movedError += dot(difference, difference) / 12.0;
					sum0 += luma0;
					sum1 += luma1;
					square0 += luma0 * luma0;
					square1 += luma1 * luma1;
					product += luma0 * luma1;
				}

		// The vectors' pair fits better, and shows the same but for the detail
		const float3 apart = flowMean - movedMean;
		toVectors = !flowUsed ? 1.0 : smoothstep(1.0, 1.6, (flowError + Noise) / (movedError + Noise)) *
			(1.0 - smoothstep(Coarse * Coarse, 4.0 * Coarse * Coarse, dot(apart, apart) / 3.0));
		toWarps = !stillUsed ? 1.0 : smoothstep(1.0, 1.6, (stillError + Noise) / (movedError + Noise));

		// Detail comes from the frame that has more of it, where both have the same: a surface that comes closer is
		// sharper in the next one
		const float variance0 = max(square0 - sum0 * sum0 / 12.0, 0.0), variance1 = max(square1 - sum1 * sum1 / 12.0, 0.0);
		sharper = variance0 * variance0 / (variance0 * variance0 + variance1 * variance1 + 1e-10);
		alike = smoothstep(0.4, 0.7, (product - sum0 * sum1 / 12.0) / sqrt(variance0 * variance1 + 1e-9));
	}

	[unroll] for (i = 0; i < 4; i++)
	{
		const int2 p = corner + int2(i & 1, i >> 1);

		if (any(uint2(p) >= size))
			continue;

		// Not against the network where it wants one of the two: the other has something in it that isn't there, like a
		// HUD that moved along with the scene
		const float undecided = saturate(4.0 * min(w[i][VectorsPrevious], 1.0 - w[i][VectorsPrevious]));
		const float3 moved = lerp(moved1[i], moved0[i], w[i][VectorsPrevious]) +
			alike * undecided * (sharper - w[i][VectorsPrevious]) * detail[i];
		const float3 flow = lerp(flow1[i], flow0[i], w[i][FlowPrevious]);
		const float3 still = lerp(still1[i], still0[i], w[i][StillPrevious]);
		const float3 warps = lerp(flow, moved, lerp(w[i][Vectors], 1.0, toVectors));
		const float3 color = lerp(still, warps, lerp(w[i][Warps], 1.0, toWarps * smoothstep(0.3, 0.7, w[i][Warps])));

		output[p + outBase] = float4(WithUi(color, p), 1.0);
	}
}
