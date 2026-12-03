// XeFG's 3x3 int8 convolutions (its default network's dxil 12068 and 20832 shaders) on AMD's int8 WMMA. Same bindings,
// root constants and dispatch (ceil(OW / 8) x ceil(OH / 8) x ZGROUPS groups) as XeFG's shaders, and the same output
// bits: the matrix units sum the same int8 products in 32 bits, then the same requantization.
//
// Tensors are R32G32_UINT (IN_TEXEL / OUT_TEXEL 2, 8 channels per slice) or R32G32B32A32_UINT (4, 16 channels)
// texture arrays, with an empty row above the image (rows 1..H). XeFG's group z makes G = OUT_TEXEL * 4 output
// channels from CHUNKS chunks of 16 input channels. Weights: uint4
// w[((oc / G) * CHUNKS + chunk) * 9 * G + ((oc % G) / 4) * 36 + tap * 4 + dword].(oc % 4) holds the 4 input channels
// chunk * 16 + dword * 4 .. + 3 of output channel oc at tap (dy * 3 + dx).
//
// A work unit is 16 pixels of one row x NPW tiles of 16 output channels. KSPLIT waves sum 9 / KSPLIT of the taps each,
// loading a batch of UB input channel chunks before multiplying them (the intrinsics are UAV atomics, which the
// compiler doesn't move loads across), and are added up through LDS. A long K (224 channels, few pixels) wants the
// split, a short one (64 channels, many pixels) doesn't.
// CLAMP is the accumulator clamp, the only difference between XeFG's two shaders of a layer.

#ifndef WAVES
#define WAVES 6
#endif
#ifndef KSPLIT
#define KSPLIT 3
#endif
#ifndef NPW
#define NPW 2
#endif
#ifndef UB
#if CHUNKS % 7 == 0
#define UB 7
#else
#define UB CHUNKS
#endif
#endif
#define G (OUT_TEXEL * 4)
#define NTILES (ZGROUPS * G / 16)
#define UNITS_PER_GROUP (WAVES / KSPLIT)

#if IN_TEXEL == 2
#define IN_TYPE uint2
#else
#define IN_TYPE uint4
#endif
#if OUT_TEXEL == 2
#define OUT_TYPE uint2
#else
#define OUT_TYPE uint4
#endif

#define RS "DescriptorTable(SRV(t0), UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3)), " \
	"RootConstants(num32BitConstants=12, b0), UAV(u0, space=2147420894)"

struct Quad { uint v[4]; };
Texture2DArray<IN_TYPE> In : register(t0);
RWTexture2DArray<OUT_TYPE> Out : register(u0);
StructuredBuffer<Quad> Weights : register(t1);
StructuredBuffer<int4> Bias : register(t2);
StructuredBuffer<int4> NegScale : register(t3);
cbuffer Constants : register(b0) { uint4 c0; uint4 c1; uint4 c2; };

groupshared uint LDS[WAVES * 256];

#if RDNA3
#include "AmdRdna3.hlsli"
#else
// AMD's shader intrinsics: magic atomics on this UAV, which the driver replaces (AmdExtD3DShaderIntrinsics protocol)
RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

uint AmdMagic(uint opcode, uint phase, uint data, uint arg0, uint arg1)
{
	uint code = (0x5u << 28) | ((data & 0xFFFF) << 8) | ((phase & 0x3) << 24) | (opcode & 0xFF);
	uint ret;
	AmdExtD3DShaderIntrinsicsUAV.InterlockedCompareExchange(code, arg0, arg1, ret);
	return ret;
}

uint MatrixIO(uint channel, uint reg, uint type) { return channel | (reg << 4) | (type << 8); }

// C += A * B, 16x16x16 signed int8 -> int32. Wave32 registers: A row lane % 16 holds K (lane / 16) * 8 .. + 7 in
// a[0..1], B column lane % 16 the same K, C column lane % 16 rows (lane / 16) * 8 + r in c[r]
void MatMulAccI8(uint2 a, uint2 b, inout uint c[8])
{
	const uint MulAcc = 0x28, RegA = 1, RegB = 2, RegC = 3, OpI32I8 = 0xC;
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegA), a.x, a.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegB), b.x, b.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegC), c[0], c[1]);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegC), c[2], c[3]);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegC), c[4], c[5]);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegC), c[6], c[7]);
	AmdMagic(MulAcc, 1, OpI32I8, 0, 0);
	[unroll] for (uint r = 0; r < 8; r++)
		c[r] = AmdMagic(MulAcc, 2, MatrixIO(r % 4, r / 4, 0), 0, 0);
}
#endif

int Requant(int v, int negScale)
{
	v = clamp(v, -CLAMP, CLAMP - 1);
	uint shiftPos = c2.z & 31, shiftNeg = (c2.z >> 8) & 31;
	int roundPos = int(1u << ((c2.z + 31) & 31)), roundNeg = int(1u << (((c2.z >> 8) + 31) & 31));
	int r = ((int(c2.y) * max(v, 0) + roundPos) >> shiftPos) + ((min(v, 0) * negScale + roundNeg) >> shiftNeg);
	return clamp(r, -128, 127);
}

// Input channels chunk * 16 + h * 8 .. + 7 of a pixel
uint2 LoadInput(int x, uint y, uint chunk, uint h)
{
#if IN_TEXEL == 2
	return In.Load(int4(x, y, 2 * chunk + h, 0));
#else
	uint4 v = In.Load(int4(x, y, chunk, 0));
	return h ? v.zw : v.xy;
#endif
}

// 8 requantized channels of pixel m in the LDS tile of slot, from channel first of the tile (absolute oc0)
uint2 Pack8(uint slot, uint m, uint first, uint oc0)
{
	uint q[8];
	[unroll] for (uint k = 0; k < 8; k++)
	{
		int sum = 0;
		[unroll] for (uint p = 0; p < KSPLIT; p++)
			sum += int(LDS[(slot * KSPLIT + p) * 256 + m * 16 + first + k]);
		const uint o = oc0 + k;
		q[k] = uint(Requant(sum, NegScale[o / 4][o % 4])) & 0xFF;
	}
	return uint2(q[0] | q[1] << 8 | q[2] << 16 | q[3] << 24, q[4] | q[5] << 8 | q[6] << 16 | q[7] << 24);
}

[RootSignature(RS)]
[numthreads(32 * WAVES, 1, 1)]
[WaveSize(32)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
	const uint W = c0.z, H = c0.w, OW = c1.x, OH = c1.y;
	const uint gx = (OW + 7) / 8, gy = (OH + 7) / 8;
	const uint colTiles = (OW + 15) / 16;
	const uint units = colTiles * OH * (NTILES / NPW);

	const uint wave = tid / 32, lane = tid % 32;
	const uint slot = wave / KSPLIT, part = wave % KSPLIT;
	const uint m = lane % 16, h = lane / 16;
	const uint groups = gx * gy * ZGROUPS, group = (gid.z * gy + gid.y) * gx + gid.x;
	const uint rounds = (units + groups * UNITS_PER_GROUP - 1) / (groups * UNITS_PER_GROUP);

	// The same number of rounds in every wave of the group, for the barriers
	for (uint round = 0; round < rounds; round++)
	{
		const uint unit = (round * groups + group) * UNITS_PER_GROUP + slot;
		const bool active = unit < units;
		const uint ct = unit % colTiles, row = (unit / colTiles) % OH, ng = unit / (colTiles * OH);

		uint c[NPW][8];
		uint wbase[NPW], wj[NPW];
		[unroll] for (uint n = 0; n < NPW; n++)
		{
			const uint oc = (ng * NPW + n) * 16 + m;
#if RDNA3
			wbase[n] = (oc / G) * CHUNKS * 9 * G + ((oc % G) / 4) * 36;
#else
			wbase[n] = (oc / G) * CHUNKS * 9 * G + ((oc % G) / 4) * 36 + 2 * h;
#endif
			wj[n] = oc % 4;
			const uint bias = part == 0 && active ? Bias[oc / 4][oc % 4] : 0;
			[unroll] for (uint r = 0; r < 8; r++)
				c[n][r] = bias;
		}

		if (active)
		{
			for (uint tap = part * 9 / KSPLIT; tap < (part + 1) * 9 / KSPLIT; tap++)
			{
				const int x = int(ct * 16 + m + tap % 3) - 1;
				const uint y = row + tap / 3;
				const bool inside = x >= 0 && uint(x) < W && y >= 1 && y < H + 1;
				[unroll] for (uint ic0 = 0; ic0 < CHUNKS; ic0 += UB)
				{
#if RDNA3
					uint4 a[UB];
					uint4 b[UB][NPW];
#else
					uint2 a[UB];
					uint2 b[UB][NPW];
#endif
					[unroll] for (uint u = 0; u < UB; u++)
					{
#if RDNA3
						a[u] = inside ? uint4(LoadInput(x, y, ic0 + u, 0), LoadInput(x, y, ic0 + u, 1)) : 0;
						[unroll] for (uint n = 0; n < NPW; n++)
						{
							const uint w = wbase[n] + (ic0 + u) * 9 * G + tap * 4;
							b[u][n] = uint4(Weights[w].v[wj[n]], Weights[w + 1].v[wj[n]], Weights[w + 2].v[wj[n]],
								Weights[w + 3].v[wj[n]]);
						}
#else
						a[u] = inside ? LoadInput(x, y, ic0 + u, h) : 0;
						[unroll] for (uint n = 0; n < NPW; n++)
						{
							const uint w = wbase[n] + (ic0 + u) * 9 * G + tap * 4;
							b[u][n] = uint2(Weights[w].v[wj[n]], Weights[w + 1].v[wj[n]]);
						}
#endif
					}
					[unroll] for (uint u = 0; u < UB; u++)
						[unroll] for (uint n = 0; n < NPW; n++)
							MatMulAccI8(a[u], b[u][n], c[n]);
				}
			}
		}

		[unroll] for (uint n = 0; n < NPW; n++)
		{
			const uint nt = ng * NPW + n;
			GroupMemoryBarrierWithGroupSync();
			[unroll] for (uint r = 0; r < 8; r++)
#if RDNA3
				LDS[wave * 256 + TileChannel(r) * 16 + m] = c[n][r];
#else
				LDS[wave * 256 + (h * 8 + r) * 16 + m] = c[n][r];
#endif
			GroupMemoryBarrierWithGroupSync();

			const uint px = ct * 16 + m;
			if (!active || part != 0 || px >= OW || row >= OH)
				continue;
#if OUT_TEXEL == 2
			// Lane: pixel m, channels h * 8 .. + 7 of the tile, one slice
			Out[uint3(px, row + 1, nt * 2 + h)] = Pack8(slot, m, h * 8, nt * 16 + h * 8);
#else
			// Lanes 0-15: pixel m, the tile's 16 channels, one slice
			if (h == 0)
				Out[uint3(px, row + 1, nt)] = uint4(Pack8(slot, m, 0, nt * 16), Pack8(slot, m, 8, nt * 16 + 8));
#endif
		}
	}
}
