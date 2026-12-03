// XeFG's 3x3 int8 convolutions (its default network's dxil 12068 and 20832 shaders) on Shader Model 6.10 LinAlg wave
// matrices, for any GPU whose D3D12 driver has int8 16x16x16 ones. Same bindings, root signature, root constants and
// dispatch as XeFG's shaders, and the same output bits; XeFGConvWmma.hlsl describes the tensor and weight layouts.
//
// LinAlg matrices only load from buffers or groupshared memory, so each wave stages in LDS the 18-pixel input row
// segment of its tap row (shared by the three dx taps) and the weight tiles, and loads the matrices from there.
// A work unit is 16 pixels of one row x NPW tiles of 16 output channels; KSPLIT waves (1 or 3) sum all or a third of
// the tap rows each and are added up through LDS. The work is split into stages (tap row, chunk batch, dx, weight
// tile group): the next stage's weights and the next batch's input rows are loaded into registers while a stage
// multiplies, so the loads' latency overlaps the matrix work.
// CLAMP is the accumulator clamp, the only difference between XeFG's two shaders of a layer.

#include <dx/linalg.h>
using namespace dx::linalg;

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

// LDS words of a wave: UB chunks x 18 pixels x 4 words of input, then BSTAGE weight tiles (all NPW if they fit in
// 32 KB) of UB chunks x 16 output channels x 4 words
#define A_WORDS (UB * 18 * 4)
#define B_WORDS (UB * 64)
#ifndef BSTAGE
#if WAVES * (A_WORDS + NPW * B_WORDS) <= 8192
#define BSTAGE NPW
#else
#define BSTAGE 1
#endif
#endif
#define WAVE_WORDS (A_WORDS + BSTAGE * B_WORDS)

#define NDY (3 / KSPLIT)
#define NB (CHUNKS / UB)
#define NN (NPW / BSTAGE)
#define NSTAGES (NDY * NB * 3 * NN)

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
	"RootConstants(num32BitConstants=12, b0)"

struct Quad { uint v[4]; };
Texture2DArray<IN_TYPE> In : register(t0);
RWTexture2DArray<OUT_TYPE> Out : register(u0);
StructuredBuffer<Quad> Weights : register(t1);
StructuredBuffer<int4> Bias : register(t2);
StructuredBuffer<int4> NegScale : register(t3);
cbuffer Constants : register(b0) { uint4 c0; uint4 c1; uint4 c2; };

typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::A, MatrixScope::Wave> MatA;
typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave> MatB;
typedef Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> MatC;

groupshared uint LDS[WAVES * WAVE_WORDS];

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

// Input row y_, chunks ic0_ .. + UB - 1, pixels ct * 16 - 1 .. + 17 into dst[u][k]: half (i % 2) of pixel i / 2 for
// i = k * 32 + lane (k = 1 is only stored by lanes 0-3). Macros, not functions with out array parameters: DXC 1.10
// drops the loads into an out array parameter whose previous contents were copied just before.
#define LOAD_A(dst, y_, ic0_) \
	[unroll] for (uint u_ = 0; u_ < UB; u_++) \
		[unroll] for (uint k_ = 0; k_ < 2; k_++) \
		{ \
			const uint y = (y_); \
			const uint i = min(k_ * 32 + lane, 35); \
			const int x = int(ct * 16 + i / 2) - 1; \
			dst[u_][k_] = y >= 1 && y < H + 1 && x >= 0 && uint(x) < W ? LoadInput(x, y, (ic0_) + u_, i % 2) : 0; \
		}

// This lane's 8 weight bytes (column m, K half h) of the weight tiles n0_ .. + BSTAGE - 1, chunks ic0_ .. + UB - 1,
// tap tap_
#define LOAD_B(dst, ic0_, tap_, n0_) \
	[unroll] for (uint u_ = 0; u_ < UB; u_++) \
		[unroll] for (uint n_ = 0; n_ < BSTAGE; n_++) \
		{ \
			const uint w = wbase[(n0_) + n_] + ((ic0_) + u_) * 9 * G + (tap_) * 4; \
			dst[u_][n_] = uint2(Weights[w].v[wj[(n0_) + n_]], Weights[w + 1].v[wj[(n0_) + n_]]); \
		}

// 8 requantized channels of pixel m in the LDS tiles of slot, from channel first of the tile (absolute oc0)
uint2 Pack8(uint slot, uint m, uint first, uint oc0)
{
	uint q[8];
	[unroll] for (uint k = 0; k < 8; k++)
	{
		const uint o = oc0 + k;
		int sum = Bias[o / 4][o % 4];
		[unroll] for (uint p = 0; p < KSPLIT; p++)
			sum += int(LDS[(slot * KSPLIT + p) * WAVE_WORDS + m * 16 + first + k]);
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
	// Input rows: chunk u, pixel p at aBase + u * 72 + p * 4 (row major A, 16 bytes a row). Weight tiles: column
	// major B, output channel n at bBase + tile * 64 + n * 4
	const uint aBase = wave * WAVE_WORDS, bBase = aBase + A_WORDS;

	// The same number of rounds in every wave of the group, for the barriers
	for (uint round = 0; round < rounds; round++)
	{
		const uint unit = (round * groups + group) * UNITS_PER_GROUP + slot;
		const bool active = unit < units;
		const uint ct = unit % colTiles, row = (unit / colTiles) % OH, ng = unit / (colTiles * OH);

		MatC c[NPW];
		uint wbase[NPW], wj[NPW];
		[unroll] for (uint n = 0; n < NPW; n++)
		{
			c[n] = MatC::Splat(0);
			const uint oc = (ng * NPW + n) * 16 + m;
			wbase[n] = (oc / G) * CHUNKS * 9 * G + ((oc % G) / 4) * 36 + 2 * h;
			wj[n] = oc % 4;
		}

		// Wave uniform, like the matrix operations need
		if (active)
		{
			// Double buffers, indexed by batch / stage parity (constant after unrolling)
			uint2 aBuf[2][UB][2], bBuf[2][UB][BSTAGE];
			LOAD_A(aBuf[0], row + part * NDY, 0);
			LOAD_B(bBuf[0], 0, part * NDY * 3, 0);
			MatA a[UB];
			[unroll] for (uint s = 0; s < NSTAGES; s++)
			{
				const uint n0 = (s % NN) * BSTAGE, dx = (s / NN) % 3, batch = s / (NN * 3);
				const bool newA = dx == 0 && n0 == 0;
				if (s + 1 < NSTAGES)
				{
					const uint s1 = s + 1;
					const uint n1 = (s1 % NN) * BSTAGE, dx1 = (s1 / NN) % 3, b1 = (s1 / (NN * 3)) % NB;
					const uint dyi1 = s1 / (NN * 3 * NB);
					LOAD_B(bBuf[s1 & 1], b1 * UB, (part * NDY + dyi1) * 3 + dx1, n1);
				}
				if (newA && s + NN * 3 < NSTAGES)
				{
					const uint s1 = s + NN * 3;
					const uint b1 = (s1 / (NN * 3)) % NB, dyi1 = s1 / (NN * 3 * NB);
					LOAD_A(aBuf[(batch + 1) & 1], row + part * NDY + dyi1, b1 * UB);
				}

				// This wave's earlier matrix loads from LDS are done before it's overwritten
				GroupMemoryBarrier();
				if (newA)
					[unroll] for (uint u = 0; u < UB; u++)
						[unroll] for (uint k = 0; k < 2; k++)
						{
							const uint i = k * 32 + lane;
							if (k == 0 || i < 36)
							{
								const uint at = aBase + u * 72 + (i / 2) * 4 + (i % 2) * 2;
								LDS[at] = aBuf[batch & 1][u][k].x;
								LDS[at + 1] = aBuf[batch & 1][u][k].y;
							}
						}
				[unroll] for (uint u = 0; u < UB; u++)
					[unroll] for (uint n = 0; n < BSTAGE; n++)
					{
						const uint at = bBase + (u * BSTAGE + n) * 64 + m * 4 + 2 * h;
						LDS[at] = bBuf[s & 1][u][n].x;
						LDS[at + 1] = bBuf[s & 1][u][n].y;
					}
				GroupMemoryBarrier();

				// Offsets and strides in int8 elements
				if (n0 == 0)
					[unroll] for (uint u = 0; u < UB; u++)
						a[u] = MatA::Load(LDS, (aBase + u * 72 + dx * 4) * 4, 16, MatrixLayout::RowMajor);
				MatB b[UB][BSTAGE];
				[unroll] for (uint u = 0; u < UB; u++)
					[unroll] for (uint n = 0; n < BSTAGE; n++)
						b[u][n] = MatB::Load(LDS, (bBase + (u * BSTAGE + n) * 64) * 4, 16, MatrixLayout::ColMajor);
				[unroll] for (uint u = 0; u < UB; u++)
					[unroll] for (uint n = 0; n < BSTAGE; n++)
						c[n0 + n].MultiplyAccumulate(a[u], b[u][n]);
			}
		}

		[unroll] for (uint n = 0; n < NPW; n++)
		{
			const uint nt = ng * NPW + n;
			GroupMemoryBarrierWithGroupSync();
			// Row major: pixel x 16 output channels, in int32 elements
			c[n].Store(LDS, aBase, 16, MatrixLayout::RowMajor);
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
		// The next round's staging overwrites the LDS other waves' Pack8 read
		GroupMemoryBarrierWithGroupSync();
	}
}
