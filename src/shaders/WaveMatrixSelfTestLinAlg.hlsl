// One multiply-accumulate of the LinAlg matrices the port's kernels use (PortLinAlg.hlsli), loaded and stored the way
// they do it: WaveMatrix.cpp runs it once per device and compares with the product it computes itself, so a driver
// whose matrices load, multiply or store another way doesn't get the kernels.
// In: A's rows of KBYTES bytes from byte 0, B's columns from byte 512, a column every 16 bytes (the next column's bytes
// overlap a column's second half where K is 32, as in the kernels). Out: the accumulator, word column * 16 + row.

#define WAVES 1
#include "PortLinAlg.hlsli"

ByteAddressBuffer In : register(t0);
RWByteAddressBuffer Out : register(u0);
groupshared uint LDS[256];

[RootSignature("SRV(t0), UAV(u0)")]
[numthreads(32, 1, 1)]
[WaveSize(32)]
void main(uint lane : SV_GroupIndex)
{
	const uint wave = 0;
	MatC c = LA_ZERO();
	LA_MMA(c, LA_LOAD_A(In, 0, KBYTES), LA_LOAD_B(In, 512, 16));
	LA_STORE(c, LDS, 0);
	GroupMemoryBarrierWithGroupSync();
	[unroll] for (uint i = 0; i < 8 / XSPLIT; i++)
		Out.Store((lane * (8 / XSPLIT) + i) * 4, LDS[lane * (8 / XSPLIT) + i]);
}
