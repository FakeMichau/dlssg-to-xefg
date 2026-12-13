// The network port's int8 wave matrices on Shader Model 6.10 LinAlg, in the shapes GPUs have them. Every kernel makes
// C (16 output channels x pixels) += A (weights, 16 output channels x K bytes) x B (activations, K bytes x pixels):
//
// LINALG 1: 16x16x16 (AMD, Intel). K is the 16 channels of a block at one tap, B's columns 16 pixels.
// LINALG 2: 16x32x8 (NVIDIA: A 16x32, B 32x8, accumulator 16x8). K is the 16 channels of a block at two taps next to
//   each other in a row, which are 32 contiguous bytes of a pixel's column in the tensors; B's columns are 8 pixels,
//   so a 16-pixel tile takes XSPLIT = 2 of them. A row's third tap pairs with the pixel after it, against zero
//   weights. The weights are repacked into 16x32 tiles for it (PortCoarse.hlsl KIND 18, 19).
// LINALG 2 with LINALG_K32_ON_16 (dev builds): the same kernels with every 16x32x8 matrix made of 16x16x16 ones, to
//   check their offsets on a GPU that only has those. Needs wave and lane in scope where an accumulator is stored.
//
// Accumulators are stored column major, 16 words a pixel: word pixel * 16 + channel of a 16-pixel tile's 256.

#include <dx/linalg.h>
using namespace dx::linalg;

#if LINALG == 1

#define XSPLIT 1
#define KBYTES 16
typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::A, MatrixScope::Wave> MatA;
typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave> MatB;
typedef Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> MatC;
#define LA_PAD 0
#define LA_LOAD_A(buf, off, stride) MatA::Load(buf, off, stride, MatrixLayout::RowMajor)
#define LA_LOAD_B(buf, off, stride) MatB::Load(buf, off, stride, MatrixLayout::ColMajor)
#define LA_ZERO() MatC::Splat(0)
#define LA_MMA(c, a, b) c.MultiplyAccumulate(a, b)
#define LA_STORE(c, lds, at) c.Store(lds, at, 16, MatrixLayout::ColMajor)

#elif !LINALG_K32_ON_16

#define XSPLIT 2
#define KBYTES 32
typedef Matrix<ComponentType::I8, 16, 32, MatrixUse::A, MatrixScope::Wave> MatA;
typedef Matrix<ComponentType::I8, 32, 8, MatrixUse::B, MatrixScope::Wave> MatB;
typedef Matrix<ComponentType::I32, 16, 8, MatrixUse::Accumulator, MatrixScope::Wave> MatC;
#define LA_PAD 0
#define LA_LOAD_A(buf, off, stride) MatA::Load(buf, off, stride, MatrixLayout::RowMajor)
#define LA_LOAD_B(buf, off, stride) MatB::Load(buf, off, stride, MatrixLayout::ColMajor)
#define LA_ZERO() MatC::Splat(0)
#define LA_MMA(c, a, b) c.MultiplyAccumulate(a, b)
#define LA_STORE(c, lds, at) c.Store(lds, at, 16, MatrixLayout::ColMajor)

#else

#define XSPLIT 2
#define KBYTES 32
typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::A, MatrixScope::Wave> MatA16;
typedef Matrix<ComponentType::I8, 16, 16, MatrixUse::B, MatrixScope::Wave> MatB16;
typedef Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave> MatC16;
// The K halves; B and the accumulator have 8 more columns than the matrices they stand for, which nothing reads
struct MatA { MatA16 lo, hi; };
struct MatB { MatB16 lo, hi; };
struct MatC { MatC16 acc; };
MatA MakeA(MatA16 lo, MatA16 hi) { MatA a; a.lo = lo; a.hi = hi; return a; }
MatB MakeB(MatB16 lo, MatB16 hi) { MatB b; b.lo = lo; b.hi = hi; return b; }
MatC MakeC(MatC16 c) { MatC r; r.acc = c; return r; }
#define LA_LOAD_A(buf, off, stride) MakeA(MatA16::Load(buf, off, stride, MatrixLayout::RowMajor), \
	MatA16::Load(buf, (off) + 16, stride, MatrixLayout::RowMajor))
#define LA_LOAD_B(buf, off, stride) MakeB(MatB16::Load(buf, off, stride, MatrixLayout::ColMajor), \
	MatB16::Load(buf, (off) + 16, stride, MatrixLayout::ColMajor))
// Words after a groupshared array the B matrices are loaded from, for the 8 columns too many
#define LA_PAD 256
#define LA_ZERO() MakeC(MatC16::Splat(0))
#define LA_MMA(c, a, b) { c.acc.MultiplyAccumulate(a.lo, b.lo); c.acc.MultiplyAccumulate(a.hi, b.hi); }
// Through a wave's own 256 words, of which the lanes copy the 8 columns
groupshared uint LaScratch[WAVES * 256];
#define LA_STORE(c, lds, at) { \
	c.acc.Store(LaScratch, wave * 256, 16, MatrixLayout::ColMajor); \
	GroupMemoryBarrierWithGroupSync(); \
	[unroll] for (uint i_ = 0; i_ < 4; i_++) lds[(at) + lane * 4 + i_] = LaScratch[wave * 256 + lane * 4 + i_]; \
	GroupMemoryBarrierWithGroupSync(); }

#endif
