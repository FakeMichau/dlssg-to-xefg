// Int8 16x16x16 cooperative matrices of a 32-invocation subgroup, for the network port's Vulkan kernels.
//
// VK_KHR_cooperative_matrix gives every invocation some elements of a matrix (m[i], i < m.length()), and
// VK_EXT_cooperative_matrix_maintenance1 says which: coopMatGetCoordinateEXT(m, i) is (row, column) of element i. The
// kernels read an accumulator's sums that way instead of storing it to memory, and take from the layout what
// PortMatrixSelfTest.comp checks on the GPU before any of them is used: invocation l owns OWNED elements of column
// l % 16, in rows (l / 16) * OWNED .. + OWNED - 1 (AMD's, RDNA4). So a kernel asks for the coordinates of element 0
// alone, an invocation's elements are whole dwords of the port's tensors (16 channel bytes per pixel), and
// invocation l ^ 16 has the other half of its pixel's channels.
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_cooperative_matrix_maintenance1 : require

#define MatA coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define MatB coopmat<int8_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define MatC coopmat<int32_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

// 256 elements over the 32 invocations of a subgroup
#define OWNED 8

// Arrays of matrices indexed in loops don't survive AMD's compiler, so the kernels' matrices are single variables and
// these repeat a statement over them: ALL_M(F, a, b) is F(a, b, 0) .. F(a, b, MT - 1), ALL_N the same up to NT and
// ALL_U up to BATCH. One family per nesting level, a macro can't expand inside itself
#define PORT_CAT_(a, b) a##b
#define PORT_CAT(a, b) PORT_CAT_(a, b)
#define REPM1(F, a, b) F(a, b, 0)
#define REPM2(F, a, b) REPM1(F, a, b) F(a, b, 1)
#define REPM3(F, a, b) REPM2(F, a, b) F(a, b, 2)
#define REPM4(F, a, b) REPM3(F, a, b) F(a, b, 3)
#define REPM5(F, a, b) REPM4(F, a, b) F(a, b, 4)
#define REPM6(F, a, b) REPM5(F, a, b) F(a, b, 5)
#define REPM7(F, a, b) REPM6(F, a, b) F(a, b, 6)
#define REPM8(F, a, b) REPM7(F, a, b) F(a, b, 7)
#define REPM9(F, a, b) REPM8(F, a, b) F(a, b, 8)
#define REPM10(F, a, b) REPM9(F, a, b) F(a, b, 9)
#define REPM11(F, a, b) REPM10(F, a, b) F(a, b, 10)
#define REPM12(F, a, b) REPM11(F, a, b) F(a, b, 11)
#define REPN1(F, a, b) F(a, b, 0)
#define REPN2(F, a, b) REPN1(F, a, b) F(a, b, 1)
#define REPN3(F, a, b) REPN2(F, a, b) F(a, b, 2)
#define REPN4(F, a, b) REPN3(F, a, b) F(a, b, 3)
#define REPU1(F, a, b) F(a, b, 0)
#define REPU2(F, a, b) REPU1(F, a, b) F(a, b, 1)
#define REPU3(F, a, b) REPU2(F, a, b) F(a, b, 2)
#define ALL_M(F, a, b) PORT_CAT(REPM, MT)(F, a, b)
#define ALL_N(F, a, b) PORT_CAT(REPN, NT)(F, a, b)
#define ALL_U(F, a, b) PORT_CAT(REPU, BATCH)(F, a, b)

// The OWNED elements of accumulator m this invocation owns
#define OWNED_SUMS(m) int[OWNED](m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7])
