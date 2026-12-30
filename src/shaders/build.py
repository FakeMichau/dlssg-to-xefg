"""Compiles the dll's own shaders into headers: python src/shaders/build.py. The cs_6_6 shaders need dxc on PATH (e.g.
the Vulkan SDK's), the Vulkan ones (PortCoop*.h, PortDot.h) glslang and spirv-opt on PATH. The headers are committed, so
building the dll doesn't need any of them.

build.py --extract <header> <folder> writes a header's blobs as files."""
import os, re, struct, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

here = os.path.dirname(os.path.abspath(__file__))

# The port's 3x3 convs of the coarse flow net, per size class of its 1/64 tensors (see NetworkPort.cpp): small ones
# split K over 3 waves, measured best per output resolution on an RX 9070 XT (1080p, 1440p, 4K)
port_configs = {
    "Small": "-DMT=2 -DNT=2 -DWAVES=6 -DKSPLIT=3",
    "Medium": "-DMT=1 -DNT=2 -DWAVES=4 -DKSPLIT=1",
    "Large": "-DMT=2 -DNT=2 -DWAVES=8 -DKSPLIT=1",
}
port_layers = {
    "Stride2In112": "-DCIN=112 -DCOUT=224 -DSTRIDE=2 -DBATCH=3",
    "In224": "-DCIN=224 -DCOUT=224 -DSTRIDE=1 -DBATCH=2",
}
# The refinement flow net's: 20336 (stride 2, 32 -> 64) and 20832 (64 -> 64) per size class of its 1/16 tensors,
# measured best at 1080p, 1440p, 4K
refine_configs = {
    "Stride2In32": ("-DCIN=32 -DCOUT=64 -DSTRIDE=2 -DBATCH=2", {
        "Small": "-DMT=2 -DNT=1 -DWAVES=2",
        "Medium": "-DMT=2 -DNT=2 -DWAVES=2",
        "Large": "-DMT=1 -DNT=4 -DWAVES=2",
    }),
    "In64": ("-DCIN=64 -DCOUT=64 -DSTRIDE=1 -DBATCH=2", {
        "Small": "-DMT=2 -DNT=1 -DWAVES=2",
        "Medium": "-DMT=2 -DNT=2 -DWAVES=2",
        "Large": "-DMT=2 -DNT=2 -DWAVES=2",
    }),
}

# Kernels for the RDNA3 layout of AMD's wave matrices (src/shaders/AmdRdna3.hlsli) take the RDNA4 ones' tile
# configurations; "Rdna3Emu" ones compute it with wave reads instead, to check them on any GPU
rdna3_defines = {"Rdna3": "-DRDNA3=1", "Rdna3Emu": "-DRDNA3=1 -DEMULATE_RDNA3=1"}

# No shader reads it, it told AMD's intrinsics from LinAlg's matrices. It's in the comments of the committed headers, which
# stay as they are until their kernels change
ags = "-DLINALG=0"


# The AMD intrinsics' kernels whose K loop goes over tap rows (BATCH=3, TAP_ROWS in PortConv.hlsl), whatever their layer's
# BATCH. Picked by AMD's D3D12 compiler's code for an RX 9070 XT (dev/aco/asdc), not timed on Windows: no fewer waves in
# flight than the linear loop, the next row's loads out before a row's multiplies, and a shorter path of one wave in a
# rough model with 100 and 250 cycles per load. Fewer instructions alone say little: a fully unrolled loop has the fewest
# and waits for each load. Not Stride2In32Large, whose registers would leave 12 waves of 16
ags_tap_rows = {"In224Medium", "In224Large", "Stride2In32Small", "Stride2In32Medium", "In64Small", "In64Medium", "In64Large"}


def with_batch(defines, batch):
    return re.sub(r"-DBATCH=\d+", f"-DBATCH={batch}", defines)


# A second set of RDNA4's AMD intrinsics' kernels, for the tab's test: nothing says yet that Windows is faster with them. They
# wait less for memory in the model of ags_tap_rows. With the first set's tiles and BATCH, and only where the path is at least
# 30 cycles shorter at 100 and at 250 cycles per load, with no fewer waves in flight. The others are the first set's.
# 4: scales, biases and params four at a time (LOAD4), r: the pooled layers' max in registers (POOL_REGS), w: base and constant
# weight offsets (WT_BASE), x: layer 11's exchange by the lane index (LANE_XOR), see PortUNetConv.hlsl
ags_early_defines = {"4": "LOAD4", "r": "POOL_REGS", "w": "WT_BASE", "x": "LANE_XOR"}
ags_early_convs = {"Stride2In112Small", "Stride2In112Medium", "Stride2In32Large"}
ags_early = ["4rw 4r - - 4 4 - - 4 - - 4x",
             "4rw 4r - - 4 4 - 4 - 4 - 4x",
             "4rw 4r - - - 4 4 4 - 4 4 4xw"]


def early_convs():
    """PortConvAgsEarly.h's kernels and, by the same names, the first set's where there is no other"""
    convs = port_convs("Ags")
    return ({f"PortConvAgsEarly{name}": convs[f"PortConvAgs{name}"] + " -DLOAD4=1" for name in sorted(ags_early_convs)},
            ['#include "PortConvAgs.h"', ""] +
            [f"inline constexpr auto& {name.replace('Ags', 'AgsEarly')} = {name};" for name in convs
             if name.removeprefix("PortConvAgs") not in ags_early_convs] + [""])


def port_convs(path, extra=""):
    variants = {f"PortConv{path}{layer}{size}": f"{defines} {config} {ags} {extra}".rstrip()
                for layer, defines in port_layers.items() for size, config in port_configs.items()}
    variants.update({f"PortConv{path}{layer}{size}": f"{defines} {config} -DKSPLIT=1 {ags} {extra}".rstrip()
                     for layer, (defines, sizes) in refine_configs.items() for size, config in sizes.items()})
    if path == "Ags":
        variants.update({f"PortConvAgs{name}": with_batch(variants[f"PortConvAgs{name}"], 3) for name in ags_tap_rows})
    return variants


# The fusion U-Net's 12 convs in XeFG's order: input / output channels, kind, lower requant bound
unet_layers = [(16, 16, "pool", 0), (16, 32, "pool", 0), (32, 64, "pool", 0), (64, 128, "pool", 0), (128, 64, "conv", 0),
               (64, 64, "up", 0), (64, 32, "conv", -128), (32, 32, "up", 0), (32, 16, "conv", -128), (16, 16, "up", 0),
               (16, 16, "conv", -128), (16, 16, "up", 0)]
# MT/NT/WAVES/BATCH per layer, measured best on an RX 9070 XT at 1080p, 1440p, 4K output (dev/port/unet_sweep_*.txt);
# F: the up layer's input computed in the conv instead of PortUNetUp.hlsl's pass
unet_configs = {
    "AgsRdna3": [
        "2/1/2/1 2/2/4/1 2/1/2/3 2/1/2/3 1/1/2/3 2/2/2/2 2/1/2/3 4/1/2/3 1/1/2/2 2/1/8/3 2/1/2/3 4/1/8/3",
        "2/1/2/1 2/2/2/3 2/1/2/2 2/1/4/3 1/1/2/3 2/2/2/3 2/1/2/2 4/2/4/2 4/1/2/2 4/1/4/3 2/1/2/3 4/1/4/3",
        "2/1/2/1 2/2/4/1 2/2/2/2 2/1/4/3 2/1/2/3 4/4/2/2 4/2/2/2 4/2/4/1 2/1/8/3 4/1/2/3 4/1/4/3 F12/1/2/3",
    ],
    # The same tiles. BATCH is for PortUNetConv.hlsl's BY_BLOCK loop, picked as ags_tap_rows is, not timed on Windows: 3, or
    # 1 where 3's registers leave fewer waves in flight (4 pixel tiles or 2 pooled ones x 2, with several channel blocks).
    # The layers of one block (1, 9, 10) keep the unrolled loop, where many multiplies still wait for their loads
    "Ags": [
        "2/1/2/1 2/2/4/3 2/1/2/3 2/1/2/3 1/1/2/3 2/2/2/3 2/1/2/3 4/1/2/1 1/1/2/3 2/1/8/3 2/1/2/3 4/1/8/3",
        "2/1/2/1 2/2/2/3 2/1/2/3 2/1/4/3 1/1/2/3 2/2/2/3 2/1/2/3 4/2/4/1 4/1/2/1 4/1/4/3 2/1/2/3 4/1/4/3",
        "2/1/2/1 2/2/4/3 2/2/2/1 2/1/4/3 2/1/2/3 4/4/2/1 4/2/2/1 4/2/4/1 2/1/8/3 4/1/2/3 4/1/4/3 F12/1/2/3",
    ],
}


# The Vulkan cooperative matrix kernels' configurations per layer at 1080p, 1440p, 4K: MT/NT/WAVES/KSPLIT[/BATCH, the
# layer's if absent], u the K loop marked for unrolling (UNROLL_K). For RDNA4's layout measured best on an RX 9070 XT
# (dev/vk/coop64/results.txt, kept where they didn't lose in the frame), BATCH 3 (TAP_ROWS in PortConv.comp) where it
# isn't slower: the kernels without it lose 1 to 3% with it, which takes more registers. RDNA3's (unmeasured, AMD's
# Vulkan compiler prefers other tiles than its D3D12 one) keep the ones dev/vk/sweep.py picked on that card before
coop_convs = {
    "": {
        "Stride2In112": ["1/2/2/1", "1/2/8/1u", "4/2/1/1u"],
        "In224": ["2/1/1/1/3u", "1/2/8/1/3u", "4/2/1/1/3"],
        "Stride2In32": ["1/2/2/1/3", "1/4/2/1", "1/4/2/1"],
        "In64": ["2/2/2/1", "2/2/2/1", "1/4/2/1/3"],
    },
    "Rdna3": {
        "Stride2In112": ["1/2/6/3", "1/2/6/3", "2/2/4/1"],
        "In224": ["1/2/6/3", "1/2/6/3", "2/2/2/1"],
        "Stride2In32": ["1/2/2/1", "1/4/2/1", "1/4/2/1"],
        "In64": ["2/2/2/1", "2/2/2/1", "1/4/2/1"],
    },
}


def coop_conv_defines(layer, config):
    """A layer's defines and MT/NT/WAVES/KSPLIT[/BATCH][u] -> the kernel's"""
    mt, nt, waves, ksplit, *batch = config.rstrip("u").split("/")
    return (f"{with_batch(layer, *batch) if batch else layer} -DMT={mt} -DNT={nt} -DWAVES={waves} -DKSPLIT={ksplit}"
            + (" -DUNROLL_K=1" if config.endswith("u") else ""))


# The 3x3 convs on int8 dot products (PortConvDot.comp) per layer, subgroup size (32, 64) and 1080p, 1440p, 4K,
# measured best on an RX 9070 XT (dev/vk/dot_final.txt): OC / PX / WAVES / KSPLIT
dot_layers = {"In224": (224, 224, 1), "Stride2In112": (112, 224, 2), "In64": (64, 64, 1), "Stride2In32": (32, 64, 2)}
dot_convs = {
    "In224": (["8/1/9/9", "8/1/9/9", "8/1/6/3"], ["8/1/9/9", "8/1/9/9", "8/1/6/3"]),
    "Stride2In112": (["8/1/9/9", "8/1/9/9", "16/1/9/9"], ["8/1/9/9", "16/1/6/3", "16/1/6/3"]),
    "In64": (["16/1/6/3", "16/1/3/3", "16/1/2/1"], ["16/1/3/3", "16/1/3/3", "16/1/2/1"]),
    "Stride2In32": (["8/1/2/1", "8/1/2/1", "8/1/2/1"], ["8/1/1/1", "16/1/2/1", "16/1/2/1"]),
}
# The U-Net's convs on int8 dot products (PortUNetConvDot.comp) per subgroup size (32, 64) and 1080p, 1440p, 4K,
# measured best on an RX 9070 XT (dev/vk/unet_dot_final.txt): oN OC, pN PX (1 if absent), wN WAVES, BN BSPLIT,
# ON OSPLIT, tN TW, P PATCH, F the up layer's input computed in the conv (UP; else PortUNetUp.comp's pass first);
# KSPLIT and UNROLL 1
unet_dot_configs = {
    32: ["o16w4P o16w4O2P o16w2P o8w4O2P o8p2w8B8P o8p2w4O2P o8p2w8B2O4P o8p4w4P o8p4w2P Fo16w4t16P o16p4w4P Fo16p2w4t16P",
         "o16w4P o8w2P o16w4O2P o8w4O2P o8w8B8 o8p2w2P o8w2P o8p2w2P o8w4P Fo16w4t16P o16p2w2 o16p4w2P",
         "o16w2P o16w4P o16w2P o8w4P o16p2w8B8P o16p4w4P o8p4w2P o16p4w4P o16p4w4P o16p4w4P o16p2w2P Fo16p4w4t16P"],
    64: ["o16w2P o8w4O2P o16w4O2P o8w4P o8p2w8B8P o8p2w8B2O4P o8w4O2P Fo16w4O2t16P o8p2w2P Fo16p2w4t32 o16p2w4 Fo16p2w4t16",
         "o16w2P o8w4O2P o8w4P o8w4O2P o8p2w8B8P o16w4O2P o8w4O2P Fo16w4O2t16P o16w4P Fo16p2w4t16 o16p2w2P Fo16p2w4t32",
         "o16w4P o16w2P o16w4O2P o16w4O2P o8p4w8B2O4P o16p4w4O2P o16p4w4O2P Fo32w4t16P o16p2w2P Fo16p2w4t16 o16p2w4P "
         "Fo16p2w4t32"],
}
# RDNA2's, on RADV, subgroups of 32: 1 to 3% less time per real frame on an RX 6700M. Valarck picked In224's and In64's on an
# RX 6700M (dlssg-to-xefg-vlck, build_aco.py and build_networks.py), the U-Net's and In64's f are by RADV's code for RDNA2.
# As dot_convs, then u UNROLL_TAPS, f without PIN
dot_convs_rdna2 = {
    "In224": ["16/1/3/3f", "8/1/3/3f", "16/1/6/3f"],
    "Stride2In112": ["8/1/9/9", "8/1/9/9", "16/1/9/9"],
    "In64": ["16/1/2/1uf", "16/1/2/1uf", "16/1/2/1uf"],
    "Stride2In32": ["8/1/2/1", "8/1/2/1", "8/1/2/1"],
}
# {size class: {layer: config}} where they differ from unet_dot_configs[32], k PACKED. 7, and 11 at 1440p, are fused
# where the others have a pass for the upsample: a pass costs about 50 us on an RX 6700M whatever it does. Both leave room for
# 12 or 16 waves (80 and 64 vector registers)
unet_dot_configs_rdna2 = {
    0: {7: "Fo16w4O2t16Pk", 9: "Fo16w4t16Pk", 11: "Fo16p2w4t16Pk"},
    1: {4: "o8w4O2P", 7: "Fo16w4O2t16Pk", 9: "Fo16w4t16Pk", 11: "Fo16p2w4t16Pk"},
    2: {7: "Fo16w4O2t16Pk", 11: "Fo16p4w4t16Pk"},
}
# The DXIL kernels' (PortUNetConvDot.hlsl) picks where they differ, measured through vkd3d-proton on an RX 9070 XT
# (dev/d3d12dot/unet_d3d12.py time): (subgroup size, size class, layer): config. 4K's layer 4 on wave32 takes 16.7 us
# instead of the SPIR-V pick's 19.2
unet_dot_dxil_configs = {(32, 2, 4): "o8p4w8B2O4P"}
# The cooperative matrix kernels', for RDNA4's layout and RDNA3's as coop_convs: r the pool layers' 2x2 max in registers
# (POOL_REGS, RDNA4's layout only), u the K loop marked for unrolling (no faster in the frame on any U-Net layer)
unet_configs["Coop"] = [
    "2/1/2/3r 2/2/1/1r 2/4/8/1r 2/2/4/2r 1/2/1/3 2/2/2/1 2/1/2/3 1/2/2/3 1/1/4/2 2/1/8/3 2/1/4/3 8/1/8/3",
    "2/1/2/1r 2/2/4/1r 2/4/2/1r 2/2/2/2 1/2/4/3 2/2/2/1 1/2/2/3 4/2/4/1 4/1/2/1 4/1/2/1 4/1/8/3 8/1/2/3",
    "2/1/1/3r 2/2/8/1r 2/4/4/3r 2/2/8/2 1/2/2/3 1/4/2/1 2/2/2/1 2/2/4/1 2/1/4/1 4/1/8/3 4/1/8/3 4/1/2/3",
]
unet_configs["CoopRdna3"] = [
    "2/1/2/3 2/1/2/3 2/2/2/3 2/2/2/2 2/2/2/3 2/2/2/2 2/1/2/2 1/2/2/3 1/1/4/2 2/1/8/3 2/1/4/3 F8/1/4/1",
    "2/1/2/3 2/1/8/3 2/2/2/3 2/2/2/2 1/2/4/3 2/2/2/2 1/2/2/2 2/2/2/3 4/1/2/1 F8/1/2/1 2/1/2/1 F12/1/2/1",
    "2/1/2/3 2/1/4/3 2/2/2/3 2/2/8/2 2/2/2/3 1/4/2/2 2/2/2/2 F4/2/4/1 2/1/4/1 F8/1/4/1 2/1/4/3 4/1/2/3",
]


def unet_convs(path, extra="", configs_of=None, early=None):
    """The U-Net's kernels (one per distinct define set) and the table NetworkPort.cpp picks them from. early: as
    ags_early, a table of those kernels and of the first set's for the others"""
    variants, rows = {}, []
    first = {defines: name for name, defines in unet_convs(configs_of)[0].items()} if early else {}
    for size, configs in enumerate(unet_configs[configs_of or path]):
        row = []
        for i, config in enumerate(configs.split()):
            fused = config.startswith("F")
            mt, nt, waves, batch = map(int, config.lstrip("F").rstrip("ru").split("/"))
            cin, cout, kind, lo = unet_layers[i]
            defines = (f"-DCIN={cin} -DCOUT={cout} -DPOOL={int(kind == 'pool')} -DIN_TEX={int(i == 0)} "
                       f"-DOUT_TEX={int(i == 11)} -DUP={int(fused)} -DSKIP_TEX={int(fused and i == 11)} -DLO={lo} "
                       f"{ags} -DMT={mt} -DNT={nt} -DWAVES={waves} -DKSPLIT=1 -DBATCH={batch}{extra}")
            defines += " -DPOOL_REGS=1" * ("r" in config) + " -DUNROLL_K=1" * ("u" in config)
            more = early[size].split()[i] if early else "-"
            if early and more == "-":
                name = first[defines]
            else:
                defines += "".join(f" -D{ags_early_defines[c]}=1" for c in more if c != "-")
                name = next((n for n, d in variants.items() if d == defines), f"PortUNet{path}{len(variants)}")
                variants[name] = defines
            row.append(f"{{ {name}, sizeof({name}), {mt}, {nt}, {waves}, {str(fused).lower()} }}")
        rows.append("	{ " + ", ".join(row) + " },")
    if early:
        return variants, ['#include "PortUNetAgs.h"', "", f"// PortUNet{configs_of}Layers with them",
                          f"inline constexpr PortUNetVariant PortUNet{path}Layers[3][12] = {{"] + rows + ["};", ""]
    extra = ["#ifndef PORT_UNET_VARIANT", "#define PORT_UNET_VARIANT", "#include <cstddef>",
             "// A U-Net conv kernel and the defines its dispatch depends on",
             "struct PortUNetVariant { const uint8_t* blob; size_t size; uint32_t MT, NT, WAVES; bool fused; };",
             "#endif", "", "// [1080p, 1440p, 4K][layer]", f"inline constexpr PortUNetVariant PortUNet{path}Layers[3][12] = {{"]
    return variants, extra + rows + ["};", ""]


# header: (hlsl, target, {name: defines}[, lines after them])
headers = {
    "WaveMatrixSelfTest.h": ("WaveMatrixSelfTest.hlsl", "cs_6_6", {"WaveMatrixSelfTest": "", "WaveMatrixSelfTestRdna3": "-DRDNA3=1"}),
    "PortCoarse.h": ("PortCoarse.hlsl", "cs_6_6", {
        "PortCoarseIn": "-DKIND=0", "PortCoarseHead": "-DKIND=3", "PortRepack6468": "-DKIND=10",
        "PortRepackConv": "-DKIND=11", "PortRepackParams": "-DKIND=12", "PortRepackHead": "-DKIND=13",
        "PortRepackHeadBias": "-DKIND=14", "PortRepack16432": "-DKIND=15", "PortRepackUNet": "-DKIND=16",
        "PortRepackUNetParams": "-DKIND=17",
    }),
    "PortRefine.h": ("PortRefine.hlsl", "cs_6_6", {
        "PortRefineInAgs": f"-DKIND=1 {ags}", "PortRefineHead": "-DKIND=3",
    }),
    "PortRefineDot.h": ("PortRefine.hlsl", "cs_6_6", {"PortRefineInDot": "-DKIND=0"}),
    "PortCudaCopy.h": ("PortCudaCopy.hlsl", "cs_6_0", {"PortCudaIn": "-DKIND=0", "PortCudaOut": "-DKIND=1"}),
    "PortConvAgs.h": ("PortConv.hlsl", "cs_6_6", port_convs("Ags")),
    "PortUNetUp.h": ("PortUNetUp.hlsl", "cs_6_6", {
        "PortUNetUp": "-DSKIP_TEX=0 -DQUAD=0", "PortUNetUpTex": "-DSKIP_TEX=1 -DQUAD=0",
        "PortUNetUpQuad": "-DSKIP_TEX=0 -DQUAD=1", "PortUNetUpTexQuad": "-DSKIP_TEX=1 -DQUAD=1",
    }),
    "XeFGFlowUp.h": ("XeFGFlowUp.hlsl", "cs_6_6", {"XeFGFlowUp": ""}),
    # GROUPED: the image passes with their reads asked for together, for the same image (NetworkPort::NewPasses). dxc 1.10 gives
    # the committed bytes of the image passes' headers, the AMD intrinsics' convs are dxc 1.9's
    "XeFGMotionMap.h": ("XeFGMotionMap.hlsl", "cs_6_0", {
        "XeFGMotionMap": "", "XeFGMotionMapInverted": "-DINVERTED=1",
        "XeFGMotionMapGrouped": "-DGROUPED=1", "XeFGMotionMapInvertedGrouped": "-DINVERTED=1 -DGROUPED=1"}),
    "XeFGStemMap.h": ("XeFGStemMap.hlsl", "cs_6_4", {
        "XeFGStemMap": "-DWHOLE=0", "XeFGStemMapWhole": "-DWHOLE=1",
        "XeFGStemMapGrouped": "-DWHOLE=0 -DGROUPED=1", "XeFGStemMapWholeGrouped": "-DWHOLE=1 -DGROUPED=1"}),
    "SharpBlend.h": ("SharpBlend.hlsl", "cs_6_4", {
        "SharpBlend": "-DHALF=0", "SharpBlendHalf": "-DHALF=1 -enable-16bit-types",
        "SharpBlendMap": "-DHALF=0 -DMAP=1", "SharpBlendMapHalf": "-DHALF=1 -DMAP=1 -enable-16bit-types",
        "SharpBlendMapWhole": "-DHALF=0 -DMAP=1 -DWHOLE=1",
        "SharpBlendMapWholeHalf": "-DHALF=1 -DMAP=1 -DWHOLE=1 -enable-16bit-types",
        "SharpBlendMapGrouped": "-DHALF=0 -DMAP=1 -DGROUPED=1",
        "SharpBlendMapHalfGrouped": "-DHALF=1 -DMAP=1 -DGROUPED=1 -enable-16bit-types",
        "SharpBlendMapWholeGrouped": "-DHALF=0 -DMAP=1 -DWHOLE=1 -DGROUPED=1",
        "SharpBlendMapWholeHalfGrouped": "-DHALF=1 -DMAP=1 -DWHOLE=1 -DGROUPED=1 -enable-16bit-types",
        "SharpBlendStill": "-DHALF=0 -DMAP=1 -DWHOLE=1 -DSTILL=1",
        "SharpBlendStillHalf": "-DHALF=1 -DMAP=1 -DWHOLE=1 -DSTILL=1 -enable-16bit-types",
        "SharpBlendStillGrouped": "-DHALF=0 -DMAP=1 -DWHOLE=1 -DGROUPED=1 -DSTILL=1",
        "SharpBlendStillHalfGrouped": "-DHALF=1 -DMAP=1 -DWHOLE=1 -DGROUPED=1 -DSTILL=1 -enable-16bit-types",
        "SharpBlendCentre": "-DHALF=0 -DMAP=1 -DWHOLE=1 -DCENTRE=1",
    }),
    "XeFGStillUi.h": ("XeFGStillUi.hlsl", "cs_6_0", {
        "XeFGStillUi": "-DPASS=0", "XeFGStillUiKnown": "-DPASS=1", "XeFGStillUiGrown": "-DPASS=2"}),
    "XeFGCentre.h": ("XeFGCentre.hlsl", "cs_6_0", {
        "XeFGCentre": "-DPASS=0", "XeFGCentreSums": "-DPASS=1", "XeFGCentreMoves": "-DPASS=2"}),
    "XeFGPanels.h": ("XeFGPanels.hlsl", "cs_6_0", {"XeFGPanels": "-DPASS=0", "XeFGPanelsFound": "-DPASS=1"}),
    "HalfInputs.h": ("HalfInputs.hlsl", "cs_6_0", {
        "HalfInputs": "", "HalfInputsUint": "-DUINT=1", "HalfInputsGrouped": "-DGROUPED=1", "HalfInputsUintGrouped": "-DUINT=1 -DGROUPED=1"}),
    "Distort.h": ("Distort.hlsl", "cs_6_0", {"Distort": "", "DistortUint": "-DUINT=1"}),
    "HdrConvert.h": ("HdrConvert.hlsl", "cs_6_0", {"HdrConvert": ""}),
    "XeFGSplatPadded.h": ("XeFGSplatPadded.hlsl", "cs_6_0", {"XeFGSplatPadded": ""}),
    "XeFGSplatPaddedInverted.h": ("XeFGSplatPadded.hlsl", "cs_6_0", {"XeFGSplatPaddedInverted": "-DINVERTED=1"}),
    "XeFGSplatPaddedQuarters.h": ("XeFGSplatPadded.hlsl", "cs_6_0", {
        "XeFGSplatPaddedQuarters": "-DQUARTERS=1", "XeFGSplatPaddedQuartersInverted": "-DQUARTERS=1 -DINVERTED=1"}),
    # Model 17
    "XeFGSplatPaddedCm.h": ("XeFGSplatPadded.hlsl", "cs_6_0", {
        "XeFGSplatPadded17": "-DROWS=16 -DCONSTANTS=b5 -DSPLAT=u8",
        "XeFGSplatPadded17Inverted": "-DROWS=16 -DCONSTANTS=b5 -DSPLAT=u8 -DINVERTED=1",
    }),
    "XeFGFlowScale.h": ("XeFGFlowScale.hlsl", "cs_6_0", {"XeFGFlowScale": ""}),
    "XeFGStemMapCm.h": ("XeFGStemMap.hlsl", "cs_6_4", {
        "XeFGStemMap17": "-DWHOLE=0 -DBUFFER=1", "XeFGStemMap17Whole": "-DWHOLE=1 -DBUFFER=1"}),
    "XeFGLastLayer.h": ("XeFGLastLayer.hlsl", "cs_6_4", {"XeFGLastLayer": ""}),
    "SharpBlendCm.h": ("SharpBlend.hlsl", "cs_6_4", {
        "SharpBlend17": "-DHALF=0 -DBUFFER=1", "SharpBlend17Half": "-DHALF=1 -DBUFFER=1 -enable-16bit-types",
        "SharpBlend17Map": "-DHALF=0 -DBUFFER=1 -DMAP=1", "SharpBlend17MapHalf": "-DHALF=1 -DBUFFER=1 -DMAP=1 -enable-16bit-types",
        "SharpBlend17MapWhole": "-DHALF=0 -DBUFFER=1 -DMAP=1 -DWHOLE=1",
        "SharpBlend17MapWholeHalf": "-DHALF=1 -DBUFFER=1 -DMAP=1 -DWHOLE=1 -enable-16bit-types",
    }),
    "PortUNetAgs.h": ("PortUNetConv.hlsl", "cs_6_6", *unet_convs("Ags")),
    "PortConvAgsEarly.h": ("PortConv.hlsl", "cs_6_6", *early_convs()),
    "PortUNetAgsEarly.h": ("PortUNetConv.hlsl", "cs_6_6", *unet_convs("AgsEarly", configs_of="Ags", early=ags_early)),
}
for layout, defines in rdna3_defines.items():
    headers.update({
        f"PortConv{layout}.h": ("PortConv.hlsl", "cs_6_6", port_convs(layout, defines)),
        f"PortRefine{layout}.h": ("PortRefine.hlsl", "cs_6_6", {f"PortRefineIn{layout}": f"-DKIND=1 {ags} {defines}"}),
        f"PortUNet{layout}.h": ("PortUNetConv.hlsl", "cs_6_6", *unet_convs(layout, " " + defines, "AgsRdna3")),
    })



plain_array = re.compile(r"(alignas\(4\) )?inline constexpr uint8_t (\w+)\[\] = \{\n(.*?)\n\};", re.S)


def hex_bytes(text):
    return bytes(int(b, 16) for b in re.findall(r"0x([0-9A-F]{2})", text))


def hex_lines(data):
    return ["\t" + ", ".join(f"0x{b:02X}" for b in data[i:i + 24]) + "," for i in range(0, len(data), 24)]


def read_blobs(header):
    """The blobs of a written header by array name, in its order"""
    text = open(os.path.join(here, header)).read()
    return {name: hex_bytes(body) for _, name, body in plain_array.findall(text)}


def write_header(header, lines):
    open(os.path.join(here, header), "w", newline="\n").write("\n".join(lines))
    print("wrote", os.path.join(here, header))


def array(name, data, comment=None, aligned=False):
    lines = [f"// {comment}"] if comment else []
    lines.append(f"{'alignas(4) ' if aligned else ''}inline constexpr uint8_t {name}[] = {{")
    return lines + hex_lines(data) + ["};", ""]


# The cooperative matrix kernels for AMD's other layout (RDNA3, see PortMatrix.glsl) take the first one's tile
# configurations; "Rdna3Emu" ones get that layout's elements by shuffles, to check them on a GPU with the first
coop_layouts = {"": "", "Rdna3": "-DRDNA3=1", "Rdna3Emu": "-DRDNA3=1 -DEMULATE_RDNA3=1"}


def unet_rs(d):
    """The root signature of a U-Net conv kernel for Vulkan with defines d (strings)"""
    rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), SRV(t3), UAV(u0)"
    if d["IN_TEX"] == "1" or d["SKIP_TEX"] == "1":
        rs += ", DescriptorTable(SRV(t4))"
    elif d["UP"] == "1":
        rs += ", UAV(u2)"
    if d["OUT_TEX"] == "1":
        rs += ", DescriptorTable(UAV(u3))"
    return rs


def coop_header(layout=""):
    """PortCoop<layout>.h: the port's cooperative matrix kernels for D3D12OnVk as SPIR-V, each with the serialized root
    signature its bindings are written against (binding N is root parameter N). Tile configurations: the AMD
    intrinsics', whose register layout the cooperative matrices of the same GPUs have. A layout's header only has the
    kernels that read an accumulator's elements, and takes the root signatures from PortCoop.h"""
    path, extra = f"Coop{layout}", coop_layouts[layout]
    convs, unet_of = (coop_convs[""], "Coop") if not layout else (coop_convs["Rdna3"], "CoopRdna3")
    conv_rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0)"
    layers = {**port_layers, **{layer: defines for layer, (defines, _) in refine_configs.items()}}
    kernels = {f"PortConv{path}{layer}{size}": ("PortConv.comp",
                                                 f"{coop_conv_defines(layers[layer], config)} {extra}".rstrip(), conv_rs)
               for layer, configs in convs.items() for size, config in zip(port_configs, configs)}
    kernels[f"PortRefineIn{path}"] = ("PortRefineIn.comp", extra, "RootConstants(num32BitConstants=16, b0), "
                                      "DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), SRV(t2), SRV(t3), UAV(u0)")
    unet, table = unet_convs(path, configs_of=unet_of)
    for name, defines in unet.items():
        rs = unet_rs(dict(x[2:].split("=") for x in defines.split()))
        defines = " ".join(x for x in defines.split() if "LINALG" not in x and "KSPLIT" not in x)
        kernels[name] = ("PortUNetConv.comp", f"{defines} {extra}".rstrip(), rs)
    # The same for every layout
    up_rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0)"
    shared = {"PortUNetUpCoop": ("PortUNetUp.comp", "-DSKIP_TEX=0", up_rs),
              "PortUNetUpTexCoop": ("PortUNetUp.comp", "-DSKIP_TEX=1", up_rs + ", DescriptorTable(SRV(t2))"),
              "PortUNetUpQuadCoop": ("PortUNetUp.comp", "-DSKIP_TEX=0 -DQUAD=1", up_rs),
              "PortUNetUpTexQuadCoop": ("PortUNetUp.comp", "-DSKIP_TEX=1 -DQUAD=1", up_rs + ", DescriptorTable(SRV(t2))"),
              "PortMatrixSelfTest": ("PortMatrixSelfTest.comp", "", "UAV(u0)")}
    # PortCoop.h has every U-Net layer's root signature, its up input fused or not: the other layouts' kernels and the
    # dot product kernels (PortDot.h) take theirs from there, whichever tiles PortCoop.h's own kernels have
    unet_all = [unet_rs({"IN_TEX": str(int(i == 0)), "UP": str(int(up)), "SKIP_TEX": str(int(up and i == 11)),
                         "OUT_TEX": str(int(i == 11))})
                for i, (_, _, kind, _) in enumerate(unet_layers) for up in ((0, 1) if kind == "up" else (0,))]
    if not layout:
        signatures = {rs: f"PortCoopRootSignature{i}" for i, rs in
                      enumerate(dict.fromkeys([k[2] for k in {**kernels, **shared}.values()] + unet_all))}
    else:
        coop = open(os.path.join(here, "PortCoop.h")).read()
        signatures = {rs: re.search(rf"// {re.escape(rs)}\ninline constexpr uint8_t (\w+)\[\]", coop).group(1)
                      for rs in dict.fromkeys(k[2] for k in kernels.values())}
    if not layout:
        kernels.update(shared)

    out = ["// Generated by build.py from PortConv.comp, PortRefineIn.comp, PortUNetConv.comp, PortUNetUp.comp and",
           "// PortMatrixSelfTest.comp, don't edit", "#pragma once", "#include <cstddef>", "#include <cstdint>", ""]
    if layout:
        out[1:2] = ["// PortUNetConv.comp for the layout PortMatrix.glsl calls RDNA3, don't edit"]
        out[5:5] = ['#include "PortCoop.h"']
    # Kernels with the same code are one array: the ones whose defines only differ in what their code doesn't use, and
    # a layout's that don't read their own elements, which PortCoop.h has
    seen = {}
    if layout:
        for known, data in read_blobs("PortCoop.h").items():
            seen.setdefault(data, known)
    with tempfile.TemporaryDirectory() as tmp:
        for rs, signature in signatures.items() if not layout else ():
            src, blob = os.path.join(tmp, "rs.hlsl"), os.path.join(tmp, "rs.bin")
            open(src, "w").write(f'#define RS "{rs}"\n')
            subprocess.run(["dxc", "-nologo", "-T", "rootsig_1_1", "-E", "RS", "-Fo", blob, src], check=True)
            out += array(signature, open(blob, "rb").read(), rs)
        for name, (comp, defines, rs) in kernels.items():
            spv = os.path.join(tmp, "cs.spv")
            subprocess.run(["glslang", "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", "-I" + here] + defines.split()
                           + ["-o", spv, os.path.join(here, comp)], check=True)
            # A quarter of the size: the kernels repeat their statements per matrix
            subprocess.run(["spirv-opt", "-O", spv, "-o", spv], check=True)
            data = open(spv, "rb").read()
            if data in seen:
                out += [f"// {comp} {defines}".rstrip(), f"inline constexpr auto& {name} = {seen[data]};", ""]
            else:
                seen[data] = name
                out += array(name, data, f"{comp} {defines}".rstrip(), True)
    out += ["// A kernel's root signature"]
    if not layout:
        out += ["struct PortCoopKernel { const uint8_t* blob; const uint8_t* rootSignature; size_t size; };"]
    out += [f"inline constexpr PortCoopKernel Port{path}Kernels[] = {{"]
    out += [f"\t{{ {name}, {signatures[rs]}, sizeof({signatures[rs]}) }}," for name, (_, _, rs) in kernels.items()]
    out += ["};", "", "// A 3x3 conv kernel and the defines its dispatch depends on"]
    if not layout:
        out += ["struct PortCoopConv { const uint8_t* blob; size_t size; uint32_t MT, NT, WAVES, KSPLIT; };", ""]
    out += ["// [In224, Stride2In112, In64, Stride2In32][1080p, 1440p, 4K]", f"inline constexpr PortCoopConv Port{path}Convs[4][3] = {{"]
    for layer in ("In224", "Stride2In112", "In64", "Stride2In32"):
        row = []
        for size, config in zip(port_configs, convs[layer]):
            d = dict(x[2:].split("=") for x in coop_conv_defines(layers[layer], config).split())
            name = f"PortConv{path}{layer}{size}"
            row.append(f"{{ {name}, sizeof({name}), {d['MT']}, {d['NT']}, {d['WAVES']}, {d['KSPLIT']} }}")
        out.append("\t{ " + ", ".join(row) + " },")
    out += ["};", ""] + table
    write_header(f"PortCoop{layout}.h", out)
# For AMD's own Vulkan driver (LLPC in PortConvDot.comp), subgroups of 32, at every resolution but In64's, measured on an RX 9070
# XT with AMDVLK 2025.Q2.1. Between equals the code for RDNA2 decided (amdllpc of RGA 2.13, gfx1032): fewer loads and registers
dot_convs_llpc = {
    "In224": ["16/1/6/3"] * 3, "Stride2In112": ["8/1/3/3"] * 3, "In64": ["8/1/2/1", "16/1/2/1uf", "16/1/2/1uf"],
    "Stride2In32": ["8/1/2/1"] * 3,
}
unet_dot_configs_llpc = "o16w4P o16w4 o16w4O2 o16w4O2 o16w4B4P o16w4B2P o16w4B2P o16w4O2P o16w4P Fo16p4w4t32 o16p2w4 Fo16p4w4t16"
# What unrolls their loops ahead of LLPC and takes the arrays apart, without what runs out of memory in -O
llpc_passes = """--target-env=vulkan1.3 --inline-entry-points-exhaustive --eliminate-dead-branches --merge-return
    --inline-entry-points-exhaustive --ssa-rewrite --ccp --loop-unroll --eliminate-dead-branches --simplify-instructions
    --scalar-replacement=0 --ssa-rewrite --ccp --simplify-instructions --eliminate-dead-code-aggressive
    --redundancy-elimination --cfg-cleanup --eliminate-dead-code-aggressive""".split()


def dot_conv_pick(layer, config, lanes):
    """A layer of dot_layers' config of dot_convs -> its kernel's defines and the rest of its PortDotConv"""
    numbers, flags = re.fullmatch(r"([\d/]+)(.*)", config).groups()
    oc, px, waves, ksplit = map(int, numbers.split("/"))
    cin, cout, stride = dot_layers[layer]
    defines = (f"-DCIN={cin} -DCOUT={cout} -DSTRIDE={stride} -DLANES={lanes} -DOC={oc} -DPX={px} "
               f"-DWAVES={waves} -DKSPLIT={ksplit}")
    defines += " -DUNROLL_TAPS=1" * ("u" in flags) + " -DPIN=0" * ("f" in flags)
    return defines, f"{oc}, {px}, {lanes}, {waves}, {ksplit}"


def unet_dot_pick(i, config, lanes):
    """U-Net layer i's config of unet_dot_configs -> its kernel's defines and the rest of its PortUNetDotVariant"""
    c = {k: int(v) for k, v in re.findall(r"([opwBOt])(\d+)", config)}
    fused, patch = config.startswith("F"), "P" in config
    oc, px, waves, bsplit, osplit = (c.get(k, 1) for k in "opwBO")
    tw = c.get("t", 0)
    cin, cout, kind, lo = unet_layers[i]
    d = {"CIN": cin, "COUT": cout, "POOL": int(kind == "pool"), "IN_TEX": int(i == 0), "OUT_TEX": int(i == 11),
         "UP": int(fused), "SKIP_TEX": int(fused and i == 11), "LO": lo, "LANES": lanes, "OC": oc, "PX": px,
         "WAVES": waves, "BSPLIT": bsplit, "OSPLIT": osplit, "PATCH": int(patch), "TW": tw}
    if "k" in config:
        d["PACKED"] = 1
    return d, f"{oc}, {px}, {lanes}, {waves}, {osplit}, {bsplit}, {tw}, {str(patch).lower()}, {str(fused).lower()}"


def dot_header():
    """PortDot.h: the port's 3x3 convs and U-Net convs on int8 dot products for D3D12OnVk as SPIR-V, written against
    the cooperative matrix kernels' root signatures (PortCoop.h's), and the tables NetworkPort.cpp dispatches them by:
    per kernel the defines its group count depends on, LANES being the subgroup size its pipeline needs.
    PortDotRdna2.h: the same tables for RDNA2, with the kernels that PortDot.h doesn't have. PortDotLlpc.h: the ones for
    AMD's own Vulkan driver"""
    coop = open(os.path.join(here, "PortCoop.h")).read()
    signature = lambda rs: re.search(rf"// {re.escape(rs)}\ninline constexpr uint8_t (\w+)\[\]", coop).group(1)
    out = ["// Generated by build.py from PortConvDot.comp and PortUNetConvDot.comp, don't edit", "#pragma once",
           "#include <cstddef>", "#include <cstdint>", '#include "PortCoop.h"', ""]
    seen, compiled, kernels = {}, {}, []

    def kernel(comp, defines, lanes, name, rs, passes=("-O",)):
        """The kernel's array name. Kernels with the same code and subgroup size are one array: the subgroup size of a
        pipeline is the one of its array's table entries"""
        nonlocal out
        if (comp, defines) in compiled:
            return compiled[comp, defines]
        spv = os.path.join(tmp, "cs.spv")
        subprocess.run(["glslang", "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", "-I" + here] + defines.split()
                       + ["-o", spv, os.path.join(here, comp)], check=True)
        if passes:
            subprocess.run(["spirv-opt", *passes, spv, "-o", spv], check=True)
        data = (lanes, open(spv, "rb").read())
        if data in seen:
            out += [f"// {comp} {defines}", f"inline constexpr auto& {name} = {seen[data]};", ""]
        else:
            seen[data] = name
            kernels.append((name, signature(rs)))
            out += array(name, data[1], f"{comp} {defines}", True)
        compiled[comp, defines] = name
        return name

    def conv_row(layer, configs, lanes, prefix, llpc=False):
        row = []
        for size, config in zip(port_configs, configs):
            defines, entry = dot_conv_pick(layer, config, lanes)
            defines += " -DLLPC=1" * llpc
            name = kernel("PortConvDot.comp", defines, lanes, f"{prefix}{layer}{size}",
                          "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0)",
                          llpc_passes if llpc else ("-O",))
            row.append(f"{{ {name}, sizeof({name}), {entry} }}")
        return row

    def unet_row(configs, lanes, prefix, llpc=False):
        row = []
        for i, config in enumerate(configs):
            d, entry = unet_dot_pick(i, config, lanes)
            defines = " ".join(f"-D{k}={v}" for k, v in d.items()) + " -DLLPC=1" * llpc
            # Without spirv-opt: it runs out of memory (over 8 GB) on the PATCH variants, and the driver
            # unrolls the loops itself, so the others' code is no better with it
            unet_names = [n for (comp, _), n in compiled.items() if comp == "PortUNetConvDot.comp"]
            name = kernel("PortUNetConvDot.comp", defines, lanes, f"{prefix}_{len(unet_names)}",
                          unet_rs({k: str(v) for k, v in d.items()}), llpc_passes if llpc else ())
            row.append(f"{{ {name}, sizeof({name}), {entry} }}")
        return row

    convs, unet = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for lanes, wave in ((32, 0), (64, 1)):
            rows = []
            for layer in dot_layers:
                rows.append("\t\t{ " + ", ".join(conv_row(layer, dot_convs[layer][wave], lanes, f"PortConvDot{lanes}")) + " },")
            convs += ["\t{"] + rows + ["\t},"]

            rows = []
            for configs in unet_dot_configs[lanes]:
                rows.append("\t\t{ " + ", ".join(unet_row(configs.split(), lanes, f"PortUNetDot{lanes}")) + " },")
            unet += ["\t{"] + rows + ["\t},"]
        base, out, base_kernels, kernels = out, [], kernels, []
        convs_rdna2 = ["\t{ " + ", ".join(conv_row(layer, dot_convs_rdna2[layer], 32, "PortConvDotRdna2")) + " },"
                       for layer in dot_layers]
        unet_rdna2 = []
        for size, configs in enumerate(unet_dot_configs[32]):
            picks = [unet_dot_configs_rdna2[size].get(i, config) for i, config in enumerate(configs.split())]
            unet_rdna2.append("\t{ " + ", ".join(unet_row(picks, 32, "PortUNetDotRdna2")) + " },")
        up_rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0)"
        kernel("PortUNetUp.comp", "-DSKIP_TEX=0 -DPACKED=1", 0, "PortUNetUpPacked", up_rs)
        kernel("PortUNetUp.comp", "-DSKIP_TEX=1 -DPACKED=1", 0, "PortUNetUpTexPacked", up_rs + ", DescriptorTable(SRV(t2))")
        rdna2, out, rdna2_kernels, kernels = out, [], kernels, []
        convs_llpc = ["\t{ " + ", ".join(conv_row(layer, dot_convs_llpc[layer], 32, "PortConvDotLlpc", True)) + " },"
                      for layer in dot_layers]
        unet_llpc = ["\t" + x + "," for x in unet_row(unet_dot_configs_llpc.split(), 32, "PortUNetDotLlpc", True)]
        llpc, out, llpc_kernels, kernels = out, base, kernels, base_kernels
    out += ["// A kernel's root signature", "inline constexpr PortCoopKernel PortDotKernels[] = {"]
    out += [f"\t{{ {name}, {rs}, sizeof({rs}) }}," for name, rs in kernels]
    out += ["};", "", "// A 3x3 conv kernel on dot products and the defines its dispatch depends on, LANES its subgroup size",
            "struct PortDotConv { const uint8_t* blob; size_t size; uint32_t OC, PX, LANES, WAVES, KSPLIT; };", "",
            "// [subgroups of 32, of 64][In224, Stride2In112, In64, Stride2In32][1080p, 1440p, 4K]",
            "inline constexpr PortDotConv PortDotConvs[2][4][3] = {"] + convs + ["};", ""]
    out += ["// A U-Net conv kernel on dot products and the defines its dispatch depends on (PortUNetConvDot.comp), LANES",
            "// its subgroup size; fused: the up layer's input computed in the conv",
            "struct PortUNetDotVariant { const uint8_t* blob; size_t size; uint32_t OC, PX, LANES, WAVES, OSPLIT, BSPLIT, TW; "
            "bool patch, fused; };", "",
            "// [subgroups of 32, of 64][1080p, 1440p, 4K][layer]",
            "inline constexpr PortUNetDotVariant PortUNetDotLayers[2][3][12] = {"] + unet + ["};", ""]
    write_header("PortDot.h", out)
    out = ["// Generated by build.py from PortConvDot.comp, PortUNetConvDot.comp and PortUNetUp.comp, don't edit",
           "#pragma once", '#include "PortDot.h"', ""] + rdna2
    out += ["// A kernel's root signature", "inline constexpr PortCoopKernel PortDotRdna2Kernels[] = {"]
    out += [f"\t{{ {name}, {rs}, sizeof({rs}) }}," for name, rs in rdna2_kernels]
    out += ["};", "", "// As PortDotConvs[0] and PortUNetDotLayers[0], for RDNA2 on RADV",
            "inline constexpr PortDotConv PortDotRdna2Convs[4][3] = {"] + convs_rdna2 + ["};", "",
            "inline constexpr PortUNetDotVariant PortUNetDotRdna2Layers[3][12] = {"] + unet_rdna2 + ["};", ""]
    write_header("PortDotRdna2.h", out)
    out = ["// Generated by build.py from PortConvDot.comp and PortUNetConvDot.comp, don't edit",
           "#pragma once", '#include "PortDot.h"', ""] + llpc
    out += ["// A kernel's root signature", "inline constexpr PortCoopKernel PortDotLlpcKernels[] = {"]
    out += [f"\t{{ {name}, {rs}, sizeof({rs}) }}," for name, rs in llpc_kernels]
    out += ["};", "", "// As PortDotConvs[0], for AMD's own Vulkan driver", "inline constexpr PortDotConv PortDotLlpcConvs[4][3] = {"]
    out += convs_llpc + ["};", "", "// As PortUNetDotLayers[0], at every resolution",
                         "inline constexpr PortUNetDotVariant PortUNetDotLlpcLayers[12] = {"] + unet_llpc + ["};", ""]
    write_header("PortDotLlpc.h", out)


def hash_header():
    """PortTensorHash.h: the comparison of what the kernel sets write (NetworkPort.cpp's CompareSets)"""
    coop = open(os.path.join(here, "PortCoop.h")).read()
    out, kernels = ["// Generated by build.py from PortTensorHash.comp, don't edit", "#pragma once", '#include "PortCoop.h"', ""], []
    for name, tex, rs in (("PortTensorHash", 0, "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0)"),
                          ("PortTextureHash", 1, unet_rs({"IN_TEX": "0", "SKIP_TEX": "0", "UP": "0", "OUT_TEX": "1"}))):
        with tempfile.TemporaryDirectory() as tmp:
            spv = os.path.join(tmp, "a.spv")
            subprocess.run(["glslang", "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", f"-DTEX={tex}", "-o", spv,
                            os.path.join(here, "PortTensorHash.comp")], check=True)
            subprocess.run(["spirv-opt", "-O", spv, "-o", spv], check=True)
            out += array(name, open(spv, "rb").read(), None, True)
        kernels.append((name, re.search(rf"// {re.escape(rs)}\ninline constexpr uint8_t (\w+)\[\]", coop).group(1)))
    out += ["inline constexpr PortCoopKernel PortTensorHashKernels[] = {"]
    out += [f"\t{{ {name}, {rs}, sizeof({rs}) }}," for name, rs in kernels] + ["};", ""]
    write_header("PortTensorHash.h", out)


# The U-Net's layers with fewer products (PortUNetProducts.comp): layer: threads, pixels tall per thread, what a pooled thread's
# two rows (or a strip's) are to the driver, 1 one after another, for speed, or 2 a loop, for fewer registers. The fork's picks for
# RADV, "measured on Navi 22" by its author, without figures
product_layers = {0: (32, 1, 1), 1: (32, 1, 1), 2: (32, 1, 2), 7: (128, 1, 1), 9: (64, 2, 2), 10: (64, 2, 1), 11: (128, 2, 1)}


def product_template(i):
    """Layer i's kernel with a made up weight for every product, where Products.h puts XeFG's. From Valarck's fork,
    build_unet_products.py"""
    cin, cout, kind, lo = unet_layers[i]
    threads, tall, control = product_layers[i]
    sums = ["LESS(a0[{w}], a2[{w}])", "LESS(a1[{w}], a3[{w}])", "PLUS(a1[{w}], a2[{w}])", "LESS(a2[{w}], a1[{w}])"]
    code, mark = [], 0x5E000000  # Products.h's Mark
    for b in range(cin // 16):
        for t in range(3):
            code += ["{"] + [f"INPUT({k}, {t}, {b})" for k in range(4)]
            for m in range(4):
                for w in range(4):
                    code.append(f"{{ const int x = {sums[m].format(w=w)};"
                                + "".join(f" ADD({m}, {j}, {mark + j})" for j in range(16)) + " }")
                    mark += 16
            code.append("}")
    defines = dict(CIN=cin, POOL=int(kind == "pool"), UP=int(kind == "up"), IN_TEX=int(i == 0), OUT_TEX=int(i == 11), LO=lo,
                   PH=tall, THREADS=threads)
    with tempfile.TemporaryDirectory() as tmp:
        source, spv = os.path.join(tmp, "a.comp"), os.path.join(tmp, "a.spv")
        open(source, "w").write(open(os.path.join(here, "PortUNetProducts.comp")).read().replace("//PRODUCTS", "\n".join(code)))
        subprocess.run(["glslang", "-V", "--quiet", "--target-env", "vulkan1.3", "-g0"]
                       + [f"-D{k}={v}" for k, v in defines.items()] + ["-o", spv, source], check=True)
        # Every sum one instruction after another, which Products.h goes by. The rows' loop stays
        subprocess.run(["spirv-opt", "--target-env=vulkan1.3", "--strip-debug", "--inline-entry-points-exhaustive", "--loop-unroll",
                        "--scalar-replacement=0", "--ssa-rewrite", "-O", spv, "-o", spv], check=True)
        data = open(spv, "rb").read()
        words, at, found = list(struct.unpack(f"<{len(data) // 4}I", data)), 5, 0
        while at < len(words):
            if words[at] & 0xFFFF == 246 and words[at + 3] == 2:  # OpLoopMerge, the loop that asked to stay
                words[at + 3], found = control, found + 1
            at += words[at] >> 16
        assert found == 1, found
        open(spv, "wb").write(struct.pack(f"<{len(words)}I", *words))
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", spv], check=True)
    return words


def products_header():
    """PortUNetProducts.h: the templates and what NetworkPort.cpp dispatches them by"""
    coop = open(os.path.join(here, "PortCoop.h")).read()
    out = ["// Generated by build.py from PortUNetProducts.comp, don't edit", "#pragma once", "#include <cstdint>", "#include <span>",
           '#include "PortCoop.h"', ""]
    entries = []
    for i, (threads, tall, _) in product_layers.items():
        cin, cout, kind, _ = unet_layers[i]
        words = product_template(i)
        out += [f"inline constexpr uint32_t PortUNetProducts{i}[] = {{"]
        out += ["\t" + ",".join(map(str, words[k:k + 24])) + "," for k in range(0, len(words), 24)] + ["};", ""]
        rs = unet_rs({"IN_TEX": str(int(i == 0)), "SKIP_TEX": str(int(i == 11)), "UP": str(int(kind == "up")), "OUT_TEX": str(int(i == 11))})
        signature = re.search(rf"// {re.escape(rs)}\ninline constexpr uint8_t (\w+)\[\]", coop).group(1)
        wide, high = (32, threads // 16 * tall) if kind == "up" else (8 if kind == "pool" else 16, threads // 8 * tall)
        entries.append(f"\t{{ {i}, {cin}, {cout}, {wide}, {high}, PortUNetProducts{i}, {signature} }},")
    out += ["// wide, tall: the output pixels of a group", "struct PortUNetProduct", "{", "\tuint32_t layer, cin, cout, wide, tall;",
            "\tstd::span<const uint32_t> code;", "\tstd::span<const uint8_t> rootSignature;", "};",
            "inline constexpr PortUNetProduct PortUNetProducts[] = {"] + entries + ["};", ""]
    write_header("PortUNetProducts.h", out)


def dxil(target, hlsl, defines):
    """hlsl compiled with defines, the DXIL container's bytes"""
    with tempfile.TemporaryDirectory() as tmp:
        blob = os.path.join(tmp, "cs.dxil")
        subprocess.run(["dxc", "-nologo", "-T", target, "-E", "main", "-O3", "-HV", "2021", "-Qstrip_debug",
                        "-Qstrip_reflect"] + defines.split() + ["-Fo", blob, os.path.join(here, hlsl)], check=True)
        return open(blob, "rb").read()


def dot_dxil_header():
    """PortDotDxil.h: PortDot.h's kernels as DXIL for D3D12 (PortConvDot.hlsl and PortUNetConvDot.hlsl, Shader Model 6.6
    with the wave size and root signature in the blob) and their tables, in PortDot.h's structs. The same picks but
    unet_dot_dxil_configs'. Kernels with the same code are one array. dxc takes up to a minute for one, so they're
    compiled 8 at a time"""
    jobs = {}  # (hlsl, defines): array name, in the order of the tables
    convs, unet = [], []
    for lanes, wave in ((32, 0), (64, 1)):
        rows = []
        for layer, (cin, cout, stride) in dot_layers.items():
            row = []
            for size, config in zip(port_configs, dot_convs[layer][wave]):
                oc, px, waves, ksplit = map(int, config.split("/"))
                defines = (f"-DCIN={cin} -DCOUT={cout} -DSTRIDE={stride} -DLANES={lanes} -DOC={oc} -DPX={px} "
                           f"-DWAVES={waves} -DKSPLIT={ksplit}")
                name = jobs.setdefault(("PortConvDot.hlsl", defines), f"PortConvDotDxil{lanes}{layer}{size}")
                row.append(f"{{ {name}, sizeof({name}), {oc}, {px}, {lanes}, {waves}, {ksplit} }}")
            rows.append("\t\t{ " + ", ".join(row) + " },")
        convs += ["\t{"] + rows + ["\t},"]

        rows = []
        for size, configs in enumerate(unet_dot_configs[lanes]):
            row = []
            for i, config in enumerate(configs.split()):
                d, entry = unet_dot_pick(i, unet_dot_dxil_configs.get((lanes, size, i), config), lanes)
                defines = " ".join(f"-D{k}={v}" for k, v in d.items())
                count = sum(hlsl == "PortUNetConvDot.hlsl" for hlsl, _ in jobs)
                name = jobs.setdefault(("PortUNetConvDot.hlsl", defines), f"PortUNetDotDxil{lanes}_{count}")
                row.append(f"{{ {name}, sizeof({name}), {entry} }}")
            rows.append("\t\t{ " + ", ".join(row) + " },")
        unet += ["\t{"] + rows + ["\t},"]

    with ThreadPoolExecutor(8) as pool:
        blobs = list(pool.map(lambda job: dxil("cs_6_6", *job), jobs))

    out = ["// Generated by build.py from PortConvDot.hlsl and PortUNetConvDot.hlsl, don't edit", "#pragma once",
           "#include <cstdint>", '#include "PortDot.h"', ""]
    seen = {}
    for ((hlsl, defines), name), data in zip(jobs.items(), blobs):
        out.append(f"// {hlsl} {defines}")
        if data in seen:
            out += [f"inline constexpr auto& {name} = {seen[data]};", ""]
            continue
        seen[data] = name
        out += array(name, data)
    out += ["// [subgroups of 32, of 64][In224, Stride2In112, In64, Stride2In32][1080p, 1440p, 4K]",
            "inline constexpr PortDotConv PortDotDxilConvs[2][4][3] = {"] + convs + ["};", ""]
    out += ["// [subgroups of 32, of 64][1080p, 1440p, 4K][layer]",
            "inline constexpr PortUNetDotVariant PortUNetDotDxilLayers[2][3][12] = {"] + unet + ["};", ""]
    write_header("PortDotDxil.h", out)


if sys.argv[1:2] == ["--extract"]:
    os.makedirs(sys.argv[3], exist_ok=True)
    for name, data in read_blobs(sys.argv[2]).items():
        open(os.path.join(sys.argv[3], name + ".bin"), "wb").write(data)
    sys.exit()

only = sys.argv[1:]
for layout in coop_layouts:
    if not only or f"PortCoop{layout}.h" in only:
        coop_header(layout)
# PortDot.h names PortCoop.h's root signatures, whose numbers follow PortCoop.h's kernels
if not only or {"PortDot.h", "PortDotRdna2.h", "PortDotLlpc.h", "PortCoop.h"} & set(only):
    dot_header()
if not only or "PortTensorHash.h" in only:
    hash_header()
if not only or "PortDotDxil.h" in only:
    dot_dxil_header()
if not only or "PortUNetProducts.h" in only or "PortCoop.h" in only:
    products_header()
for header, (hlsl, target, variants, *extra) in headers.items():
    if only and header not in only:
        continue
    out = [f"// Generated by build.py from {hlsl}, don't edit", "#pragma once", "#include <cstdint>", ""]
    for name, defines in variants.items():
        data = dxil(target, hlsl, defines)
        out.append(f"// {defines}")
        out += array(name, data)
    out += extra[0] if extra else []
    write_header(header, out)
