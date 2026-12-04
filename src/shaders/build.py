"""Compiles the dll's own shaders into headers: python src/shaders/build.py. The cs_6_6 shaders need dxc on PATH (e.g.
the Vulkan SDK's), the Shader Model 6.10 LinAlg ones DXC 1.10.2611 or newer in DXC_SM610 (path to its dxc.exe). The
headers are committed, so building the dll doesn't need dxc."""
import os, subprocess, sys, tempfile

here = os.path.dirname(os.path.abspath(__file__))
sm610 = os.environ.get("DXC_SM610")

# The port's 3x3 convs of the coarse flow net, per size class of its 1/64 tensors (see NetworkPort.cpp): small ones
# split K over 3 waves, measured best per output resolution on an RX 9070 XT (1080p, 1440p, 4K)
port_configs = {
    "Small": ("-DMT=2 -DNT=2 -DWAVES=6 -DKSPLIT=3", "-DMT=2 -DNT=2 -DWAVES=6 -DKSPLIT=3"),
    "Medium": ("-DMT=1 -DNT=2 -DWAVES=4 -DKSPLIT=1", "-DMT=1 -DNT=2 -DWAVES=4 -DKSPLIT=1"),
    "Large": ("-DMT=2 -DNT=2 -DWAVES=8 -DKSPLIT=1", "-DMT=2 -DNT=2 -DWAVES=2 -DKSPLIT=1"),  # AGS, LinAlg
}
port_layers = {
    "Stride2In112": "-DCIN=112 -DCOUT=224 -DSTRIDE=2 -DBATCH=3",
    "In224": "-DCIN=224 -DCOUT=224 -DSTRIDE=1 -DBATCH=2",
}
# The refinement flow net's: 20336 (stride 2, 32 -> 64) and 20832 (64 -> 64) per size class of its 1/16 tensors,
# (AGS, LinAlg) measured best at 1080p, 1440p, 4K
refine_configs = {
    "Stride2In32": ("-DCIN=32 -DCOUT=64 -DSTRIDE=2 -DBATCH=2", {
        "Small": ("-DMT=2 -DNT=1 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=2"),
        "Medium": ("-DMT=2 -DNT=2 -DWAVES=2", "-DMT=2 -DNT=2 -DWAVES=2"),
        "Large": ("-DMT=1 -DNT=4 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=2"),
    }),
    "In64": ("-DCIN=64 -DCOUT=64 -DSTRIDE=1 -DBATCH=2", {
        "Small": ("-DMT=2 -DNT=1 -DWAVES=2", "-DMT=2 -DNT=1 -DWAVES=2"),
        "Medium": ("-DMT=2 -DNT=2 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=4"),
        "Large": ("-DMT=2 -DNT=2 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=2"),
    }),
}


# Kernels for the RDNA3 layout of AMD's wave matrices (src/shaders/AmdRdna3.hlsli) take the AMD intrinsics' (linalg 0)
# tile configurations; "Rdna3Emu" ones compute it with wave reads instead, to check them on any GPU
rdna3_defines = {"Rdna3": "-DRDNA3=1", "Rdna3Emu": "-DRDNA3=1 -DEMULATE_RDNA3=1"}


def port_convs(path, linalg, extra=""):
    variants = {f"PortConv{path}{layer}{size}": f"{defines} {configs[linalg]} -DLINALG={linalg} {extra}".rstrip()
                for layer, defines in port_layers.items() for size, configs in port_configs.items()}
    variants.update({f"PortConv{path}{layer}{size}": f"{defines} {configs[linalg]} -DKSPLIT=1 -DLINALG={linalg} {extra}".rstrip()
                     for layer, (defines, sizes) in refine_configs.items() for size, configs in sizes.items()})
    return variants


# The fusion U-Net's 12 convs in XeFG's order: input / output channels, kind, lower requant bound
unet_layers = [(16, 16, "pool", 0), (16, 32, "pool", 0), (32, 64, "pool", 0), (64, 128, "pool", 0), (128, 64, "conv", 0),
               (64, 64, "up", 0), (64, 32, "conv", -128), (32, 32, "up", 0), (32, 16, "conv", -128), (16, 16, "up", 0),
               (16, 16, "conv", -128), (16, 16, "up", 0)]
# MT/NT/WAVES/BATCH per layer, measured best on an RX 9070 XT at 1080p, 1440p, 4K output (dev/port/unet_sweep_*.txt);
# F: the up layer's input computed in the conv instead of PortUNetUp.hlsl's pass
unet_configs = {
    "Ags": [
        "2/1/2/1 2/2/4/1 2/1/2/3 2/1/2/3 1/1/2/3 2/2/2/2 2/1/2/3 4/1/2/3 1/1/2/2 2/1/8/3 2/1/2/3 4/1/8/3",
        "2/1/2/1 2/2/2/3 2/1/2/2 2/1/4/3 1/1/2/3 2/2/2/3 2/1/2/2 4/2/4/2 4/1/2/2 4/1/4/3 2/1/2/3 4/1/4/3",
        "2/1/2/1 2/2/4/1 2/2/2/2 2/1/4/3 2/1/2/3 4/4/2/2 4/2/2/2 4/2/4/1 2/1/8/3 4/1/2/3 4/1/4/3 F12/1/2/3",
    ],
    "LinAlg": [
        "2/1/2/3 2/1/2/3 2/2/2/1 2/1/2/3 1/1/2/3 2/2/2/2 2/1/2/3 1/2/4/3 1/1/2/1 2/1/2/3 2/1/2/3 1/1/2/3",
        "2/1/2/3 2/1/2/3 2/2/2/2 2/1/2/2 1/1/8/3 2/2/2/3 1/2/2/3 2/1/2/3 2/1/2/3 2/1/2/3 2/1/2/1 1/1/2/1",
        "2/1/2/3 2/1/8/1 2/2/2/2 2/1/8/3 1/2/2/2 2/2/2/2 1/2/8/2 2/2/2/2 2/1/8/3 2/1/4/3 2/1/2/3 1/1/2/3",
    ],
}


def unet_convs(path, linalg, extra="", configs_of=None):
    """The U-Net's kernels (one per distinct define set) and the table NetworkPort.cpp picks them from"""
    variants, rows = {}, []
    for configs in unet_configs[configs_of or path]:
        row = []
        for i, config in enumerate(configs.split()):
            fused = config.startswith("F")
            mt, nt, waves, batch = map(int, config.lstrip("F").split("/"))
            cin, cout, kind, lo = unet_layers[i]
            defines = (f"-DCIN={cin} -DCOUT={cout} -DPOOL={int(kind == 'pool')} -DIN_TEX={int(i == 0)} "
                       f"-DOUT_TEX={int(i == 11)} -DUP={int(fused)} -DSKIP_TEX={int(fused and i == 11)} -DLO={lo} "
                       f"-DLINALG={linalg} -DMT={mt} -DNT={nt} -DWAVES={waves} -DKSPLIT=1 -DBATCH={batch}{extra}")
            name = next((n for n, d in variants.items() if d == defines), f"PortUNet{path}{len(variants)}")
            variants[name] = defines
            row.append(f"{{ {name}, sizeof({name}), {mt}, {nt}, {waves}, {str(fused).lower()} }}")
        rows.append("	{ " + ", ".join(row) + " },")
    extra = ["#ifndef PORT_UNET_VARIANT", "#define PORT_UNET_VARIANT", "#include <cstddef>",
             "// A U-Net conv kernel and the defines its dispatch depends on",
             "struct PortUNetVariant { const uint8_t* blob; size_t size; uint32_t MT, NT, WAVES; bool fused; };",
             "#endif", "", "// [1080p, 1440p, 4K][layer]", f"inline constexpr PortUNetVariant PortUNet{path}Layers[3][12] = {{"]
    return variants, extra + rows + ["};", ""]


# header: (hlsl, target, dxc, {name: defines}[, lines after them])
headers = {
    "XeFGConvWmma.h": ("XeFGConvWmma.hlsl", "cs_6_6", "dxc", {
        "Conv224Clamp65536": "-DIN_TEXEL=2 -DOUT_TEXEL=2 -DCHUNKS=14 -DZGROUPS=28 -DCLAMP=65536",
        "Conv224Clamp131072": "-DIN_TEXEL=2 -DOUT_TEXEL=2 -DCHUNKS=14 -DZGROUPS=28 -DCLAMP=131072",
        # Many pixels and a short K: no K split, measured best from 720p to 4K
        "Conv64Clamp65536": "-DIN_TEXEL=4 -DOUT_TEXEL=4 -DCHUNKS=4 -DZGROUPS=4 -DCLAMP=65536 -DWAVES=2 -DKSPLIT=1",
        "Conv64Clamp131072": "-DIN_TEXEL=4 -DOUT_TEXEL=4 -DCHUNKS=4 -DZGROUPS=4 -DCLAMP=131072 -DWAVES=2 -DKSPLIT=1",
    }),
    "XeFGConvLinAlg.h": ("XeFGConvLinAlg.hlsl", "cs_6_10", sm610, {
        "LinAlgConv224Clamp65536": "-DIN_TEXEL=2 -DOUT_TEXEL=2 -DCHUNKS=14 -DZGROUPS=28 -DCLAMP=65536",
        "LinAlgConv224Clamp131072": "-DIN_TEXEL=2 -DOUT_TEXEL=2 -DCHUNKS=14 -DZGROUPS=28 -DCLAMP=131072",
        "LinAlgConv64Clamp65536": "-DIN_TEXEL=4 -DOUT_TEXEL=4 -DCHUNKS=4 -DZGROUPS=4 -DCLAMP=65536 -DWAVES=2 -DKSPLIT=1",
        "LinAlgConv64Clamp131072": "-DIN_TEXEL=4 -DOUT_TEXEL=4 -DCHUNKS=4 -DZGROUPS=4 -DCLAMP=131072 -DWAVES=2 -DKSPLIT=1",
    }),
    "WaveMatrixSelfTest.h": ("WaveMatrixSelfTest.hlsl", "cs_6_6", "dxc", {"WaveMatrixSelfTest": "", "WaveMatrixSelfTestRdna3": "-DRDNA3=1"}),
    "PortCoarse.h": ("PortCoarse.hlsl", "cs_6_6", "dxc", {
        "PortCoarseIn": "-DKIND=0", "PortCoarseHead": "-DKIND=3", "PortRepack6468": "-DKIND=10",
        "PortRepackConv": "-DKIND=11", "PortRepackParams": "-DKIND=12", "PortRepackHead": "-DKIND=13",
        "PortRepackHeadBias": "-DKIND=14", "PortRepack16432": "-DKIND=15", "PortRepackUNet": "-DKIND=16",
        "PortRepackUNetParams": "-DKIND=17",
    }),
    "PortRefine.h": ("PortRefine.hlsl", "cs_6_6", "dxc", {
        "PortRefineInAgs": "-DKIND=1 -DLINALG=0", "PortRefineHead": "-DKIND=3",
    }),
    "PortRefineLinAlg.h": ("PortRefine.hlsl", "cs_6_10", sm610, {"PortRefineInLinAlg": "-DKIND=1 -DLINALG=1"}),
    "PortConvAgs.h": ("PortConv.hlsl", "cs_6_6", "dxc", port_convs("Ags", 0)),
    "PortConvLinAlg.h": ("PortConv.hlsl", "cs_6_10", sm610, port_convs("LinAlg", 1)),
    "PortUNetUp.h": ("PortUNetUp.hlsl", "cs_6_6", "dxc", {"PortUNetUp": "-DSKIP_TEX=0", "PortUNetUpTex": "-DSKIP_TEX=1"}),
    "XeFGFlowUp.h": ("XeFGFlowUp.hlsl", "cs_6_6", "dxc", {"XeFGFlowUp": ""}),
    "PortUNetAgs.h": ("PortUNetConv.hlsl", "cs_6_6", "dxc", *unet_convs("Ags", 0)),
    "PortUNetLinAlg.h": ("PortUNetConv.hlsl", "cs_6_10", sm610, *unet_convs("LinAlg", 1)),
}
for layout, defines in rdna3_defines.items():
    headers.update({
        f"PortConv{layout}.h": ("PortConv.hlsl", "cs_6_6", "dxc", port_convs(layout, 0, defines)),
        f"PortRefine{layout}.h": ("PortRefine.hlsl", "cs_6_6", "dxc", {f"PortRefineIn{layout}": f"-DKIND=1 -DLINALG=0 {defines}"}),
        f"PortUNet{layout}.h": ("PortUNetConv.hlsl", "cs_6_6", "dxc", *unet_convs(layout, 0, " " + defines, "Ags")),
        f"XeFGConv{layout}.h": ("XeFGConvWmma.hlsl", "cs_6_6", "dxc", {
            f"{layout}Conv224Clamp65536": f"-DIN_TEXEL=2 -DOUT_TEXEL=2 -DCHUNKS=14 -DZGROUPS=28 -DCLAMP=65536 {defines}",
            f"{layout}Conv224Clamp131072": f"-DIN_TEXEL=2 -DOUT_TEXEL=2 -DCHUNKS=14 -DZGROUPS=28 -DCLAMP=131072 {defines}",
            f"{layout}Conv64Clamp65536": f"-DIN_TEXEL=4 -DOUT_TEXEL=4 -DCHUNKS=4 -DZGROUPS=4 -DCLAMP=65536 -DWAVES=2 -DKSPLIT=1 {defines}",
            f"{layout}Conv64Clamp131072": f"-DIN_TEXEL=4 -DOUT_TEXEL=4 -DCHUNKS=4 -DZGROUPS=4 -DCLAMP=131072 -DWAVES=2 -DKSPLIT=1 {defines}",
        }),
    })

only = sys.argv[1:]
for header, (hlsl, target, dxc, variants, *extra) in headers.items():
    if only and header not in only:
        continue
    if not dxc:
        sys.exit(f"{header} needs DXC 1.10.2611 or newer, set DXC_SM610 to its dxc.exe")
    out = [f"// Generated by build.py from {hlsl}, don't edit", "#pragma once", "#include <cstdint>", ""]
    for name, defines in variants.items():
        with tempfile.TemporaryDirectory() as tmp:
            blob = os.path.join(tmp, "cs.dxil")
            subprocess.run([dxc, "-nologo", "-T", target, "-E", "main", "-O3", "-HV", "2021", "-Qstrip_debug",
                            "-Qstrip_reflect"] + defines.split() + ["-Fo", blob, os.path.join(here, hlsl)], check=True)
            data = open(blob, "rb").read()
        out.append(f"// {defines}")
        out.append(f"inline constexpr uint8_t {name}[] = {{")
        for i in range(0, len(data), 24):
            out.append("\t" + ", ".join(f"0x{b:02X}" for b in data[i:i + 24]) + ",")
        out.append("};")
        out.append("")
    out += extra[0] if extra else []
    open(os.path.join(here, header), "w", newline="\n").write("\n".join(out))
    print("wrote", os.path.join(here, header))
