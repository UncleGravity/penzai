#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-source RTL & C++20 register-map / LUT generator for Penzai.

Replaces the legacy Zig generators (emit.zig, engine.zig, flash_luts.zig,
swiglu_coeffs.zig, swiglu_lut.zig) with one zero-dependency Python script.

Usage:
  python3 fpga/scripts/gen_rtl_tables.py          # write generated artifacts
  python3 fpga/scripts/gen_rtl_tables.py --check  # verify checked-in artifacts match
"""

from __future__ import annotations

import argparse
import math
import pathlib
import struct
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
REGMAP_PATH = REPO_ROOT / "fpga/regmap/engine.regmap"
ENGINE_REGS_VH = REPO_ROOT / "fpga/regmap/engine_regs.vh"
ENGINE_ADDR_TCL = REPO_ROOT / "fpga/regmap/engine_address_map.tcl"
ENGINE_REGS_HPP = REPO_ROOT / "runtime/include/penzai/engine_regs.hpp"
FLASH_LUTS_VH = REPO_ROOT / "fpga/rtl/attention/flash_luts.vh"

ENGINE_KERNEL_BASE = 0xA0000000
SWIGLU_EXPECTED_FNV64 = 0x3C259838FBE85A1B


def parse_regmap(path: pathlib.Path) -> list[tuple[int, str, str, int]]:
    regs: list[tuple[int, str, str, int]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"Malformed regmap line: {raw!r}")
        offset = int(parts[0], 0)
        name = parts[1]
        access = parts[2]
        reset = int(parts[3], 0)
        if access not in ("ro", "rw", "wo"):
            raise ValueError(f"Invalid access mode {access!r} for {name}")
        regs.append((offset, name, access, reset))
    return regs


def render_engine_regs_vh(regs: list[tuple[int, str, str, int]]) -> str:
    lines = [
        "// Generated from fpga/regmap/engine.regmap - do not edit.",
        "`ifndef ENGINE_REGS_VH",
        "`define ENGINE_REGS_VH",
    ]
    for offset, name, _, _ in regs:
        lines.append(f"localparam [11:0] ENGINE_REG_OFF_{name} = 12'h{offset:03X};")
    for _, name, _, reset in regs:
        lines.append(f"localparam [31:0] ENGINE_REG_RST_{name} = 32'h{reset:08X};")
    lines.append("`endif")
    return "\n".join(lines) + "\n"


def render_engine_addr_tcl() -> str:
    return (
        "# Generated from fpga/regmap/engine.regmap - do not edit.\n"
        "set engine_address_map {\n"
        f"    {{engine S_AXI 0x{ENGINE_KERNEL_BASE:08X}}}\n"
        "}\n"
    )


def render_engine_regs_hpp(regs: list[tuple[int, str, str, int]]) -> str:
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// Generated from fpga/regmap/engine.regmap by fpga/scripts/gen_rtl_tables.py - do not edit.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "namespace penzai::engine_regs {",
        "",
        f"inline constexpr uint64_t kKernelBaseAddr = 0x{ENGINE_KERNEL_BASE:08X}ULL;",
        "",
        "namespace off {",
    ]
    for offset, name, _, _ in regs:
        lines.append(f"inline constexpr uint32_t {name} = 0x{offset:03X}U;")
    lines.extend(["}  // namespace off", "", "namespace rst {"])
    for _, name, _, reset in regs:
        lines.append(f"inline constexpr uint32_t {name} = 0x{reset:08X}U;")
    lines.extend(["}  // namespace rst", "", "}  // namespace penzai::engine_regs"])
    return "\n".join(lines) + "\n"


def f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def f32_round(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


def render_flash_luts_vh() -> str:
    b_bits = 8
    n = 1 << b_bits
    lines = [
        "// Generated from fpga/scripts/gen_rtl_tables.py - do not edit.",
        f"localparam integer FLASH_LUT_BITS = {b_bits};",
    ]
    for name, fn in [
        ("FLASH_EXP_LUT", lambda k: f32_bits(math.pow(2.0, -float(k) / float(n)))),
        ("FLASH_RECIP_LUT", lambda k: f32_bits(1.0 / (1.0 + float(k) / float(n)))),
    ]:
        width = (n + 1) * 32
        lines.append(f"localparam [{width - 1}:0] {name} = {{")
        for k in range(n, -1, -1):
            sep = "" if k == 0 else ","
            lines.append(f"    32'h{fn(k):08X}{sep} // {k}")
        lines.append("};")
    return "\n".join(lines) + "\n"


def verify_swiglu_coeffs() -> int:
    segment_count = 1024
    domain_min = -16.0
    step = 1.0 / 32.0
    fnv = 0xCBF29CE484222325
    mask64 = (1 << 64) - 1
    for i in range(segment_count):
        x0 = f32_round(domain_min + float(i) * step)
        x1 = f32_round(x0 + step)
        f0 = f32_round(x0 / (1.0 + math.exp(-x0)))
        f1 = f32_round(x1 / (1.0 + math.exp(-x1)))
        slope = f32_round((f1 - f0) / step)
        slope_x0 = f32_round(slope * x0)
        intercept = f32_round(f0 - slope_x0)
        for word in (f32_bits(slope), f32_bits(intercept)):
            for shift in (0, 8, 16, 24):
                fnv ^= (word >> shift) & 0xFF
                fnv = (fnv * 0x100000001B3) & mask64
    if fnv != SWIGLU_EXPECTED_FNV64:
        raise RuntimeError(
            f"SwiGLU coefficient FNV64 mismatch: got 0x{fnv:016x}, expected 0x{SWIGLU_EXPECTED_FNV64:016x}"
        )
    return fnv


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="Verify generated files without overwriting")
    args = parser.parse_args()

    regs = parse_regmap(REGMAP_PATH)
    swiglu_hash = verify_swiglu_coeffs()

    outputs = {
        ENGINE_REGS_VH: render_engine_regs_vh(regs),
        ENGINE_ADDR_TCL: render_engine_addr_tcl(),
        ENGINE_REGS_HPP: render_engine_regs_hpp(regs),
        FLASH_LUTS_VH: render_flash_luts_vh(),
    }

    if args.check:
        mismatches = 0
        for path, expected in outputs.items():
            if not path.exists():
                print(f"MISSING: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
                mismatches += 1
                continue
            actual = path.read_text(encoding="utf-8")
            # Ignore line-1 generator provenance comment when checking Flash/Addr equivalence.
            if actual.splitlines()[1:] != expected.splitlines()[1:]:
                print(f"DIFF: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
                mismatches += 1
        if mismatches:
            return 1
        print(f"OK: {len(outputs)} generated register/LUT tables verified (SwiGLU FNV64=0x{swiglu_hash:016x})")
        return 0

    for path, content in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"Wrote {path.relative_to(REPO_ROOT)}")
    print(f"Verified SwiGLU LUT FNV64=0x{swiglu_hash:016x}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
