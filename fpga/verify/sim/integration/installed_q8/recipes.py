#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Emit two complete 1.7B installed engine-v9 programs (227 words each = 454 hex lines) for readmemh."""

from __future__ import annotations

import sys

# Stage codes match ENGINE_STAGE_* in fpga/rtl/engine/engine_defs.vh and runtime/drivers/fpga_engine_v9.cpp.
STAGE_EMBED = 0
STAGE_ATTN_NORM = 1
STAGE_QKV_ROPE = 2
STAGE_KV_APPEND = 4
STAGE_ATTENTION = 5
STAGE_O_RESID = 6
STAGE_FFN_NORM = 8
STAGE_GATE_UP = 9
STAGE_DOWN = 11
STAGE_FINAL_NORM = 13
STAGE_LM_HEAD = 14


def encode(stage: int, layer: int, src_base: int = 0, dst_base: int = 0) -> int:
    return (
        (stage & 0x1F)
        | ((layer & 0x3F) << 8)
        | ((src_base & 0x1FF) << 14)
        | ((dst_base & 0x1FF) << 23)
    )


def build_qwen3(
    layers: int = 28,
    *,
    attention_norm: int = 0,
    attention_output: int = 0,
    ffn_norm: int = 0,
    ffn_intermediate: int = 128,
    final_norm: int = 0,
) -> list[int]:
    words = [encode(STAGE_EMBED, 0, 0, 0)]
    for layer in range(layers):
        words.append(encode(STAGE_ATTN_NORM, layer, 0, attention_norm))
        words.append(encode(STAGE_QKV_ROPE, layer, attention_norm, 0))
        words.append(encode(STAGE_KV_APPEND, layer, 0, 0))
        words.append(encode(STAGE_ATTENTION, layer, 0, attention_output))
        words.append(encode(STAGE_O_RESID, layer, attention_output, 0))
        words.append(encode(STAGE_FFN_NORM, layer, 0, ffn_norm))
        words.append(encode(STAGE_GATE_UP, layer, ffn_norm, ffn_intermediate))
        words.append(encode(STAGE_DOWN, layer, ffn_intermediate, 0))
    last = layers - 1
    words.append(encode(STAGE_FINAL_NORM, last, 0, final_norm))
    words.append(encode(STAGE_LM_HEAD, last, final_norm, 0))
    return words


def recipes() -> tuple[list[int], list[int]]:
    default_prog = build_qwen3()
    remapped_prog = build_qwen3(
        attention_norm=448,
        attention_output=448,
        ffn_norm=384,
        ffn_intermediate=0,
        final_norm=448,
    )
    assert len(default_prog) == 227 and len(remapped_prog) == 227
    assert remapped_prog[:9] == [
        0,
        0xE000_0001,
        0x0070_0002,
        4,
        0xE000_0005,
        0x0070_0006,
        0xC000_0008,
        0x0060_0009,
        11,
    ]
    assert (remapped_prog[226] & 0x1F) == STAGE_LM_HEAD
    assert ((remapped_prog[226] >> 14) & 0x1FF) == 448
    return default_prog, remapped_prog


def main() -> int:
    for prog in recipes():
        for word in prog:
            sys.stdout.write(f"{word:08x}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
