#pragma once

#include "bonsai2_block.h"

namespace penzai::experimental::bonsai2 {

constexpr uint32_t packed_state_version = 1;
// No embedded header or padding. Rows follow [head][value][128 keys].
// F16 row: 128 little-endian IEEE half words (256 bytes).
// Q16 row: little-endian F32 nonnegative scale, then 128 little-endian signed
// 16-bit codes (260 bytes). Codes are symmetric [-32767,32767]; -32768 is
// invalid. Integer zero decodes to +0. Zero scale requires all-zero codes.
// Scale is max(abs(row))/32767 in F32; code rounding is nearest-even. The final
// encoded scale/codes must be preserved across a tile store, never recomputed.
size_t packedStateSize(StatePrecision precision) noexcept;
// Q16 requires value_rows>=4 so tightly packed tiles remain 16-byte aligned.
// Returns zero for unsupported precision or row count.
size_t packedStagingSize(StatePrecision precision, uint32_t value_rows) noexcept;

// Caller supplies exactly one disjoint row and one encoded row span. These
// allocation-free codecs may partially write on failure. Encoding rejects
// nonfinite input/overflow; decoding rejects malformed/nonfinite payloads.
// F16 preserves signed zero; integer Q16 zero is always canonical +0.
bool encodePackedRow(const float * row, void * encoded, StatePrecision precision,
                     uint32_t * nonzero_to_zero = nullptr) noexcept;
bool decodePackedRow(const void * encoded, float * row, StatePrecision precision) noexcept;

// Default synchronous software executor for a concrete transfer descriptor.
// Actual hardware DMA is outside this experiment.
size_t memoryTransfer(void * user, const TransferDescriptor & transfer) noexcept;

} // namespace penzai::experimental::bonsai2
