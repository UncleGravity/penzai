#pragma once

#include "bonsai2_block.h"

namespace penzai::experimental::bonsai2 {

const char * precisionName(StatePrecision precision) noexcept;
// Logical packed bytes for one 128-element value row, including a four-byte
// F32 scale for symmetric Q16/Q8. Returns zero for an unknown precision.
size_t stateRowStorageBytes(StatePrecision precision) noexcept;

// Emulate one store/load round trip in place, with F32 arithmetic and backing.
// The caller supplies exactly 128 live floats. F16/BF16 and integer codes use
// nearest-even rounding. Q rows use scale=max(abs(row))/32767 or /127 and
// symmetric codes; all-zero rows or a scale underflowing to zero become zeros.
// Output is code*scale in F32. F16 overflow and any nonfinite value fail.
// f16_ftz additionally flushes decoded half subnormals to signed zero;
// bf16_trunc instead drops the low 16 F32 bits. These comparison policies
// model the current RTL conversion leaves for finite, nonoverflowing inputs.
// No allocation; failure may leave a partially rounded row.
// On success, the optional counter receives this row's nonzero-to-zero count.
bool roundStateRow(float * row, StatePrecision precision,
                   uint32_t * nonzero_to_zero = nullptr) noexcept;

} // namespace penzai::experimental::bonsai2
