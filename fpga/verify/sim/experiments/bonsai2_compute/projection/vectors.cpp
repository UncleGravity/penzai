#include "../../../../../../host/llama/bonsai2_projection_fixture.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace fixture = bonsai2_projection_fixture;
namespace b2 = penzai::experimental::bonsai2;

static void hex(FILE * file, const uint8_t * bytes, size_t count) {
    while (count) std::fprintf(file, "%02x", bytes[--count]);
    std::fputc('\n', file);
}
static int quant(unsigned token, unsigned k) {
    return int((token * 17 + (k / 32) * 7 + (k % 32) * 3) % 127) - 63;
}
static unsigned code(unsigned row, unsigned k) {
    return (row * 5 + k * 7 + k / 32) % 3;
}
static int scale_units(unsigned row, unsigned group) {
    const int magnitude = (row + group) % 2 ? 1 : 2;
    return (row + group) % 5 == 0 ? -magnitude : magnitude;
}
static uint16_t scale_bits(unsigned row, unsigned group) {
    int value = scale_units(row, group);
    return uint16_t((value < 0 ? 0x8000 : 0) | (value == 2 || value == -2 ? 0x2800 : 0x2400));
}

int main(int argc, char ** argv) {
    assert(argc == 2);
    // A nonzero selected row start proves packing is selected from the source
    // matrix, rather than assuming that the requested16 rows begin at row0.
    constexpr unsigned first = 3, rows = 20, row_bytes = 576;
    std::vector<uint8_t> raw(rows * row_bytes, 0);
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned group = 0; group < 32; ++group) {
            auto * block = raw.data() + row * row_bytes + group * 18;
            const auto scale = scale_bits(row, group);
            block[0] = uint8_t(scale); block[1] = uint8_t(scale >> 8);
            for (unsigned k = 0; k < 64; ++k)
                block[2 + k / 4] |= uint8_t(code(row, group * 64 + k) << ((k % 4) * 2));
        }
    b2::Matrix matrix{b2::Format::q2_0_g64, raw.data(), raw.size(), 2048, rows};
    fixture::Weights packed;
    assert(fixture::pack(matrix, first, packed));
    // Independently decode every zipped slot, checking all144 beats and both
    // source scale halves against scalar coordinates in the unzipped matrix.
    for (unsigned beat = 0; beat < 144; ++beat)
        for (unsigned row = 0; row < 16; ++row) {
            const auto * value = packed[beat].data() + row * 4;
            unsigned phase = beat % 9, group = beat / 9;
            if (!phase) {
                for (unsigned half = 0; half < 2; ++half)
                    assert((unsigned(value[half * 2]) | unsigned(value[half * 2 + 1]) << 8) ==
                           scale_bits(first + row, group * 2 + half));
            } else {
                for (unsigned k = 0; k < 16; ++k)
                    assert(((value[k / 4] >> ((k % 4) * 2)) & 3) ==
                           code(first + row, group * 128 + (phase - 1) * 16 + k));
            }
        }
    const auto unchanged = packed;
    assert(!fixture::pack(matrix, 5, packed) && packed == unchanged);
    --matrix.bytes;
    assert(!fixture::pack(matrix, first, packed) && packed == unchanged);
    ++matrix.bytes;
    raw[first * row_bytes + 2] |= 3;
    assert(!fixture::pack(matrix, first, packed) && packed == unchanged);
    raw[first * row_bytes + 2] &= ~uint8_t(3);
    raw[first * row_bytes + 1] = 0x7c;
    assert(!fixture::pack(matrix, first, packed) && packed == unchanged);
    const std::string dir = argv[1];
    FILE * weights = std::fopen((dir + "/weights.hex").c_str(), "w");
    FILE * inputs = std::fopen((dir + "/q8.hex").c_str(), "w");
    FILE * outputs = std::fopen((dir + "/expected.hex").c_str(), "w");
    assert(weights && inputs && outputs);
    for (const auto & beat : packed) hex(weights, beat.data(), beat.size());
    for (unsigned token = 0; token < 8; ++token) {
        for (unsigned block = 0; block < 64; ++block) {
            uint8_t record[34]{};
            record[0] = 0; record[1] = 0x24; // canonical scale first: 1/64.
            for (unsigned k = 0; k < 32; ++k) record[k + 2] = uint8_t(quant(token, block * 32 + k));
            hex(inputs, record, sizeof(record));
        }
        for (unsigned row = 0; row < 16; ++row) {
            int sum = 0;
            for (unsigned k = 0; k < 2048; ++k)
                sum += quant(token, k) * (int(code(first + row, k)) - 1) * scale_units(first + row, k / 64);
            // All inputs are exact powers-of-two scaled integers and every
            // result is exactly representable in F32, so no tolerance is used.
            const float value = float(sum) / 4096.0f;
            uint32_t bits; std::memcpy(&bits, &value, 4);
            std::fprintf(outputs, "%08x\n", bits);
        }
    }
    std::fclose(weights); std::fclose(inputs); std::fclose(outputs);
    std::puts("projection fixture PASS: selected raw Q2 rows,144 beats,512 canonical Q8 records,128 independent exact dot outputs");
}
