#!/usr/bin/env python3
"""Independent integer model of the existing truncating leaves plus F32 CPU comparison."""
import json
import math
import random
import struct
import sys


def bits(value):
    return struct.unpack('<I', struct.pack('<f', value))[0]


def value(word):
    return struct.unpack('<f', struct.pack('<I', word))[0]


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def multiply(a, b):
    ea, eb = (a >> 23) & 255, (b >> 23) & 255
    sign = (a ^ b) & 0x80000000
    if ea == 0 or eb == 0:
        return 0
    product = ((a & 0x7fffff) | 0x800000) * ((b & 0x7fffff) | 0x800000)
    high = product >= 1 << 47
    exponent = ea + eb - 127 + int(high)
    if exponent <= 0:
        return sign
    if exponent >= 255:
        return sign | 0x7f7fffff
    return sign | (exponent << 23) | ((product >> (24 if high else 23)) & 0x7fffff)


def add(a, b):
    ea, eb = (a >> 23) & 255, (b >> 23) & 255
    if ea == 0:
        return b
    if eb == 0:
        return a
    big, small = (a, b) if ea >= eb else (b, a)
    exponent = max(ea, eb)
    delta = abs(ea - eb)
    m1 = (big & 0x7fffff) | 0x800000
    m2 = 0 if delta > 24 else ((small & 0x7fffff) | 0x800000) >> delta
    sign = (small if m2 > m1 else big) & 0x80000000
    total = m1 + m2 if (a ^ b) & 0x80000000 == 0 else abs(m1 - m2)
    if total == 0:
        return sign
    shift = total.bit_length() - 1 - 23
    exponent += shift
    if exponent <= 0:
        return sign
    if exponent >= 255:
        return sign | 0x7f7fffff
    normalized = total >> shift if shift >= 0 else total << -shift
    return sign | (exponent << 23) | (normalized & 0x7fffff)


def transform(inputs, signs, truncate):
    scale = 0x3d3504f3
    if truncate:
        out = [multiply(x ^ (s & 0x80000000), scale) for x, s in zip(inputs, signs)]
    else:
        out = [bits(f32(f32(value(x) * value(s)) * value(scale))) for x, s in zip(inputs, signs)]
    for stage in range(9):
        stride = 1 << stage
        for base in range(0, 512, 2 * stride):
            for i in range(stride):
                a, b = out[base + i], out[base + i + stride]
                if truncate:
                    out[base + i] = add(a, b)
                    out[base + i + stride] = add(a, b ^ 0x80000000)
                else:
                    out[base + i] = bits(f32(value(a) + value(b)))
                    out[base + i + stride] = bits(f32(value(a) - value(b)))
    return out


def main(path):
    rng = random.Random(0xB025A1)
    ones = [bits(1)] * 512
    cases = [
        ('signed_zero', [bits(-0.0 if i & 1 else 0.0) for i in range(512)], ones),
        ('impulse', [bits(1 if i == 511 else 0) for i in range(512)], ones),
        ('constant', [bits(1)] * 512, ones),
        ('varied', [bits(rng.uniform(-3, 3)) for _ in range(512)],
         [bits(1 if rng.randrange(2) else -1) for _ in range(512)]),
        ('exponent_range', [bits(math.ldexp((-1 if i & 1 else 1) * (1 + rng.random()), i % 61 - 30)) for i in range(512)],
         [bits(1 if i % 3 else -1) for i in range(512)]),
    ]
    metrics = []
    with open(path, 'w') as output:
        for name, inputs, signs in cases:
            rtl, cpu = transform(inputs, signs, True), transform(inputs, signs, False)
            for row in zip(inputs, signs, rtl, cpu):
                output.write(' '.join(f'{word:08x}' for word in row) + '\n')
            error = [value(a) - value(b) for a, b in zip(rtl, cpu)]
            energy = sum(value(v) ** 2 for v in cpu)
            metrics.append(dict(case=name, max_abs=max(map(abs, error)),
                relative_rms=math.sqrt(sum(e * e for e in error) / energy) if energy else 0,
                reference_max_abs=max(abs(value(v)) for v in cpu),
                differing_bits=sum(a != b for a, b in zip(rtl, cpu))))
    print(json.dumps(dict(arithmetic='existing truncating fadd/fmul', cases=metrics)))


if __name__ == '__main__':
    main(sys.argv[1])
