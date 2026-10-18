#!/usr/bin/env python3
"""Exact rational Q8 ratio and binary16-scale oracle, independent of RTL internals."""
from fractions import Fraction
import json
from pathlib import Path
import random
import struct
import sys


def bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def exact(word):
    exponent = (word >> 23) & 255
    if exponent == 0:
        return Fraction(0)
    significand = (word & 0x7fffff) | 0x800000
    return Fraction((-1 if word >> 31 else 1) * significand) * Fraction(2) ** (exponent - 150)


def nearest_even(x):
    q, r = divmod(x.numerator, x.denominator)
    return q + int(2 * r > x.denominator or (2 * r == x.denominator and q & 1))


def half(x):
    if not x:
        return 0
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    if x < Fraction(2) ** exponent:
        exponent -= 1
    if exponent < -14:
        result = nearest_even(x * 2**24)
        assert 0 < result <= 1024, 'unusable scale'
        return result
    significand = nearest_even(x * Fraction(2) ** (10 - exponent))
    if significand == 2048:
        exponent += 1
        significand = 1024
    assert exponent <= 15, 'scale overflow'
    return ((exponent + 15) << 10) | (significand - 1024)


def record(words):
    values = list(map(exact, words))
    maximum = max(map(abs, values))
    scale = half(maximum / 127)
    codes = [0 if not maximum else (-1 if x < 0 else 1) * nearest_even(abs(x) * 127 / maximum) for x in values]
    return scale | sum((q & 255) << (16 + 8 * i) for i, q in enumerate(codes))


def main(directory):
    output = Path(directory)
    rng = random.Random(0xB028)
    words, records = [], []
    for token in range(8):
        for block in range(64):
            pattern = block % 8
            if pattern == 0:
                values = [-0.0 if i & 1 else 0.0 for i in range(32)]
            elif pattern == 1:
                values = [-127.0 if i == 0 else 127.0 if i == 31 else float(i * 7 - 110) for i in range(32)]
            elif pattern == 2:
                values = [127.0, -127.0] + [(-1 if i & 1 else 1) * (i % 10 + 0.5) for i in range(30)]
            elif pattern == 3:
                values = [rng.uniform(-3, 3) for _ in range(32)]
            elif pattern == 4:
                values = [(-1 if i & 1 else 1) * 127.0 * 2**-24 for i in range(32)]
            elif pattern == 5:
                values = [(-1 if i & 1 else 1) * 65504.0 * 127 for i in range(32)]
            elif pattern == 6:
                values = [(-1 if i & 1 else 1) * 2.0 ** (i % 20 - 10) for i in range(32)]
            else:
                values = [-rng.uniform(0.001, 20) for _ in range(32)]
            block_words = list(map(bits, values))
            words.extend(block_words)
            records.append(record(block_words))
    (output / 'inputs.hex').write_text(''.join(f'{word:08x}\n' for word in words))
    (output / 'records.hex').write_text(''.join(f'{rec:068x}\n' for rec in records))
    print(json.dumps(dict(oracle='exact rational nearest-even ratio and binary16 scale', tokens=8, blocks=len(records), values=len(words), patterns=8)))


if __name__ == '__main__':
    main(sys.argv[1])
