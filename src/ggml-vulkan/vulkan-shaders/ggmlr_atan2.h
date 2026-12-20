// Copyright (c) 2026 Yuri Baramykov
// SPDX-License-Identifier: MIT
// Shared binary32 implementation for C and Vulkan GLSL. Input and output
// words use IEEE 754 encoding, including on devices that flush subnormals.
#ifndef GGMLR_ATAN2_H
#define GGMLR_ATAN2_H

#ifdef GGMLR_ATAN2_GLSL
#define A2_U uint
#define A2_F precise float
#define A2_FN
#define A2_AS_FLOAT uintBitsToFloat
#define A2_AS_BITS floatBitsToUint
#define A2_TO_UINT(v) uint(v)
#define A2_TO_FLOAT(v) float(v)
#define A2_COEFF vec3
#define A2_TABLE const vec3 a2_table[16] = vec3[16](
#define A2_END )
#else
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include <float.h>
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || defined(__FAST_MATH__)
#error "ggmlr_atan2 requires IEEE binary32 without fast-math"
#endif
#define A2_U uint32_t
#define A2_F float
#define A2_FN static inline
#define A2_AS_FLOAT a2_as_float
#define A2_AS_BITS a2_as_bits
#define A2_TO_UINT(v) ((uint32_t)(v))
#define A2_TO_FLOAT(v) ((float)(v))
#define A2_COEFF(a,b,c) {a,b,c}
#define A2_TABLE static const struct { float x, y, z; } a2_table[16] = {
#define A2_END }
static inline float a2_as_float(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(u));
    return f;
}
static inline uint32_t a2_as_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}
#endif

// Interpolate atan on each [i/16, (i+1)/16] at the two ends and midpoint.
// For exact values a, b at the ends and m in the middle, store binary32
// a, round(b)-round(a), 4*m-2*(a+b). Adjacent intervals share their ends.
A2_TABLE
    A2_COEFF(0.000000000f, 0.06241881102f, 0.0001217137324f),
    A2_COEFF(0.06241881102f, 0.06193618476f, 0.0003595155431f),
    A2_COEFF(0.1243549958f, 0.06099294871f, 0.0005810786388f),
    A2_COEFF(0.1853479445f, 0.05963072181f, 0.0007775725680f),
    A2_COEFF(0.2449786663f, 0.05790621042f, 0.0009427414625f),
    A2_COEFF(0.3028848767f, 0.05588579178f, 0.001073229476f),
    A2_COEFF(0.3587706685f, 0.05363976955f, 0.001168453833f),
    A2_COEFF(0.4124104381f, 0.05123716593f, 0.001230138238f),
    A2_COEFF(0.4636476040f, 0.04874187708f, 0.001261665602f),
    A2_COEFF(0.5123894811f, 0.04620981216f, 0.001267400570f),
    A2_COEFF(0.5585992932f, 0.04368805885f, 0.001252091257f),
    A2_COEFF(0.6022873521f, 0.04121375084f, 0.001220409875f),
    A2_COEFF(0.6435011029f, 0.03881543875f, 0.001176643535f),
    A2_COEFF(0.6823165417f, 0.03651344776f, 0.001124522532f),
    A2_COEFF(0.7188299894f, 0.03432130814f, 0.001067154808f),
    A2_COEFF(0.7531512976f, 0.03224688768f, 0.001007032930f)
A2_END;

// Convert a nonzero magnitude to an ordered word with a biased exponent.
// A subnormal's integer fraction is exactly representable as a normal float.
A2_FN A2_U a2_normal(A2_U u) {
    if (u >= 0x00800000u) return u + 0x0c000000u; // bias by 24
    return A2_AS_BITS(A2_TO_FLOAT(u)) - 0x3e800000u;
}

// Write lo/hi as (q / 2^21) * 2^-e, q rounded to nearest (ties up).
// The exponent is packed afterwards so close-to-axis angles keep their
// relative precision. Both words are positive finite magnitudes.
A2_FN A2_U a2_ratio_bits(A2_U lo, A2_U hi) {
    A2_U n = a2_normal(lo);
    A2_U d = a2_normal(hi);
    A2_U num = (n & 0x007fffffu) | 0x00800000u;
    A2_U den = (d & 0x007fffffu) | 0x00800000u;

    A2_U extra = num < den ? 1u : 0u;
    A2_U e = (d >> 23u) - (n >> 23u) + extra;
    A2_U shift = 21u + extra;

    // On [1,2), (24-8*x)/17 starts within 1/17 relative error.
    // Three Newton steps square that error three times. All operations
    // stay normal. Rounding and truncation can cost up to two counts.
    A2_F x = A2_AS_FLOAT(0x3f000000u + den);
    A2_F inv = 1.411764705882353f - 0.470588235294118f * x;
    inv = inv * (2.0f - x * inv);
    inv = inv * (2.0f - x * inv);
    inv = inv * (2.0f - x * inv);
    A2_F scaled = A2_AS_FLOAT(0x3f000000u + num + (shift << 23u));
    A2_F trial = scaled * inv;
    A2_U q = A2_TO_UINT(trial);
    // The residual fits in signed 32 bits even though the products do
    // not. Unsigned wrap gives exactly its low word in both languages.
    A2_U rem = (num << shift) + (den >> 1u) - q * den;
    A2_U up = rem >= den + den ? 2u : (rem >= den ? 1u : 0u);
    A2_U down = rem < 0u - den ? 2u : 1u;
    q = rem >= 0x80000000u ? q - down : q + up;
    if (e <= 126u) return ((126u - e) << 23u) + (q << 2u);
    // Pack a subnormal without ever evaluating a subnormal FP operation.
    if (e <= 128u) return q << (128u - e);
    if (e > 150u) return 0u;
    A2_U k = e - 128u;
    return (q + (1u << (k - 1u)) - 1u + ((q >> k) & 1u)) >> k;
}

A2_FN A2_U ggmlr_atan2_bits(A2_U ybits, A2_U xbits) {
    A2_U y = ybits & 0x7fffffffu;
    A2_U x = xbits & 0x7fffffffu;
    A2_U sign = ybits & 0x80000000u;
    A2_U inf = 0x7f800000u;
    bool left = (xbits >> 31u) != 0u;
    if (x > inf || y > inf) return 0x7fc00000u;
    if (y == 0u) return left && x != 0u ? 0x40490fdbu : 0u;
    if (x == 0u || (y == inf && x != inf)) return sign | 0x3fc90fdbu;
    if (x == inf && y != inf) {
        return sign | (left ? 0x40490fdau : 0u);
    }

    bool steep = y > x;
    A2_U ratio = x == y ? 0x3f800000u : a2_ratio_bits(steep ? x : y, steep ? y : x);
    // Below 2^-24 atan(r) rounds to r at this precision. Stay in words.
    if (ratio < 0x33800000u) {
        return sign | (steep ? 0x3fc90fdbu : (left ? 0x40490fdau : ratio));
    }
    // Multiplication by 16 is exact. The endpoint r = 1 belongs to bin 15.
    A2_F position = A2_AS_FLOAT(ratio) * 16.0f;
    A2_U i = ratio == 0x3f800000u ? 15u : A2_TO_UINT(position);
    A2_F t = position - A2_TO_FLOAT(i);
    A2_F slope = a2_table[i].y + (1.0f - t) * a2_table[i].z;
    A2_F acute = a2_table[i].x + t * slope;
    A2_F half_pi = A2_AS_FLOAT(0x3fc90fdbu);
    A2_F pi = A2_AS_FLOAT(0x40490fdbu);
    A2_F angle = steep ? half_pi - acute : acute;
    angle = left ? pi - angle : angle;
    A2_U bits = A2_AS_BITS(angle);
    return sign | (bits >= 0x40490fdbu ? 0x40490fdau : bits);
}

#undef A2_TABLE
#undef A2_END
#undef A2_COEFF
#undef A2_F
#undef A2_U
#undef A2_FN
#undef A2_AS_FLOAT
#undef A2_AS_BITS
#undef A2_TO_FLOAT
#undef A2_TO_UINT
#endif
