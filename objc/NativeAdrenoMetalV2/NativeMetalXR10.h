// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#import <Metal/Metal.h>
#include <TargetConditionals.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <string_view>

// WindowServer can request BGRA10_XR even when extended XR formats are
// not advertised. FP16 is a private rendering convention, not the memory
// representation of a generic XR10 texture or an Apple compression codec.
namespace nm_v2_xr10 {

constexpr bool windowServer(const char *program) {
#if TARGET_OS_OSX
    return program && std::string_view(program) == "WindowServer";
#else
    (void)program;
    return false;
#endif
}

inline bool currentProcess() {
    static const bool enabled = windowServer(getprogname());
    return enabled;
}

// On iOS every XR10 texture is FP16. One on an IOSurface is the companion of the surface: the codes in the surface are decoded into
// it before the command buffer that uses it and encoded back at its end, so other clients and the CPU see Apple's layout.
//   RGB10A8_2P_XR10 (550): 'b3a8', red in the high bits of plane 0's 30, alpha 8 bits in plane 1
//   BGRA10_XR (552): 'w40a', 16 bits for each of blue, green, red, alpha, the code in the upper 10
//   BGR10_XR (554): 'w30r', as plane 0 of 550 with ones above
// A code is value * 510 + 384. The odd formats store the extended sRGB curve of what they read as.
constexpr bool isXR10(MTLPixelFormat format) { return NSUInteger(format) >= 550 && NSUInteger(format) <= 555; }
enum Mode : uint32_t { kSRGB = 1, kWide = 2, kAlphaPlane = 4 };  // NativeMetalXR10.metal has them too
constexpr uint32_t mode(MTLPixelFormat format) {
    const NSUInteger f = NSUInteger(format);
    return (f & 1 ? kSRGB : 0) | (f < 552 ? kAlphaPlane : f < 554 ? kWide : 0);
}
constexpr bool opaque(MTLPixelFormat format) { return NSUInteger(format) == 554 || NSUInteger(format) == 555; }

constexpr bool usesFP16(MTLPixelFormat format, bool compositor = currentProcess()) {
#if TARGET_OS_OSX
    return compositor && format == MTLPixelFormatBGRA10_XR;
#else
    (void)compositor;
    return isXR10(format);
#endif
}

constexpr bool private2D(MTLStorageMode storage, MTLTextureType type) {
    return storage == MTLStorageModePrivate && type == MTLTextureType2D;
}

#if !TARGET_OS_OSX
// The CPU's side of the conversions in NativeMetalXR10.metal, for a row of a shared texture without a surface (the alpha of a
// planar format has no place in it).
inline float linear(float c) {
    const float a = fabsf(c);
    return copysignf(a <= 0.04045f ? a / 12.92f : powf((a + 0.055f) / 1.055f, 2.4f), c);
}
inline float curved(float c) {
    const float a = fabsf(c);
    return copysignf(a <= 0.0031308f ? a * 12.92f : 1.055f * powf(a, 1 / 2.4f) - 0.055f, c);
}
inline void decode(const uint8_t *codes, __fp16 *rgba, size_t count, uint32_t mode) {
    for (size_t i = 0; i < count; i++, rgba += 4) {
        uint32_t c[4] = {0, 0, 0, 894};
        if (mode & kWide) {
            uint16_t w[4];
            memcpy(w, codes + i * 8, 8);
            c[0] = w[2] >> 6, c[1] = w[1] >> 6, c[2] = w[0] >> 6, c[3] = w[3] >> 6;
        } else {
            uint32_t w;
            memcpy(&w, codes + i * 4, 4);
            c[0] = w >> 20 & 1023, c[1] = w >> 10 & 1023, c[2] = w & 1023;
        }
        for (int k = 0; k < 4; k++) {
            const float v = (float(c[k]) - 384) / 510;
            rgba[k] = __fp16(k < 3 && (mode & kSRGB) ? linear(v) : v);
        }
    }
}
inline void encode(const __fp16 *rgba, uint8_t *codes, size_t count, uint32_t mode) {
    for (size_t i = 0; i < count; i++, rgba += 4) {
        uint32_t c[4];
        for (int k = 0; k < 4; k++) {
            const float v = k < 3 && (mode & kSRGB) ? curved(rgba[k]) : float(rgba[k]);
            c[k] = uint32_t(fminf(fmaxf(rintf(v * 510 + 384), 0), 1023));
        }
        if (mode & kWide) {
            const uint16_t w[4] = {uint16_t(c[2] << 6), uint16_t(c[1] << 6), uint16_t(c[0] << 6), uint16_t(c[3] << 6)};
            memcpy(codes + i * 8, w, 8);
        } else {
            const uint32_t w = c[2] | c[1] << 10 | c[0] << 20 | (mode & kAlphaPlane ? 0 : 3u << 30);
            memcpy(codes + i * 4, &w, 4);
        }
    }
}
#endif

// A display driver may opt in to the same private representation for an
// exact scanout layout. Never infer it from the FourCC or row pitch alone.
using PanelLayout = bool (*)(uint32_t, uint32_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

constexpr bool scanout(PanelLayout accepts, uint32_t fourCC, uint64_t planes, uint64_t plane,
                       uint64_t width, uint64_t height, uint64_t planeHeight, uint64_t offset,
                       uint64_t pitch, uint64_t allocation, uint64_t available) {
    if (!accepts || planes != 1 || plane != 0 || offset != 0 || !width || !height || !pitch ||
        planeHeight != height || pitch / 8 < width || allocation / pitch < height ||
        available < (height - 1) * pitch + width * 8) return false;
    return accepts(fourCC, 1, width, height, offset, pitch, allocation);
}

} // namespace nm_v2_xr10
