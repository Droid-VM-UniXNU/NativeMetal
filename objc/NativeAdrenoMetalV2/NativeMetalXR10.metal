// SPDX-License-Identifier: BSD-2-Clause-Patent
// Conversions between an XR10 surface and its FP16 companion (NativeMetalXR10.h). Compiled into NativeMetalXR10Kernels.h by
// tools/xr10_kernels.py, which has to run again after a change here.
#include <metal_stdlib>
using namespace metal;

constant uint kSRGB = 1, kWide = 2, kAlphaPlane = 4;  // nm_v2_xr10::Mode

// Extended sRGB: the curve of the magnitude with the sign.
static float3 to_linear(float3 c) {
    const float3 a = abs(c);
    return copysign(select(powr((a + 0.055f) / 1.055f, 2.4f), a / 12.92f, a <= 0.04045f), c);
}
static float3 from_linear(float3 c) {
    const float3 a = abs(c);
    return copysign(select(1.055f * powr(a, 1.0f / 2.4f) - 0.055f, a * 12.92f, a <= 0.0031308f), c);
}

kernel void nm_xr10_decode(texture2d<uint, access::read> source [[texture(0)]], texture2d<uint, access::read> alpha [[texture(1)]],
                           texture2d<float, access::write> target [[texture(2)]], constant uint &mode [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    const uint4 raw = source.read(at);
    uint3 code;  // red, green, blue
    float a = 1;
    if (mode & kWide) {
        code = raw.zyx >> 6;
        a = (float(raw.w >> 6) - 384) / 510;
    } else {
        code = uint3(raw.x >> 20, raw.x >> 10, raw.x) & 1023;
        if (mode & kAlphaPlane) a = float(alpha.read(at).x) / 255;
    }
    float3 c = (float3(code) - 384) / 510;
    if (mode & kSRGB) c = to_linear(c);
    target.write(float4(c, a), at);
}

kernel void nm_xr10_encode(texture2d<float, access::read> source [[texture(0)]], texture2d<uint, access::write> target [[texture(1)]],
                           texture2d<uint, access::write> alpha [[texture(2)]], constant uint &mode [[buffer(0)]],
                           uint2 at [[thread_position_in_grid]]) {
    float4 c = source.read(at);
    if (mode & kSRGB) c.rgb = from_linear(c.rgb);
    const uint3 code = uint3(clamp(rint(c.rgb * 510 + 384), 0.0f, 1023.0f));
    if (mode & kWide) {
        target.write(uint4(code.zyx, uint(clamp(rint(c.a * 510 + 384), 0.0f, 1023.0f))) << 6, at);
    } else {
        target.write(uint4(code.z | code.y << 10 | code.x << 20 | (mode & kAlphaPlane ? 0u : 3u << 30)), at);
        if (mode & kAlphaPlane) alpha.write(uint4(uint(rint(saturate(c.a) * 255))), at);
    }
}
