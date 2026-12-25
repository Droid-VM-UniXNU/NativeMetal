// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once
// The iPadOS render server's framebuffer format.
//
// QuartzCore's IOMFBDisplay::framebuffer_pixel_format picks half floats ('RGhA', 8 bytes a pixel) on a virtual device, and when the
// display's EDR headroom is above CA_FP16_MIN_HEADROOM. A VM's display shows 8-bit BGRA: half floats reach it through a CPU
// conversion of every frame, and greyed. Here the headroom is held at 1, its threshold out of reach, and QuartzCore's own answer to "is
// this a virtual device" at no. Both options are read from the environment, so they are set there for a read that comes after this,
// and stored for one that came before. The stored values are data of one build of QuartzCore: nothing is written unless the shared cache is
// that build's, and another build keeps what the environment gives.
#include <TargetConditionals.h>
#if TARGET_OS_IOS && defined(__arm64e__)
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <ptrauth.h>
#include <stdlib.h>
#include <string.h>
#include <uuid/uuid.h>

extern "C" bool _dyld_get_shared_cache_uuid(uuid_t uuid);

struct NMQuartzCoreBuild {
    uuid_t cache;                   // the dyld shared cache's
    uintptr_t renderServerStart;    // CARenderServerStart, for the slide; the rest are data
    uintptr_t headroom;             // CA_DISPLAY_EDR_HEADROOM (float)
    uintptr_t threshold;            // CA_FP16_MIN_HEADROOM (float)
    uintptr_t mirroring;            // CA_ALLOW_EDR_MIRRORING (bool)
    uintptr_t isVirtual;            // CADeviceIsVirtualized's answer (bool)
    uintptr_t isVirtualOnce;        // and its dispatch_once token
};

static const NMQuartzCoreBuild kNMQuartzCoreBuilds[] = {
    // iPadOS 27.0.1 (24A446)
    {{0xce, 0x33, 0xb2, 0xba, 0x2e, 0xbb, 0x3b, 0x58, 0xa0, 0x4e, 0x19, 0x53, 0xe1, 0x21, 0x12, 0xae},
     0x1846dce88, 0x1e7021014, 0x1e7021104, 0x1e702116c + 156, 0x1e701bdd9, 0x1e7020780},
};

static bool nm_task_write(uintptr_t address, const void *data, size_t size) {
    return vm_write(mach_task_self(), address, (vm_offset_t)data, (mach_msg_type_number_t)size) == KERN_SUCCESS;
}

// Before the render server makes its display. True when the stored values were set as well.
static bool nm_render_server_use_bgra8(void) {
    // The framebuffer in rows: QuartzCore's compression is another GPU's layout.
    setenv("CA_DISABLE_FRAMEBUFFER_COMPRESSION", "1", 1);
    setenv("CA_DISPLAY_EDR_HEADROOM", "1", 1);
    setenv("CA_FP16_MIN_HEADROOM", "1e30", 1);
    setenv("CA_ALLOW_EDR_MIRRORING", "0", 1);
    uuid_t cache = {};
    if (!_dyld_get_shared_cache_uuid(cache)) return false;
    void *start = dlsym(RTLD_DEFAULT, "CARenderServerStart");
    if (!start) return false;
    for (const NMQuartzCoreBuild &b : kNMQuartzCoreBuilds) {
        if (memcmp(b.cache, cache, sizeof cache) != 0) continue;
        const uintptr_t slide = (uintptr_t)ptrauth_strip(start, ptrauth_key_function_pointer) - b.renderServerStart;
        const float one = 1.0f, never = 1e30f;
        const uint8_t no = 0;
        const int64_t done = -1;
        // The answer before the token, so a reader that sees the token done sees the answer; and after it, over a query that was running.
        return nm_task_write(b.headroom + slide, &one, sizeof one) &&
               nm_task_write(b.threshold + slide, &never, sizeof never) &&
               nm_task_write(b.mirroring + slide, &no, sizeof no) &&
               nm_task_write(b.isVirtual + slide, &no, sizeof no) &&
               nm_task_write(b.isVirtualOnce + slide, &done, sizeof done) &&
               nm_task_write(b.isVirtual + slide, &no, sizeof no);
    }
    return false;
}
#endif
