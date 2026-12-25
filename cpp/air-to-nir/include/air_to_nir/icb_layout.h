/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* The GPU side of an indirect command buffer: one record per command, in a plain buffer whose
 * address is what an argument buffer holds for a `command_buffer`. The encoder writes a record
 * when the CPU encodes a command, the AIR compiler writes one for a shader's
 * render_command::draw_*(), and executeCommandsInBuffer: draws from it while the commands a shader
 * wrote have not come back to the CPU yet. */
#ifndef AIR_TO_NIR_ICB_LAYOUT_H
#define AIR_TO_NIR_ICB_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

enum {
    NM_ICB_KIND_NONE = 0,       /* no command: encoded nothing, or reset */
    NM_ICB_KIND_DRAW = 1,       /* args are MTLDrawPrimitivesIndirectArguments */
    NM_ICB_KIND_INDEXED16 = 2,  /* args are MTLDrawIndexedPrimitivesIndirectArguments, uint16 indices */
    NM_ICB_KIND_INDEXED32 = 3   /* the same with uint32 indices */
};

typedef struct NmIcbRecord {
    uint32_t args[5];       /* as the CP reads them for an indirect draw */
    uint32_t kind;          /* NM_ICB_KIND_* */
    uint32_t primitive;     /* MTLPrimitiveType */
    uint32_t from_shader;   /* 1: a shader wrote this record after the CPU did */
    uint64_t index_base;    /* address of the index buffer the CPU encoded with, 0 if none */
    uint64_t index_address; /* where a shader's indices start */
    uint32_t reserved[4];
} NmIcbRecord;

#define NM_ICB_RECORD_BYTES 64u
#define NM_ICB_RECORD_KIND_OFFSET 20u
#define NM_ICB_RECORD_INDEX_BASE_OFFSET 32u
#define NM_ICB_RECORD_INDEX_ADDRESS_OFFSET 40u

#ifdef __cplusplus
static_assert(sizeof(NmIcbRecord) == NM_ICB_RECORD_BYTES, "NmIcbRecord is 64 bytes");
static_assert(offsetof(NmIcbRecord, kind) == NM_ICB_RECORD_KIND_OFFSET, "kind");
static_assert(offsetof(NmIcbRecord, index_base) == NM_ICB_RECORD_INDEX_BASE_OFFSET, "index_base");
static_assert(offsetof(NmIcbRecord, index_address) == NM_ICB_RECORD_INDEX_ADDRESS_OFFSET, "index_address");
#endif

#endif /* AIR_TO_NIR_ICB_LAYOUT_H */
