/* SPDX-License-Identifier: BSD-2-Clause-Patent */
/* The GPU side of an indirect command buffer: one record per command, in a plain buffer whose
 * address is what an argument buffer holds for a `command_buffer`. The encoder writes a record
 * when the CPU encodes a command, the AIR compiler writes one for a shader's
 * render_command::draw_*() or compute_command::concurrent_dispatch_*(), and executeCommandsInBuffer:
 * draws from it while the commands a shader wrote have not come back to the CPU yet.
 *
 * Pipelines, buffers and threadgroup memory a shader sets go to a second place, an NmIcbState per
 * command, which exists only in processes whose shaders do that. What is in it is never read by the
 * GPU: the CPU encodes such commands once the shader has run. */
#ifndef AIR_TO_NIR_ICB_LAYOUT_H
#define AIR_TO_NIR_ICB_LAYOUT_H

#include <stddef.h>
#include <stdint.h>

enum {
    NM_ICB_KIND_NONE = 0,       /* no command: encoded nothing, or reset */
    NM_ICB_KIND_DRAW = 1,       /* args are MTLDrawPrimitivesIndirectArguments */
    NM_ICB_KIND_INDEXED16 = 2,  /* args are MTLDrawIndexedPrimitivesIndirectArguments, uint16 indices */
    NM_ICB_KIND_INDEXED32 = 3,  /* the same with uint32 indices */
    NM_ICB_KIND_DISPATCH = 4,   /* args are the threadgroups in the grid */
    NM_ICB_KIND_DISPATCH_THREADS = 5 /* args are the threads in the grid */
};

typedef struct NmIcbRecord {
    uint32_t args[5];       /* as the CP reads them for an indirect draw */
    uint32_t kind;          /* NM_ICB_KIND_* */
    uint32_t primitive;     /* MTLPrimitiveType */
    uint32_t from_shader;   /* 1: a shader wrote this record or the state after the CPU did */
    uint64_t index_base;    /* address of the index buffer the CPU encoded with, 0 if none */
    uint64_t index_address; /* where a shader's indices start */
    uint32_t threads[3];    /* of a dispatch, per threadgroup */
    uint32_t reset;         /* 1: reset on the GPU since the CPU read the record */
} NmIcbRecord;

/* In front of the first record; the address of a command_buffer is that of the record. */
typedef struct NmIcbHeader {
    uint64_t state;             /* address of the first NmIcbState, 0 if there are none */
    uint32_t state_bytes;       /* from one to the next */
    uint32_t fragment_buffers;  /* where in it the fragment stage's NmIcbBuffers begin */
    uint32_t reserved[4];
    uint32_t sink[8];           /* takes the stores for a state there is none of */
} NmIcbHeader;

typedef struct NmIcbBuffer {
    uint64_t address;
    uint32_t stride;            /* UINT32_MAX: the pipeline's */
    uint32_t reserved;
} NmIcbBuffer;

typedef struct NmIcbState {
    uint64_t pipeline;          /* its gpuResourceID, 0 if not set */
    uint32_t buffers_set[2];    /* a bit for each: vertex or kernel, fragment */
    uint32_t barrier;           /* 1: set, 2: cleared */
    uint32_t memory_set;        /* a bit for each threadgroup memory length */
    uint32_t reserved[2];
    uint32_t memory[32];
    /* The NmIcbBuffers of the vertex or kernel stage, then those of the fragment stage. */
} NmIcbState;

#define NM_ICB_RECORD_BYTES 64u
#define NM_ICB_RECORD_KIND_OFFSET 20u
#define NM_ICB_RECORD_INDEX_BASE_OFFSET 32u
#define NM_ICB_RECORD_INDEX_ADDRESS_OFFSET 40u
#define NM_ICB_RECORD_FROM_SHADER_OFFSET 28u
#define NM_ICB_RECORD_THREADS_OFFSET 48u
#define NM_ICB_HEADER_BYTES 64u
#define NM_ICB_HEADER_SINK_OFFSET 32u
#define NM_ICB_STATE_BUFFERS_SET_OFFSET 8u
#define NM_ICB_STATE_BARRIER_OFFSET 16u
#define NM_ICB_STATE_MEMORY_SET_OFFSET 20u
#define NM_ICB_STATE_MEMORY_OFFSET 32u
#define NM_ICB_STATE_BUFFERS_OFFSET 160u

#ifdef __cplusplus
static_assert(sizeof(NmIcbRecord) == NM_ICB_RECORD_BYTES, "NmIcbRecord is 64 bytes");
static_assert(offsetof(NmIcbRecord, kind) == NM_ICB_RECORD_KIND_OFFSET, "kind");
static_assert(offsetof(NmIcbRecord, index_base) == NM_ICB_RECORD_INDEX_BASE_OFFSET, "index_base");
static_assert(offsetof(NmIcbRecord, index_address) == NM_ICB_RECORD_INDEX_ADDRESS_OFFSET, "index_address");
static_assert(offsetof(NmIcbRecord, from_shader) == NM_ICB_RECORD_FROM_SHADER_OFFSET, "from_shader");
static_assert(offsetof(NmIcbRecord, threads) == NM_ICB_RECORD_THREADS_OFFSET, "threads");
static_assert(sizeof(NmIcbHeader) == NM_ICB_HEADER_BYTES, "NmIcbHeader is 64 bytes");
static_assert(offsetof(NmIcbHeader, sink) == NM_ICB_HEADER_SINK_OFFSET, "sink");
static_assert(sizeof(NmIcbBuffer) == 16, "NmIcbBuffer is 16 bytes");
static_assert(sizeof(NmIcbState) == NM_ICB_STATE_BUFFERS_OFFSET, "the buffers follow NmIcbState");
static_assert(offsetof(NmIcbState, buffers_set) == NM_ICB_STATE_BUFFERS_SET_OFFSET, "buffers_set");
static_assert(offsetof(NmIcbState, barrier) == NM_ICB_STATE_BARRIER_OFFSET, "barrier");
static_assert(offsetof(NmIcbState, memory_set) == NM_ICB_STATE_MEMORY_SET_OFFSET, "memory_set");
static_assert(offsetof(NmIcbState, memory) == NM_ICB_STATE_MEMORY_OFFSET, "memory");
#endif

#endif /* AIR_TO_NIR_ICB_LAYOUT_H */
