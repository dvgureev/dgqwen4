// Lossless packing for two-rank BF16 sums. One warp encodes 128 values.
// 128 sign+mantissa bytes, 64 exponent nibbles, 8 bytes of range/exceptions.
// A rejected group invalidates the entire tensor on both ranks before use.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace exact {
constexpr unsigned FULL = 0xffffffffu;
constexpr int GROUP = 128;
constexpr int BYTES = 200;
constexpr int THREADS = 256;

__device__ __forceinline__ unsigned before(int lane, unsigned mask) {
    return __popc(((1u << lane) - 1u) & mask);
}

__global__ void encode(const uint64_t* __restrict__ src, uint8_t* __restrict__ out,
                       int* __restrict__ rejected, int groups) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int g = t / 32, lane = t % 32;
    if (g >= groups) return;
    uint64_t x = src[t];
    unsigned exps[4], m = 0, emax = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned v = (x >> (j * 16)) & 0xffff;
        exps[j] = (v >> 7) & 255;
        emax = max(emax, exps[j]);
        m |= ((v & 127) | ((v >> 8) & 128)) << (8*j);
    }
    emax = __reduce_max_sync(FULL, emax);
    unsigned nibbles = 0;
    bool any = false;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned d = exps[j] == 0 ? 14 : (emax-exps[j] <= 13 ? emax-exps[j] : 15);
        any |= d == 15;
        nibbles |= d << (4*j);
    }
    uint64_t h = emax;
    unsigned start = 1;
    if (__any_sync(FULL, any)) {
        uint64_t local = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            bool escape = ((nibbles >> (4*j)) & 15) == 15;
            unsigned mask = __ballot_sync(FULL, escape);
            unsigned pos = start + before(lane, mask);
            if (escape && pos < 8) local |= uint64_t(exps[j]) << (8*pos);
            start += __popc(mask);
        }
        h |= __reduce_or_sync(FULL, unsigned(local));
        h |= uint64_t(__reduce_or_sync(FULL, unsigned(local >> 32))) << 32;
    }
    if (lane == 0) {
        if (start > 8 || emax == 255) atomicExch(rejected, 1);
        reinterpret_cast<uint64_t*>(out + groups*192)[g] = h;
    }
    reinterpret_cast<uint32_t*>(out)[t] = m;
    reinterpret_cast<uint16_t*>(out + groups*128)[t] = nibbles;
}

__global__ void decode_sum(const uint8_t* __restrict__ packed, const uint64_t* __restrict__ src,
                           uint64_t* __restrict__ dst, int groups) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int g = t / 32, lane = t % 32;
    if (g >= groups) return;
    unsigned m = reinterpret_cast<const uint32_t*>(packed)[t];
    unsigned nibbles = reinterpret_cast<const uint16_t*>(packed + groups*128)[t];
    uint64_t h = reinterpret_cast<const uint64_t*>(packed + groups*192)[g];
    unsigned emax = h & 255;
    uint64_t x = 0;
    unsigned start = 1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned d = (nibbles >> (4*j)) & 15;
        unsigned mask = __ballot_sync(FULL, d == 15);
        unsigned pos = start + before(lane, mask);
        unsigned e = d == 14 ? 0 : d == 15 ? (h >> (8*(pos & 7))) & 255 : emax-d;
        start += __popc(mask);
        unsigned a = (m >> (j*8)) & 255;
        x |= uint64_t((a & 127) | (e<<7) | ((a & 128)<<8)) << (j*16);
    }
    if (!src) {
        dst[t] = x;
        return;
    }
    uint64_t y = src[t];
    uint64_t sum = 0;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        unsigned a = x >> (j*32), b = y >> (j*32);
        __nv_bfloat162 u = __halves2bfloat162(__ushort_as_bfloat16(a), __ushort_as_bfloat16(a>>16));
        __nv_bfloat162 v = __halves2bfloat162(__ushort_as_bfloat16(b), __ushort_as_bfloat16(b>>16));
        __nv_bfloat162 z = __hadd2(u, v);
        sum |= uint64_t(__bfloat16_as_ushort(z.x)) << (j*32);
        sum |= uint64_t(__bfloat16_as_ushort(z.y)) << (j*32+16);
    }
    dst[t] = sum;
}

inline int grid(int groups) { return (groups + (THREADS/32 - 1)) / (THREADS/32); }
} // namespace exact
