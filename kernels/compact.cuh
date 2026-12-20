// Isolated alternative codec, 188 bytes per warp or a variable tail with 196 bytes of capacity.
// Validity is reduced on both ranks before using any part of the tensor.
// The caller allocates two flag ints: [reject, num_exception_bytes].
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace exact {
constexpr unsigned FULL = 0xffffffffu;
constexpr int GROUP = 128;
#ifdef Q4_VARIABLE
// 23-bit offsets in the header limit the tail to 8 MiB over 524288 groups.
constexpr int TAIL = 16;
#else
constexpr int TAIL = 8;
#endif
constexpr int BYTES = 180+TAIL;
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
    unsigned exp[4], m=0, sum=0, nz=0, peak=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned v = (x >> (j*16)) & 65535;
        exp[j] = (v >> 7) & 255;
        nz += exp[j]!=0;
        sum += exp[j];
        peak = max(peak, exp[j]);
        m |= ((v&127) | ((v>>8)&128)) << (j*8);
    }
    peak = __reduce_max_sync(FULL,peak);
    nz = __reduce_add_sync(FULL,nz);
    sum = __reduce_add_sync(FULL,sum);
    unsigned base = min((sum+nz/2)/max(nz,1u)+2,254u);
    bool zeros = nz<=123;
    unsigned limit = zeros ? 6 : 7;
    unsigned word=0, count=0, pos[4];
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned d = base-exp[j];
        unsigned code = zeros && exp[j]==0 ? 6 : d<limit ? d : 7;
        unsigned mask = __ballot_sync(FULL,code==7);
        pos[j] = count+before(lane,mask);
        count += __popc(mask);
        word |= code<<(3*j);
    }
    unsigned start=0;
    if (lane==0 && count) start=atomicAdd(rejected+1,int(count));
    start=__shfl_sync(FULL,start,0);
    if (peak==255 || start+count>unsigned(groups)*TAIL || groups>524288) {
        if(lane==0) atomicExch(rejected,1);
        return;
    }
    if (lane==0) reinterpret_cast<unsigned*>(out+groups*176)[g] =
        (base<<24) | (unsigned(zeros)<<23) | start;
    #pragma unroll
    for(int j=0;j<4;++j) {
        if (((word>>(j*3))&7)==7) out[groups*180+start+pos[j]]=exp[j];
    }
    reinterpret_cast<uint32_t*>(out)[t]=m;
    out[groups*128+t]=word;
    unsigned upper=word>>8;
    unsigned other=__shfl_xor_sync(FULL,upper,16);
    if (lane<16) out[groups*160+g*16+lane]=upper | (other<<4);
}

__global__ void decode_sum(const uint8_t* __restrict__ packed, const uint64_t* __restrict__ src,
                           uint64_t* __restrict__ dst, int groups) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int g = t / 32, lane = t % 32;
    if (g >= groups) return;
    unsigned m = reinterpret_cast<const uint32_t*>(packed)[t];
    unsigned byte = packed[groups*160+g*16+(lane&15)];
    unsigned word = packed[groups*128+t] | (((byte>>((lane>>4)*4))&15)<<8);
    unsigned h = reinterpret_cast<const uint32_t*>(packed+groups*176)[g];
    unsigned base=h>>24, zeros=(h>>23)&1, start=h&0x7fffff;
    uint64_t x=0;
    #pragma unroll
    for(int j=0;j<4;++j) {
        unsigned code=(word>>(3*j))&7;
        unsigned mask=__ballot_sync(FULL,code==7);
        unsigned pos=start+before(lane,mask);
        unsigned e = (zeros && code==6) ? 0 : base-code;
        if (code==7 && pos<unsigned(groups)*TAIL) e=packed[groups*180+pos];
        start+=__popc(mask);
        unsigned a=(m>>(j*8))&255;
        x |= uint64_t((a&127)|(e<<7)|((a&128)<<8)) << (j*16);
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
