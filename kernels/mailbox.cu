// Single-stream TP2 packet exchange for small contiguous BF16 tensors.
// See tiny.cu for the baseline and standalone two-thread experiment.
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
using word = unsigned long long;
using slot = cuda::atomic_ref<word,cuda::thread_scope_system>;
using bf = __nv_bfloat16;
using us = unsigned short;
#ifndef Q4_MAIL_ROWS
#define Q4_MAIL_ROWS 6
#endif
static_assert(Q4_MAIL_ROWS==6 || Q4_MAIL_ROWS==24);
constexpr int elements=2048*Q4_MAIL_ROWS, capacity=elements/3;
static_assert(3*capacity==elements);
extern "C" int mailbox_capacity(){ return capacity; }
static_assert(sizeof(word)==8 && alignof(word)>=slot::required_alignment);

// 3 BF16 plus a ticket per aligned atomic packet. There are no system-scope
// read-modify-write instructions. The two streams are serialized locally.
// To reuse a slot from i, a sender must first have seen the peer's packet
// for i+1. The peer therefore already consumed the packet for i. Each size has
// separate persistent storage. Calls on secondary communicators are excluded.
template<int L>
__global__ void transfer(const bf *src,bf *dst,word *boxes,unsigned *sequence,int n,int rank) {
    int lane=blockDim.x*blockIdx.x+threadIdx.x;
    int pitch=(n+2)/3;
    int step_size=gridDim.x*blockDim.x;
    if (lane>=pitch) return;
    // If this collective is mistakenly used concurrently, fail loudly.
    unsigned old=atomicOr(sequence+lane,0x80000000u);
    if(old>>31) __trap();
    unsigned step=(old+1)&65535u;
    int parity=step&1;
    word *send=boxes+(rank*2+parity)*capacity;
    word *recv=boxes+((1-rank)*2+parity)*capacity;
    word tag=word(step)<<48;
    word local[L];
    #pragma unroll
    for(int k=0;k<L;k++) {
        int p=lane+k*step_size;
        local[k]=tag;
        if(p<pitch) {
            #pragma unroll
            for(int j=0;j<3;j++) {
                int i=p+j*pitch;
                if(i<n) local[k]|=word(__bfloat16_as_ushort(src[i]))<<(16*j);
            }
            slot(send[p]).store(local[k],cuda::memory_order_relaxed);
        }
    }
    word start=clock64();
    #pragma unroll
    for(int k=0;k<L;k++) {
        int p=lane+k*step_size;
        if(p<pitch) {
            word val;
            while(true) {
                val=slot(recv[p]).load(cuda::memory_order_relaxed);
                if(((val^tag)>>48)==0) break;
                if(clock64()-start>32000000000ULL) __trap();
            }
            #pragma unroll
            for(int j=0;j<3;j++) {
                int i=p+j*pitch;
                if(i<n) {
                    bf a=__ushort_as_bfloat16(us(local[k]>>(16*j)));
                    bf b=__ushort_as_bfloat16(us(val>>(16*j)));
                    dst[i]=__hadd(a,b);
                }
            }
        }
    }
    atomicExch(sequence+lane,step);
}

extern "C" int mailbox_map(void *ptr,size_t bytes,void **device){
    auto r=cudaHostRegister(ptr,bytes,cudaHostRegisterMapped);
    if(r!=cudaSuccess) return r;
    r=cudaHostGetDevicePointer(device,ptr,0);
    if(r!=cudaSuccess) cudaHostUnregister(ptr);
    return r;
}
extern "C" int mailbox_unmap(void *ptr){ return cudaHostUnregister(ptr); }
extern "C" int mailbox_sum(const bf *src,bf *dst,word *boxes,unsigned *sequence,
                            int n,int rank,cudaStream_t stream) {
    if(n<2048 || n>elements || n%2048 || (rank!=0 && rank!=1))
        return cudaErrorInvalidValue;
    if(n==2048) {
        transfer<1><<<(n+383)/384,128,0,stream>>>(src,dst,boxes,sequence,n,rank);
    } else {
        transfer<2><<<(n+767)/768,128,0,stream>>>(src,dst,boxes,sequence,n,rank);
    }
    return cudaGetLastError();
}
