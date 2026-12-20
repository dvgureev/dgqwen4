// Standalone TP2 all-gather. Preserve the exact input bit patterns,
// including int32 packets and NaNs, and interleave rank slices on write.
#include "mailbox.cu"

template<int W,int L>
__global__ void join_rows(const us *src,us *out,word *boxes,unsigned *sequence,int n,int rank) {
    int lane=blockDim.x*blockIdx.x+threadIdx.x;
    int pitch=(n+2)/3;
    int step_size=gridDim.x*blockDim.x;
    if(lane>=pitch) return;
    unsigned old=atomicOr(sequence+lane,0x80000000u);
    if(old>>31) __trap();
    unsigned step=(old+1)&65535u;
    int parity=step&1;
    int stride=(pitch+15)&~15;
    word *send=boxes+(rank*2+parity)*stride;
    word *recv=boxes+((1-rank)*2+parity)*stride;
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
                if(i<n) local[k]|=word(src[i])<<(16*j);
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
                    int dst=i+(i/W)*W;
                    out[dst+rank*W]=us(local[k]>>(16*j));
                    out[dst+(1-rank)*W]=us(val>>(16*j));
                }
            }
        }
    }
    atomicExch(sequence+lane,step);
}

extern "C" int join_launch(const us *src,us *out,word *boxes,unsigned *sequence,
                            int m,int width,int rank,cudaStream_t stream) {
    if(m<1 || m>20 || (rank!=0 && rank!=1)) return cudaErrorInvalidValue;
    int n=m*width;
    if(width==1024 && (m==1 || m==4 || m==5 || m==16 || m==20)) {
        if(m==1) join_rows<1024,1><<<3,128,0,stream>>>(src,out,boxes,sequence,n,rank);
        else join_rows<1024,2><<<(n+767)/768,128,0,stream>>>(src,out,boxes,sequence,n,rank);
    } else if(width==2368 && m==1) {
        join_rows<2368,1><<<7,128,0,stream>>>(src,out,boxes,sequence,n,rank);
    } else if(width==124160 && (m==4 || m==5)) {
        // At most 102 blocks on 128-SM Ada. No inter-block barrier.
        join_rows<124160,8><<<(n+6143)/6144,256,0,stream>>>(src,out,boxes,sequence,n,rank);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
