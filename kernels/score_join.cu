// Exact vocabulary join in a standalone TP2 benchmark. No arithmetic on logits.
// Four 14-bit BF16 codes and one eight-bit ticket in one aligned packet.
// A separate packet handles every unencodable group (including NaN payloads).
#include "mailbox.cu"
constexpr int cols=124160/4;
constexpr word mark=word(0x3fff)<<42;

__device__ __forceinline__ word pack4(word a,bool &bad) {
    word ret=0;
    bad=false;
    #pragma unroll
    for(int j=0;j<4;j++) {
        unsigned raw=us(a>>(16*j)),m=raw&32767u;
        // Reserve magnitude 0 for either signed zero, 8191 for escape.
        bad|=m!=0u && (m<=0x3000u || m>=0x4fffu);
        unsigned v=((raw>>2)&0x2000u)|(m ? ((m-0x3000u)&8191u) : 0u);
        ret|=word(v)<<(14*j);
    }
    return ret;
}

__device__ __forceinline__ word expand4(word a) {
    word ret=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        unsigned code=(a>>(14*j))&16383u,m=code&8191u;
        ret|=word(((code&8192u)<<2)|(m?m+0x3000u:0u))<<(16*j);
    }
    return ret;
}

template<int L,int C>
__global__ void join_packed(const word *src,word *out,word *boxes,unsigned *sequence,int n,int rank) {
    int lane=blockDim.x*blockIdx.x+threadIdx.x;
    int pitch=gridDim.x*blockDim.x;
    if(lane>=n) return;
    unsigned old=atomicOr(sequence+lane,0x80000000u);
    if(old>>31) __trap();
    unsigned ticket=(old+1)&255u;
    int parity=ticket&1;
    word tag=word(ticket)<<56;
    word *send=boxes+(rank*2+parity)*2*n;
    word *recv=boxes+((1-rank)*2+parity)*2*n;
    unsigned *escapes=sequence+(1+parity)*n;
    word start=clock64();
    #pragma unroll
    for(int base=0;base<L;base+=C) {
        word local[C];
        #pragma unroll
        for(int j=0;j<C;j++){
            int i=lane+(base+j)*pitch;
            if(i<n){
                word a=src[i];
                local[j]=a;
                bool bad;
                word packet=pack4(a,bad);
                if(bad){
                    // Increment only when this specific parity and address
                    // carry an escape. The previous auxiliary packet can
                    // therefore never satisfy this new ticket.
                    unsigned next=(escapes[i]+1)&1023u;
                    escapes[i]=next;
                    slot(send[n+i]).store((word(next)<<32)|(a>>32),cuda::memory_order_relaxed);
                    packet=mark|(word(next)<<32)|unsigned(a);
                }
                slot(send[i]).store(tag|packet,cuda::memory_order_relaxed);
            }
        }
        #pragma unroll
        for(int j=0;j<C;j++){
            int i=lane+(base+j)*pitch;
            if(i<n){
                word packet;
                while(true){
                    packet=slot(recv[i]).load(cuda::memory_order_relaxed);
                    if(((packet^tag)>>56)==0) break;
                    if(clock64()-start>32000000000ULL) __trap();
                }
                word b=expand4(packet);
                if((packet&mark)==mark){
                    word auxiliary;
                    while(true){
                        auxiliary=slot(recv[n+i]).load(cuda::memory_order_relaxed);
                        if((((auxiliary^packet)>>32)&1023u)==0) break;
                        if(clock64()-start>32000000000ULL) __trap();
                    }
                    b=(auxiliary<<32)|unsigned(packet);
                }
                int pos=i+(i/cols)*cols;
                out[pos+rank*cols]=local[j];
                out[pos+(1-rank)*cols]=b;
            }
        }
    }
    atomicExch(sequence+lane,ticket);
}

extern "C" int join_scores(const word *src,word *out,word *boxes,unsigned *sequence,
                            int m,int rank,int v,cudaStream_t stream) {
    if((m!=4 && m!=5) || (rank!=0 && rank!=1))return cudaErrorInvalidValue;
    int n=m*cols;
    #define DISPATCH(ID,L,C,T) case ID: join_packed<L,C><<<(n+L*T-1)/(L*T),T,0,stream>>>(src,out,boxes,sequence,n,rank);break
    // Limit grids to 102 blocks. Each lane owns its own fixed sequence.
    // Different launch configurations use separate sequence/packet arrays.
    switch(v) {
        DISPATCH(0,4,4,512);
        DISPATCH(1,8,8,256);
        DISPATCH(2,8,4,256);
        DISPATCH(3,8,2,256);
        DISPATCH(4,16,16,128);
        DISPATCH(5,16,8,128);
        DISPATCH(6,16,4,128);
        DISPATCH(7,16,2,128);
        DISPATCH(8,12,12,128);
        DISPATCH(9,12,4,128);
        DISPATCH(10,6,6,256);
        DISPATCH(11,6,3,256);
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
