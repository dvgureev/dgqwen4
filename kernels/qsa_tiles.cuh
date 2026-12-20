#pragma once
#include <cuda_runtime.h>
#include <cub/block/block_scan.cuh>
using U = unsigned;
constexpr int K=512;
// Ordered IEEE bits, with a single representation of zero. QSA logits are
// nonnegative FP32, but the selector also accepts negative finite test scores.
__device__ __forceinline__ U key(float x){
    U u=x==0 ? 0u : __float_as_uint(x);
    return u^(u>>31 ? ~0u : (1u<<31));
}
// The first radix step bins 18-bit prefixes around the common exponents.
// Saturated buckets keep their full outside range; subsequent steps narrow
// it by up to nine bits, including on equal, negative and subnormal values.
// Independently keep the best K in each interval. K global winners
// remain in the concatenation. Selection there preserves the same first
// ties by construction, including a partial last interval.
template<int ITEMS,int H,int PART,bool MERGE> __global__ void __launch_bounds__(512)
tile_k(const float *x,const int *len,int *ids,int width,int stride,int *work,int parts){
    constexpr int SZ=K*ITEMS;
    int r=blockIdx.y,t=threadIdx.x,n=len[r];
    int part=blockIdx.x;
    x+=size_t(r)*stride;
    if(parts>1)work+=r*parts*K;
    ids+=r*K;
    int offset=0;
    if(n>width)n=0;
    if constexpr(MERGE){
        if(n<=PART)return;
        static_assert(SZ>=K*(262144/PART));
        int last=(n-1)/PART;
        n=K*last+min(K,n-PART*last);
    }else{
        if(part && part*PART>=n)return;
        if(n>PART){
            offset=part*PART;
            ids=work+part*K;
            x+=offset;
            n=min(PART,n-offset);
        }
    }
    if(n<=K){
        ids[t]=t<n ? offset+t : -1;
        return;
    }
    U keys[ITEMS];
    #pragma unroll
    for(int i=0;i<ITEMS;i++){
        int j=t+i*K;
        keys[i]=j<n ? key(x[MERGE?work[j]:j]) : 0u;
    }
    __shared__ int hist[H][K];
    __shared__ uint2 pick;
    using Scan=cub::BlockScan<int,K>;
    __shared__ Scan::TempStorage scan;
    U lo=1, hi=~0u;
    int k=K;
    for(int pass=0;pass<6 && lo!=hi;pass++){
        int sh=pass ? max(0,23-__clz(lo^hi)) : 18;
        U base=pass ? ((lo>>sh)&~511u) : ((0xc1000000u>>18)-256u);
        #pragma unroll
        for(int j=0;j<H;j++)hist[j][t]=0;
        __syncthreads();
        int* sub=hist[t&(H-1)];
        #pragma unroll
        for(int i=0;i<ITEMS;i++){
            U v=keys[i];
            if(v>=lo && v<=hi){
                int bin=max(0,min(511,int((v>>sh)-base)));
                atomicAdd(sub+bin,1);
            }
        }
        __syncthreads();
        int count=0;
        #pragma unroll
        for(int j=0;j<H;j++)count+=hist[j][511-t];
        int before;
        Scan(scan).ExclusiveSum(count,before);
        if(k>before && k<=before+count)pick=make_uint2(511-t,k-before);
        __syncthreads();
        uint2 sel=pick;
        k=sel.y;
        U low=(base+sel.x)<<sh;
        U high=low|((1u<<sh)-1u);
        if(pass || sel.x>0)lo=max(lo,low);
        if(pass || sel.x<511)hi=min(hi,high);
    }
    constexpr int N=(ITEMS+31)/32;
    __shared__ uint2 sets[K*N];
    #pragma unroll
    for(int i=0;i<ITEMS;i++){
        U gt=__ballot_sync(~0u,keys[i]>lo);
        U eq=__ballot_sync(~0u,keys[i]==lo);
        if(!(t&31))sets[(i*K+t)>>5]=make_uint2(gt,eq);
    }
    __syncthreads();
    uint2 partbits[N];
    int sum=0;
    #pragma unroll
    for(int i=0;i<N;i++){
        int p=N*t+i;
        partbits[i]=p*32<SZ ? sets[p] : make_uint2(0,0);
        sum+=__popc(partbits[i].x)+(__popc(partbits[i].y)<<16);
    }
    U before;
    using Final=cub::BlockScan<U,K>;
    __shared__ Final::TempStorage last;
    Final(last).ExclusiveSum(U(sum),before);
    U gt=before&65535u;
    U eq=U(before)>>16;
    int strict=K-k;
    #pragma unroll
    for(int i=0;i<N;i++){
        int start=(t*N+i)*32;
        U xbits=partbits[i].x;
        while(xbits && gt<U(strict)){
            int j=start+__ffs(xbits)-1;
            ids[gt++]=MERGE?work[j]:offset+j;
            xbits&=xbits-1;
        }
        U ebits=partbits[i].y;
        while(ebits && eq<U(k)){
            int j=start+__ffs(ebits)-1;
            ids[strict+eq++]=MERGE?work[j]:offset+j;
            ebits&=ebits-1;
        }
    }
}

template<int NUM,int H=8,int MAX=262144> int tiles(const float *x,const int *len,int *ids,int rows,int width,int stride,int *work,int bytes,cudaStream_t stream){
    constexpr int size=NUM*K;
    int parts=(width+size-1)/size;
    if(width>MAX || width<=0 || (parts>1 && parts*K*4LL*rows>bytes) || !work)return cudaErrorInvalidValue;
    tile_k<NUM,H,size,false><<<dim3(parts,rows),K,0,stream>>>(x,len,ids,width,stride,work,parts);
    if(parts>1){
        tile_k<MAX/size,4,size,true><<<dim3(1,rows),K,0,stream>>>(x,len,ids,width,stride,work,parts);
    }
    return cudaGetLastError();
}
