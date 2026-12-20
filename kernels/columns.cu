// Bitwise BF16 order for specific four- and five-row cuBLAS layouts, separate dispatch for SM86/89.
// Each CTA completes its own output columns, including the native split reduction.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

constexpr int rows=Q4_ROWS;
static_assert(rows==4 || rows==5);
extern "C" int q4_column_rows(){ return rows; }

using u=unsigned;
using bf=__nv_bfloat16;
using pairbf=__nv_bfloat162;
__device__ __forceinline__ void product(float &v0,float &v1,float &v2,float &v3,
                                         u a0,u a1,u b0,u b1){
    u zero=0;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%5},{%7,%8},{%0,%1,%2,%3};"
        : "+f"(v0),"+f"(v1),"+f"(v2),"+f"(v3)
        : "r"(a0),"r"(zero),"r"(a1),"r"(b0),"r"(b1));
}

template<int K,int N,int S,int C,int DEPTH,int KIND>
__global__ void __launch_bounds__(32*S) columns(const u *__restrict__ x,const u *__restrict__ w,bf *__restrict__ out,
                        const bf *__restrict__ table){
    static_assert(K%S==0 && K/S%16==0 && N%C==0 && C%2==0);
    constexpr int width=K/S/2;
    constexpr int lane_block=rows*C/2;
    __shared__ pairbf sums[S][lane_block];
    int lane=threadIdx.x&31;
    int group=lane>>2;
    int idx=lane&3;
    int split=threadIdx.x>>5;
    int col=blockIdx.x*C;
    int j=col+group%C;
    // In a shared expert store the gate and value in adjacent pairs.
    if constexpr(KIND==2)j=j/2+(j%2)*(N/2);
    const u *a=x+(group%rows)*(K/2)+split*width+idx;
    const u *b=w+j*(K/2)+split*width+idx;
    float v0=0.f,v1=0.f,v2=0.f,v3=0.f;
    #pragma unroll DEPTH
    for(int t=0;t<width;t+=8)
        product(v0,v1,v2,v3,a[t],a[t+4],b[t],b[t+4]);
    if(group<rows && idx<C/2){
        sums[split][group*(C/2)+idx]=__floats2bfloat162_rn(v0,v1);
    }
    __syncthreads();
    if(threadIdx.x<lane_block){
        int p=threadIdx.x;
        int m=p/(C/2);
        int n=col+2*(p%(C/2));
        float2 r=__bfloat1622float2(sums[0][p]);
        #pragma unroll
        for(int i=1;i<S;i++){
            float2 y=__bfloat1622float2(sums[i][p]);
            r.x=__fadd_rn(r.x,y.x);
            r.y=__fadd_rn(r.y,y.y);
        }
        pairbf y=__floats2bfloat162_rn(r.x,r.y);
        if constexpr(KIND==2){
            bf act=table[__bfloat16_as_ushort(y.x)^32768u];
            out[m*(N/2)+n/2]=__hmul(act,y.y);
        }else{
            if constexpr(KIND==1){
                if(n<256){
                    y.x=table[__bfloat16_as_ushort(y.x)^32768u];
                    y.y=table[__bfloat16_as_ushort(y.y)^32768u];
                }
            }
            reinterpret_cast<pairbf*>(out+m*N+n)[0]=y;
        }
    }
}

template<int S,int N,int K,int KIND>
static int select_config(const u *x,const u *w,bf *out,const bf *table,int variant,cudaStream_t stream){
    #define GEMM(V,C,D) case V: columns<K,N,S,C,D,KIND><<<N/C,S*32,0,stream>>>(x,w,out,table);break
    switch(variant){
        GEMM(0,2,4);
        GEMM(1,2,8);
        GEMM(2,2,16);
        GEMM(3,4,4);
        GEMM(4,4,8);
        GEMM(5,4,16);
        GEMM(6,8,4);
        GEMM(7,8,8);
        GEMM(8,8,16);
        default: return cudaErrorInvalidValue;
    }
    #undef GEMM
    return cudaGetLastError();
}
extern "C" int q4_columns(const u *x,const u *w,bf *out,const bf *table,int kind,int variant,
                             cudaStream_t stream){
    if(!x || !w || !out || (kind && !table))return cudaErrorInvalidValue;
    switch(kind){
#if Q4_SM==86
        case 0: return select_config<16,256,2048,0>(x,w,out,table,variant,stream);
#elif Q4_SM==89
        case 0: return select_config<8,256,2048,0>(x,w,out,table,variant,stream);
#else
#error "Unsupported target"
#endif
        case 1: return select_config<16,272,8192,1>(x,w,out,table,variant,stream);
        case 2: return select_config<8,512,2048,2>(x,w,out,table,variant,stream);
        default: return cudaErrorInvalidValue;
    }
}
