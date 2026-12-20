// Lossless BF16 storage for K=2048, N divisible by 8. Four pairs fit
// three words when both magnitudes are within a known 11-bit window.
// A whole 8 x 128 panel stays verbatim if any one value does not fit.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

using u=unsigned;
using bf=__nv_bfloat16;

constexpr u keep=0x87ff87ffu,slot=0x78007800u;

__device__ __forceinline__ void expand(u a,u b,u c,u &d0,u &d1,u &d2,u &d3,u bias){
    d0=(a&keep)+bias;
    d1=(b&keep)+bias;
    d2=(c&keep)+bias;
    d3=(((a&slot)>>11)|((b&slot)>>7)|((c&0x38003800u)>>3)|((c&0x40004000u)<<1))+bias;
}

__global__ void detect(const u *raw,u *count,u *flags,u bias){
    int lane=threadIdx.x&31,k=threadIdx.x/32,p=blockIdx.x;
    int row=p*8+(lane>>2),idx=row*1024+k*64+(lane&3);
    u high=0u;
    #pragma unroll
    for(int i=0;i<16;i++){
        u x=raw[idx+i*4];
        // Unsigned underflow is an exception.
        high|=((x&32767u)-bias) | (((x>>16)&32767u)-bias);
    }
    __shared__ u bad[16];
    int outside=__any_sync(~0u,high>=2048u);
    if(!lane)bad[k]=outside;
    __syncthreads();
    if(!k){
        u mask=__ballot_sync(~0u,lane<16 && bad[lane&15]);
        if(!lane){
            flags[p]=mask;
            count[p]=48+__popc(mask);
        }
    }
}

__global__ void encode(const u *raw,const u *pref,const u *flags,uint2 *meta,uint4 *data,u bias){
    int lane=threadIdx.x&31,k=threadIdx.x/32,p=blockIdx.x;
    int row=p*8+(lane>>2),idx=row*1024+k*64+(lane&3);
    u mask=flags[p],base=p?pref[p-1]:0u;
    if(!threadIdx.x)meta[p]=make_uint2(base,mask);
    u vec=base+3*k+__popc(mask&((1u<<k)-1u));
    bool plain=(mask>>k)&1;
    u v[16];
    #pragma unroll
    for(int t=0;t<16;t++)v[t]=raw[idx+t*4];
    if(!plain){
        #pragma unroll
        for(int i=0;i<16;i++)v[i]-=bias;
        #pragma unroll
        for(int t=0;t<4;t++){
            u aux=v[12+t];
            v[t]=(v[t]&keep)|((aux<<11)&slot);
            v[4+t]=(v[4+t]&keep)|((aux<<7)&slot);
            v[8+t]=(v[8+t]&keep)|((aux<<3)&0x38003800u)|((aux>>1)&0x40004000u);
        }
    }
    #pragma unroll
    for(int t=0;t<4;t++)if(plain || t<3)
        data[(vec+t)*32+lane]=make_uint4(v[4*t],v[4*t+1],v[4*t+2],v[4*t+3]);
}

__device__ __forceinline__ void read_pack(const uint4 *src,bool plain,u bias,u (&v)[16]){
    uint4 a=src[0],b=src[32],c=src[64];
    if(plain){
        uint4 d=src[96];
        v[0]=a.x;v[1]=a.y;v[2]=a.z;v[3]=a.w;
        v[4]=b.x;v[5]=b.y;v[6]=b.z;v[7]=b.w;
        v[8]=c.x;v[9]=c.y;v[10]=c.z;v[11]=c.w;
        v[12]=d.x;v[13]=d.y;v[14]=d.z;v[15]=d.w;
    }else{
        expand(a.x,b.x,c.x,v[0],v[4],v[8],v[12],bias);
        expand(a.y,b.y,c.y,v[1],v[5],v[9],v[13],bias);
        expand(a.z,b.z,c.z,v[2],v[6],v[10],v[14],bias);
        expand(a.w,b.w,c.w,v[3],v[7],v[11],v[15],bias);
    }
}

__global__ void validate(const u *raw,const uint2 *meta,const uint4 *data,u *errors,u bias,u limit){
    int lane=threadIdx.x&31,k=threadIdx.x/32,p=blockIdx.x;
    int row=p*8+(lane>>2),idx=row*1024+k*64+(lane&3);
    uint2 head=meta[p];
    u off=head.x+3*k+__popc(head.y&((1u<<k)-1u));
    bool plain=(head.y>>k)&1u;
    if(off>limit || off+3+plain>limit){atomicAdd(errors+1,1u);return;}
    u v[16];
    read_pack(data+off*32+lane,plain,bias,v);
    int bad=0;
    #pragma unroll
    for(int i=0;i<16;i++){
        u d=raw[idx+i*4]^v[i];
        bad+=int((d&65535u)!=0)+int((d>>16)!=0);
    }
    if(bad)atomicAdd(errors,u(bad));
}

__device__ __forceinline__ void product(float &v0,float &v1,float &v2,float &v3,
                                         u a0,u a1,u b0,u b1){
    u zero=0;
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%5},{%7,%8},{%0,%1,%2,%3};"
        : "+f"(v0),"+f"(v1),"+f"(v2),"+f"(v3)
        : "r"(a0),"r"(zero),"r"(a1),"r"(b0),"r"(b1));
}

template<int W,int UNROLL,int M>
__global__ void linear(const u *__restrict__ x,const uint4 *__restrict__ b,const uint2 *__restrict__ meta,
                       bf *__restrict__ out,int n,u bias){
    int lane=threadIdx.x&31,group=lane>>2;
    int p=blockIdx.x*W+(threadIdx.x>>5);
    static_assert(M==4 || M==5);
    int offs=(M==4 ? group&3 : group<5 ? group : 0)*1024+(lane&3);
    uint2 head=meta[p];
    float v0=0.f,v1=0.f,v2=0.f,v3=0.f;
    #pragma unroll UNROLL
    for(int k=0;k<16;k++){
        u vec=head.x+k*3+__popc(head.y&((1u<<k)-1u));
        const uint4 *src=b+vec*32+lane;
        u av[16];
        u bv[16];
        read_pack(src,(head.y>>k)&1u,bias,bv);
        #pragma unroll
        for(int i=0;i<16;i++)av[i]=x[offs+k*64+i*4];
        #pragma unroll
        for(int j=0;j<16;j+=2)product(v0,v1,v2,v3,av[j],av[j+1],bv[j],bv[j+1]);
    }
    if(group<M){
        auto y=reinterpret_cast<__nv_bfloat162*>(out+group*n+p*8);
        y[lane&3]=__floats2bfloat162_rn(v0,v1);
    }
}

static bool valid(int n,u bias){return n>0 && n<=124160 && n%64==0 && bias<=30720u;}

extern "C" int counts(const u *raw,u *count,u *flags,int n,u bias,cudaStream_t stream){
    if(!valid(n,bias))return cudaErrorInvalidValue;
    detect<<<n/8,512,0,stream>>>(raw,count,flags,bias);
    return cudaGetLastError();
}
extern "C" int prepare(const u *raw,const u *pref,const u *flags,uint2 *meta,uint4 *data,
                       u *errors,int n,u bias,u limit,cudaStream_t stream){
    if(!valid(n,bias) || limit<6u*n || limit>8u*n)return cudaErrorInvalidValue;
    encode<<<n/8,512,0,stream>>>(raw,pref,flags,meta,data,bias*65537u);
    validate<<<n/8,512,0,stream>>>(raw,meta,data,errors,bias*65537u,limit);
    return cudaGetLastError();
}
template<int M>
static int launch(const u *x,const uint4 *b,const uint2 *meta,bf *out,int n,int v,u bias,cudaStream_t stream){
    if(!valid(n,bias))return cudaErrorInvalidValue;
    #define CASE(V,W,U) case V: linear<W,U,M><<<n/(8*W),32*W,0,stream>>>(x,b,meta,out,n,bias*65537u); break
    switch(v){
        CASE(0,1,1);
        CASE(1,1,2);
        CASE(2,2,1);
        CASE(3,2,2);
        CASE(4,4,1);
        CASE(5,4,2);
        CASE(6,4,4);
        CASE(7,8,2);
        CASE(8,1,4);
        CASE(9,1,8);
        CASE(10,2,4);
        CASE(11,2,8);
        default: return cudaErrorInvalidValue;
    }
    #undef CASE
    return cudaGetLastError();
}
extern "C" int apply(const u *x,const uint4 *b,const uint2 *meta,bf *out,int n,int v,u bias,cudaStream_t stream){
    return launch<4>(x,b,meta,out,n,v,bias,stream);
}
extern "C" int apply5(const u *x,const uint4 *b,const uint2 *meta,bf *out,int n,int v,u bias,cudaStream_t stream){
    return launch<5>(x,b,meta,out,n,v,bias,stream);
}
