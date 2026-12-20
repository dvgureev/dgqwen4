// Enumerate and replay BF16 algorithms for an explicitly transposed weight.
// One process, one device and one originating stream per plan. No model pointers retained.
#include <cublasLt.h>
#include <cstdint>
#include <new>
#include <algorithm>
#include <array>

namespace {
constexpr int kMax = 64;
struct Plan {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t w{}, x{}, y{};
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulHeuristicResult_t candidates[kMax]{};
    int count{};
    ~Plan() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (y) cublasLtMatrixLayoutDestroy(y);
        if (x) cublasLtMatrixLayoutDestroy(x);
        if (w) cublasLtMatrixLayoutDestroy(w);
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (handle) cublasLtDestroy(handle);
    }
    bool configure(int n, int m, int k, int ref, size_t limit) {
        cublasOperation_t trans=CUBLAS_OP_T;
        if (cublasLtCreate(&handle) ||
            cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F) ||
            cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)) ||
            cublasLtMatrixLayoutCreate(&w,CUDA_R_16BF,k,m,k) ||
            cublasLtMatrixLayoutCreate(&x,CUDA_R_16BF,k,ref,k) ||
            cublasLtMatrixLayoutCreate(&y,CUDA_R_16BF,m,ref,m) ||
            cublasLtMatmulPreferenceCreate(&pref) ||
            cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                   &limit,sizeof(limit))) return false;
        int results=0;
        cublasLtMatmulHeuristicResult_t all[kMax]{};
        if (cublasLtMatmulAlgoGetHeuristic(handle,desc,w,x,y,y,pref,kMax,all,&results)) return false;
        uint64_t cols=n;
        if (cublasLtMatrixLayoutSetAttribute(x,CUBLASLT_MATRIX_LAYOUT_COLS,&cols,sizeof(cols)) ||
            cublasLtMatrixLayoutSetAttribute(y,CUBLASLT_MATRIX_LAYOUT_COLS,&cols,sizeof(cols))) return false;
        for(int i=0;i<results;++i) {
            if (all[i].state!=CUBLAS_STATUS_SUCCESS) continue;
            cublasLtMatmulHeuristicResult_t valid{};
            if (cublasLtMatmulAlgoCheck(handle,desc,w,x,y,y,&all[i].algo,&valid) ||
                valid.state!=CUBLAS_STATUS_SUCCESS || valid.workspaceSize>limit) continue;
            valid.algo=all[i].algo;
            candidates[count++]=valid;
        }
        return count>0;
    }
};
}

extern "C" Plan *q4_plan(int n,int m,int k,int ref,size_t limit) {
    if (n<1 || n>16384 || ref<n || ref>16384 || m<=0 || m>8192 ||
            k<=0 || k>8192 || m%16 || k%16 || limit>64UL*1024*1024) return nullptr;
    auto p=new(std::nothrow) Plan;
    if (p && p->configure(n,m,k,ref,limit)) return p;
    delete p;
    return nullptr;
}

extern "C" int q4_info(Plan *p,int i,int *params) {
    if (!p || i<0 || i>=p->count) return 0;
    auto &info=p->candidates[i];
    constexpr cublasLtMatmulAlgoConfigAttributes_t keys[]={CUBLASLT_ALGO_CONFIG_ID,
        CUBLASLT_ALGO_CONFIG_TILE_ID,CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
        CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,CUBLASLT_ALGO_CONFIG_STAGES_ID};
    for (int j=0;j<7;++j) {
        size_t actual=0;
        int v=0;
        if (cublasLtMatmulAlgoConfigGetAttribute(&info.algo,keys[j],&v,sizeof(v),&actual) ||
            actual!=sizeof(v)) return 0;
        params[j]=v;
    }
    params[7]=int(info.workspaceSize);
    return 1;
}

extern "C" int q4_mm(Plan *p,int i,const void *x,const void *w,void *y,
                     void *workspace,size_t bytes,cudaStream_t stream) {
    if (!p || i<0 || i>=p->count || !x || !w || !y || !workspace ||
            p->candidates[i].workspaceSize>bytes) return -1;
    float alpha=1.f,beta=0.f;
    return cublasLtMatmul(p->handle,p->desc,&alpha,w,p->w,x,p->x,
                          &beta,y,p->y,y,p->y,&p->candidates[i].algo,
                          workspace,bytes,stream);
}

extern "C" void q4_release(Plan *p) { delete p; }
