// Exact QSA top-512 for the pinned 1M-token model. Reuse its original
// workspace even on long prompts by processing whole rows in chunks.
#include "qsa_tiles.cuh"

extern "C" int select512(const float *x,const int *len,int *ids,int rows,int width,int stride,int *work,int bytes,cudaStream_t stream){
    if(rows<=0)return 0;
    if(width<=0 || width>524288 || stride<width || bytes<1048576 ||
            !work || !x || !len || !ids)return cudaErrorInvalidValue;
    int parts=(width+32767)/32768;
    int batch=parts==1?65535:min(65535,bytes/(parts*2048));
    for(int offset=0;offset<rows;offset+=batch){
        int n=min(batch,rows-offset);
        const float *a=x+size_t(offset)*stride;
        const int *l=len+offset;
        int *y=ids+offset*K;
        int code=width<=16384?tiles<32>(a,l,y,n,width,stride,work,bytes,stream)
                             :width<=262144?tiles<64>(a,l,y,n,width,stride,work,bytes,stream)
                             :tiles<64,8,524288>(a,l,y,n,width,stride,work,bytes,stream);
        if(code)return code;
    }
    return 0;
}
