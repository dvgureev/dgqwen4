// The caller supplies contiguous tensors owned by the active CUDA stream.
#ifdef Q4_POOLED
#include "compact.cuh"
#else
#include "exact.cuh"
#endif

extern "C" int bytes_per_group() { return exact::BYTES; }

extern "C" int pack_bf16(const uint64_t* src, uint8_t* packed, int* flag,
                         int groups, cudaStream_t stream) {
    auto err = cudaMemsetAsync(flag, 0, 2*sizeof(int), stream);
#ifdef Q4_POOLED
    if (err != cudaSuccess) return err;
    // Do not transmit any unused bytes from a previously recycled CUDA allocation.
    err = cudaMemsetAsync(packed + groups*180, 0, groups*exact::TAIL, stream);
#endif
    if (err != cudaSuccess) return err;
    exact::encode<<<exact::grid(groups),exact::THREADS,0,stream>>>(src,packed,flag,groups);
    return cudaGetLastError();
}

extern "C" int add_bf16(const uint8_t* peer, const uint64_t* src, uint64_t* dst,
                        int groups, cudaStream_t stream) {
    exact::decode_sum<<<exact::grid(groups),exact::THREADS,0,stream>>>(peer,src,dst,groups);
    return cudaGetLastError();
}
