#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "common.h"
#define CUDA_CHECK(call)                                                                             \
    do                                                                                               \
    {                                                                                                \
        cudaError_t err_ = (call);                                                                   \
        if (err_ != cudaSuccess)                                                                     \
            throw std::runtime_error(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + \
                                     cudaGetErrorString(err_));                                      \
    } while (0)

template <typename T>
struct DeviceArr
{
    T* ptr = nullptr;
    explicit DeviceArr(size_t n) { CUDA_CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~DeviceArr() { cudaFree(ptr); }
    DeviceArr(const DeviceArr&) = delete;
    DeviceArr& operator=(const DeviceArr&) = delete;
};

inline int block_count(const void* kernel)
{
    int sm_count;
    // 0 is the default gpu number
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));

    int max_blocks_per_sm;
    // 0 is the amount of dynamic shared mem on gpu, here is 0 because the __shared__ members are static
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, BLOCK_SIZE, 0));

    return max_blocks_per_sm * sm_count;
}

inline int recalc_block_count(const Data& data) { return (data.k * data.d) / BLOCK_SIZE + 1; }
