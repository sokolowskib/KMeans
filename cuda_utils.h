#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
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
