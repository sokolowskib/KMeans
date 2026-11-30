#include <cmath>
#include <cstdio>
#include "cuda_utils.h"
#include "kmeans_gpu2.h"
#define MAX_ITER 100
#define BLOCK_SIZE 256

__device__ int d_change_count = 0;
__constant__ double d_centroids[MAX_K * MAX_D];

__global__ void distribute(double* d_x, int* d_label, int d, int N, int k)
{
    __shared__ int s_change_count;

    if (threadIdx.x == 0)
        s_change_count = 0;
    __syncthreads();

    int total_thread_count = gridDim.x * blockDim.x;
    int absolute_threadIdx = blockIdx.x * blockDim.x + threadIdx.x;

    for (int i = absolute_threadIdx; i < N; i += total_thread_count)
    {
        double best_distance = INFINITY;
        int best_c = 0;
        for (int c = 0; c < k; ++c)
        {
            double dist = 0;
            for (int j = 0; j < d; ++j)
            {
                double diff = d_centroids[j * k + c] - d_x[j * N + i];
                dist += diff * diff;
            }
            if (dist < best_distance)
            {
                best_distance = dist;
                best_c = c;
            }
        }

        if (d_label[i] != best_c)
        {
            d_label[i] = best_c;
            atomicAdd(&s_change_count, 1);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0)
        atomicAdd(&d_change_count, s_change_count);
}

void kmeans_gpu2(const Data& data, double* centroids, int* labels) {}
