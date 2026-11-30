#include <cstdio>
#include "cuda_utils.h"
#include "kmeans_gpu1.h"
#define MAX_ITER 100
#define BLOCK_SIZE 256

__device__ int d_change_count = 0;
__constant__ double d_centroids[MAX_K * MAX_D];

__global__ void distribute(double* d_x, int* d_label, double* sums, int* counts, int d, int N, int k)
{
    // intitialization of shared sum array, to reduce number of atomicadds to global result array
    __shared__ double s_sums[MAX_D * MAX_K];
    __shared__ int s_counts[MAX_K];
    __shared__ int s_change_count;

    if (threadIdx.x == 0)
        s_change_count = 0;

    for (int i = threadIdx.x; i < d * k; i += blockDim.x)
    {
        s_sums[i] = 0.0;
    }
    for (int i = threadIdx.x; i < k; i += blockDim.x)
    {
        s_counts[i] = 0;
    }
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
        // add your point to the correct sum and count entry in shared memory, change label for point
        for (int j = 0; j < d; ++j)
        {
            atomicAdd(&s_sums[j * k + best_c], d_x[j * N + i]);
        }
        atomicAdd(&s_counts[best_c], 1);

        if (d_label[i] != best_c)
        {
            d_label[i] = best_c;
            atomicAdd(&s_change_count, 1);
        }
    }

    __syncthreads();
    // adding the shared result to the global result
    for (int i = threadIdx.x; i < d * k; i += blockDim.x)
    {
        atomicAdd(&sums[i], s_sums[i]);
    }
    for (int i = threadIdx.x; i < k; i += blockDim.x)
    {
        atomicAdd(&counts[i], s_counts[i]);
    }
    if (threadIdx.x == 0)
    {
        atomicAdd(&d_change_count, s_change_count);
    }
}

__global__ void recalculate(double* sums, int* counts, int d, int k, double* d_centroids_result)
{
    int absolute_threadIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (absolute_threadIdx >= d * k)
        return;

    int c = absolute_threadIdx % k;
    if (counts[c] == 0)
    {
        d_centroids_result[absolute_threadIdx] = d_centroids[absolute_threadIdx];
        return;
    }

    d_centroids_result[absolute_threadIdx] = sums[absolute_threadIdx] / counts[c];
}

void kmeans_gpu1(const Data& data, double* centroids, int* labels)
{
    DeviceArr<double> d_x(data.N * data.d);
    DeviceArr<int> d_label(data.N);
    DeviceArr<double> sums(data.k * data.d);
    DeviceArr<int> counts(data.k);
    const int eraser = 0;
    int h_change_count = 0;
    DeviceArr<double> d_centroids_result(data.d * data.k);
    for (int i = 0; i < data.k; ++i)
    {
        for (int j = 0; j < data.d; ++j)
        {
            centroids[j * data.k + i] = data.x[j * data.N + i];
        }
    }

    int sm_count;
    // 0 is the default gpu number
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0));

    int max_blocks_per_sm;
    // 0 is the ammount of dynamic shared mem on gpu, here is 0 because the __shared__ members are static
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, distribute, BLOCK_SIZE, 0));

    int block_count = max_blocks_per_sm * sm_count;
    int recalc_block_count = (data.k * data.d) / BLOCK_SIZE + 1;
    cudaEvent_t start;
    cudaEvent_t end;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&end));

    // begin to time CPU -> GPU data transfer
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpy(d_x.ptr, data.x.data(), data.N * data.d * sizeof(double), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_label.ptr, 0, data.N * sizeof(int)));

    CUDA_CHECK(cudaMemset(d_centroids_result.ptr, 0, data.d * data.k * sizeof(double)));

    CUDA_CHECK(cudaMemcpyToSymbol(d_centroids, centroids, data.d * data.k * sizeof(double)));
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float time = 0;
    CUDA_CHECK(cudaEventElapsedTime(&time, start, end));
    printf("CPU -> GPU data transfer took: %.3f s\n", time / 1000);

    // begin to time main algorithm
    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < MAX_ITER; ++iter)
    {
        CUDA_CHECK(cudaMemset(sums.ptr, 0.0, sizeof(double) * data.k * data.d));
        CUDA_CHECK(cudaMemset(counts.ptr, 0, sizeof(int) * data.k));
        CUDA_CHECK(cudaMemcpyToSymbol(d_change_count, &eraser, sizeof(int)));

        distribute<<<block_count, BLOCK_SIZE>>>(d_x.ptr, d_label.ptr, sums.ptr, counts.ptr, data.d, data.N, data.k);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyFromSymbol(&h_change_count, d_change_count, sizeof(int), 0));

        printf("iteration: %4d, changes: %9d\n", iter, h_change_count);
        if (h_change_count == 0)
            break;

        recalculate<<<recalc_block_count, BLOCK_SIZE>>>(sums.ptr, counts.ptr, data.d, data.k, d_centroids_result.ptr);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyToSymbol(d_centroids, d_centroids_result.ptr, sizeof(double) * data.d * data.k, 0,
                                      cudaMemcpyDeviceToDevice));
    }
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    CUDA_CHECK(cudaEventElapsedTime(&time, start, end));
    printf("Iterations took: %.3f s\n", time / 1000);

    // begin to time GPU -> CPU data transfer
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpyFromSymbol(centroids, d_centroids, sizeof(double) * data.d * data.k));
    CUDA_CHECK(cudaMemcpy(labels, d_label.ptr, sizeof(int) * data.N, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    CUDA_CHECK(cudaEventElapsedTime(&time, start, end));
    printf("GPU -> CPU data transfer took: %.3f s\n", time / 1000);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
}
