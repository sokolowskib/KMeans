#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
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

__global__ void recalculate(int* reduced_keys, int* reduced_counts, double* sums, int m, int k, int d,
                            double* d_centroids_result)
{
    int absolute_threadIdx = blockIdx.x * blockDim.x + threadIdx.x;

    if (absolute_threadIdx >= k * d)
        return;

    int j = absolute_threadIdx / k;
    int i = absolute_threadIdx % k;
    if (i >= m)
        return;

    int c = reduced_keys[i];

    d_centroids_result[j * k + c] = sums[absolute_threadIdx] / reduced_counts[i];
}

void kmeans_gpu2(const Data& data, double* centroids, int* labels)
{
    thrust::device_vector<double> d_x(data.N * data.d);
    thrust::device_vector<int> d_label(data.N);
    const int eraser = 0;
    int h_change_count = 0;

    thrust::device_vector<int> keys(data.N);
    thrust::device_vector<int> idxs(data.N);
    thrust::device_vector<int> reduced_keys(data.k);
    thrust::device_vector<int> reduced_counts(data.k);
    thrust::device_vector<double> sums(data.k * data.d);
    thrust::device_vector<double> d_centroids_result(data.k * data.d);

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
    CUDA_CHECK(cudaMemcpy(thrust::raw_pointer_cast(d_x.data()), data.x.data(), data.N * data.d * sizeof(double),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(thrust::raw_pointer_cast(d_centroids_result.data()), 0, data.d * data.k * sizeof(double)));
    CUDA_CHECK(cudaMemcpyToSymbol(d_centroids, centroids, data.d * data.k * sizeof(double)));

    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));

    float time = 0;
    CUDA_CHECK(cudaEventElapsedTime(&time, start, end));
    printf("CPU -> GPU data transfer took: %.3f s\n", time / 1000);

    CUDA_CHECK(cudaEventRecord(start));
    for (int iter = 0; iter < MAX_ITER; ++iter)
    {
        CUDA_CHECK(cudaMemcpyToSymbol(d_change_count, &eraser, sizeof(int)));
        distribute<<<block_count, BLOCK_SIZE>>>(thrust::raw_pointer_cast(d_x.data()),
                                                thrust::raw_pointer_cast(d_label.data()), data.d, data.N, data.k);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpyFromSymbol(&h_change_count, d_change_count, sizeof(int)));
        printf("iteration: %4d, changes: %9d\n", iter, h_change_count);
        if (h_change_count == 0)
            break;
        // copy the labels given inside the kernel to a thrust device vector
        thrust::copy(d_label.begin(), d_label.begin() + data.N, keys.begin());
        thrust::sequence(idxs.begin(), idxs.end(), 0);

        thrust::sort_by_key(keys.begin(), keys.end(), idxs.begin());

        // reduce keys with constant value 1 to get the count of points inside each cluster
        auto result = thrust::reduce_by_key(keys.begin(), keys.end(), thrust::make_constant_iterator(1),
                                            reduced_keys.begin(), reduced_counts.begin());
        // the number of nonempty clusters
        auto m = result.first - reduced_keys.begin();

        for (int j = 0; j < data.d; ++j)
        {
            thrust::reduce_by_key(keys.begin(), keys.end(),
                                  thrust::make_permutation_iterator(d_x.begin() + j * data.N, idxs.begin()),
                                  reduced_keys.begin(), sums.begin() + j * data.k);
        }
        CUDA_CHECK(cudaMemcpyFromSymbol(thrust::raw_pointer_cast(d_centroids_result.data()), d_centroids,
                                        sizeof(double) * data.d * data.k, 0, cudaMemcpyDeviceToDevice));
        recalculate<<<recalc_block_count, BLOCK_SIZE>>>(thrust::raw_pointer_cast(reduced_keys.data()),
                                                        thrust::raw_pointer_cast(reduced_counts.data()),
                                                        thrust::raw_pointer_cast(sums.data()), m, data.k, data.d,
                                                        thrust::raw_pointer_cast(d_centroids_result.data()));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpyToSymbol(d_centroids, thrust::raw_pointer_cast(d_centroids_result.data()),
                                      sizeof(double) * data.d * data.k, 0, cudaMemcpyDeviceToDevice));
    }

    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    CUDA_CHECK(cudaEventElapsedTime(&time, start, end));
    printf("Iterations took: %.3f s\n", time / 1000);

    // begin to time GPU -> CPU data transfer
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemcpyFromSymbol(centroids, d_centroids, sizeof(double) * data.d * data.k));
    CUDA_CHECK(
        cudaMemcpy(labels, thrust::raw_pointer_cast(d_label.data()), sizeof(int) * data.N, cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    CUDA_CHECK(cudaEventElapsedTime(&time, start, end));
    printf("GPU -> CPU data transfer took: %.3f s\n", time / 1000);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(end));
}
