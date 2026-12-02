#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#define MAX_K 20
#define MAX_D 20
#define MAX_ITER 100
#define BLOCK_SIZE 256
struct Data
{
    size_t N;
    int d, k;
    //[dim * N + i]
    std::vector<double> x;
};

inline void take_first_k(const Data& data, double* centroids)
{
    for (int i = 0; i < data.k; ++i)
    {
        for (int j = 0; j < data.d; ++j)
        {
            centroids[j * data.k + i] = data.x[j * data.N + i];
        }
    }
}
