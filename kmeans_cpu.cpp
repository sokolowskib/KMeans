#include "kmeans_cpu.h"
#include <algorithm>
#include <cmath>
#define MAX_ITER 100

void kmeans_cpu(const Data& data, double* centroids, int* labels)
{
    // 1. centroid and label initialization
    // before any iterations, centroids are the first k points, and all labels are 0

    for (int i = 0; i < data.k; ++i)
    {
        for (int j = 0; j < data.d; ++j)
        {
            centroids[j * data.k + i] = data.x[j * data.N + i];
        }
    }

    std::fill(labels, labels + data.N, 0);
    std::vector<double> sums(data.k * data.d);
    std::vector<int> counts(data.k);

    for (int iter = 0; iter < MAX_ITER; ++iter)
    {
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        int change_count = 0;

        // 2. calculate the distance to the closest centroid

        for (size_t i = 0; i < data.N; ++i)
        {
            double best_distance = INFINITY;
            int best_c = 0;
            for (int c = 0; c < data.k; ++c)
            {
                double dist = 0;
                for (int j = 0; j < data.d; ++j)
                {
                    auto diff = centroids[j * data.k + c] - data.x[j * data.N + i];
                    dist += diff * diff;
                }
                if (dist < best_distance)
                {
                    best_distance = dist;
                    best_c = c;
                }
            }
            // add your point to the correct sum and count entry, change label for point
            for (int j = 0; j < data.d; j++)
            {
                sums[j * data.k + best_c] += data.x[j * data.N + i];
            }

            counts[best_c]++;
            if (labels[i] != best_c)
            {
                labels[i] = best_c;
                change_count++;
            }
        }

        printf("iteration: %4d, changes: %9d\n", iter, change_count);
        // prevents extra iterations when algorithm reached stable state
        if (!change_count)
            break;

        // 3. change the centroid position based on sums and counts
        for (int c = 0; c < data.k; ++c)
        {
            if (counts[c] == 0)
                continue;
            for (int j = 0; j < data.d; ++j)
            {
                centroids[j * data.k + c] = sums[j * data.k + c] / counts[c];
            }
        }
    }
}
