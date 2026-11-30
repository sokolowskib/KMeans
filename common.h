#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#define MAX_K 20
#define MAX_D 20

struct Data
{
    size_t N;
    int d, k;
    //[dim * N + i]
    std::vector<double> x;
};
