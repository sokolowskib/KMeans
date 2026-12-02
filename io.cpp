#include "io.h"
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include "common.h"

static void check_header(long N, int d, int k)
{
    if (N <= 0)
        throw std::runtime_error("N must be positive");
    if (d < 1 || d > MAX_D)
        throw std::runtime_error("d must be in range [1,20]");
    if (k < 2 || k > MAX_K)
        throw std::runtime_error("k must be in range [2,20]");
    if (k > N)
        throw std::runtime_error("k must not be greater than N");
}
Data read_txt(const char* path)
{
    // reading file header and handling exceptions
    Data data;
    auto file = fopen(path, "r");
    if (!file)
        throw std::runtime_error(std::string("Couldn't open file: ") + path);

    if (fscanf(file, "%zu %d %d", &data.N, &data.d, &data.k) != 3)
    {
        fclose(file);
        throw std::runtime_error(std::string("Bad header format"));
    }
    try
    {
        check_header(data.N, data.d, data.k);
    }
    catch (...)
    {
        fclose(file);
        throw;
    }

    // resizing vector to fit all points' coordinates
    data.x.resize(data.N * data.d);

    // iterating throught points
    for (size_t i = 0; i < data.N; ++i)
    {
        // iterating through points' coordinates
        for (auto j = 0; j < data.d; ++j)
        {
            double temp;
            if (fscanf(file, "%lf", &temp) != 1)  // loading the coordinate
            {
                fclose(file);
                throw std::runtime_error(std::string("Failed to scan the coordinate"));
            }
            size_t idx = j * data.N + i;
            data.x[idx] = temp;
        }
    }

    fclose(file);
    return data;
}

Data read_bin(const char* path)
{
    Data data;
    auto file = fopen(path, "rb");
    if (!file)
    {
        throw std::runtime_error(std::string("Couldn't open file: ") + path);
    }
    int32_t header[3];

    if (fread(header, sizeof(int32_t), 3, file) != 3)
    {
        fclose(file);
        throw std::runtime_error(std::string("Bad header format"));
    }

    try
    {
        check_header(header[0], header[1], header[2]);
    }
    catch (...)
    {
        fclose(file);
        throw;
    }

    data.N = size_t(header[0]);
    data.d = header[1];
    data.k = header[2];
    data.x.resize(data.N * data.d);

    std::vector<double> aos(data.N * data.d);

    if (fread(aos.data(), sizeof(double), data.N * data.d, file) != data.N * data.d)
    {
        fclose(file);
        throw std::runtime_error("Failed to read points");
    }

    for (size_t i = 0; i < data.N; ++i)
    {
        for (auto j = 0; j < data.d; ++j)
        {
            data.x[j * data.N + i] = aos[i * data.d + j];
        }
    }
    fclose(file);
    return data;
}

void write_output(const char* path, const Data& data, const double* centroids, const int* labels)
{
    auto file = fopen(path, "w");
    if (!file)
    {
        throw std::runtime_error(std::string("Failed to open file: ") + path);
    }

    for (auto i = 0; i < data.k; ++i)
    {
        for (auto j = 0; j < data.d; ++j)
        {
            fprintf(file, "%10.4f", centroids[j * data.k + i]);
        }
        fprintf(file, "\n");
    }

    for (size_t i = 0; i < data.N; ++i)
    {
        fprintf(file, "%3d\n", labels[i]);
    }
    auto failed = ferror(file);
    if (fclose(file) != 0 || failed)
    {
        throw std::runtime_error(std::string("Failed to write to file: ") + path);
    }
}
