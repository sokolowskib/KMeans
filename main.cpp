#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>
#include "common.h"
#include "io.h"
#include "kmeans_cpu.h"
#include "kmeans_gpu1.h"
#include "kmeans_gpu2.h"
void usage()
{
    printf("Help: ./KMeans data_format computation_method input_file output_file\n");
    printf("\t-data_format: [txt, bin]\n");
    printf("\t-computation_method: [cpu, gpu1, gpu2]\n");
    printf("\t-input_file: path to file\n");
    printf("\t-output_file: name of output file\n");
    printf("All of the options mentioned are case sensitive and mandatory.\n");
    exit(1);
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void separate()
{
    std::vector<char> separator(50);
    std::fill(separator.begin(), separator.end(), '=');
    for (auto& a : separator)
    {
        printf("%c", a);
    }
    printf("\n");
}

struct Method
{
    const char* name;
    void (*run)(const Data&, double*, int*);
};

static const Method methods[] = {{"cpu", kmeans_cpu}, {"gpu1", kmeans_gpu1}, {"gpu2", kmeans_gpu2}};
struct FileOption
{
    const char* name;
    Data (*run)(const char*);
};
static const FileOption options[] = {{"txt", read_txt}, {"bin", read_bin}};

int main(int argc, char* argv[])
{
    if (argc != 5)
        usage();

    const FileOption* file_option = nullptr;
    for (const auto& option : options)
    {
        if (std::strcmp(argv[1], option.name) == 0)
        {
            file_option = &option;
            break;
        }
    }

    if (!file_option)
        usage();

    const Method* compute_method = nullptr;
    for (const auto& method : methods)
    {
        if (std::strcmp(argv[2], method.name) == 0)
        {
            compute_method = &method;
            break;
        }
    }
    if (!compute_method)
        usage();

    try
    {
        double t = now();
        Data data = file_option->run(argv[3]);
        t = now() - t;
        printf("File load time: %.3f s\n", t);
        separate();
        printf("Chosen parameters:\n");
        printf("\t-N: %zu\n", data.N);
        printf("\t-d: %d\n", data.d);
        printf("\t-k: %d\n", data.k);
        printf("\t-data format: %s\n", file_option->name);
        printf("\t-chosen method: %s\n", compute_method->name);
        separate();
        std::vector<double> centroids(data.d * data.k);
        std::vector<int> labels(data.N);

        t = now();
        compute_method->run(data, centroids.data(), labels.data());
        t = now() - t;
        separate();
        printf("Kmeans exec time: %.3f s\n", t);
        separate();

        t = now();
        write_output(argv[4], data, centroids.data(), labels.data());
        t = now() - t;
        printf("Result writing duration: %.3f s\n", t);
    }
    catch (const std::exception& e)
    {
        printf("%s\n", e.what());
        return 1;
    }
}
