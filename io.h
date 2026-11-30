#pragma once
#include "common.h"

Data read_txt(const char* path);
Data read_bin(const char* path);

void write_output(const char* path, const Data& data, const double* centroids, const int* labels);
