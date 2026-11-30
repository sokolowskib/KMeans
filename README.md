# Project 1.9 "Clustering using k-means algorithm"

The program divides a set of points into `k` clusters using the k-means algorithm. The computations can be performed on the CPU or on the GPU, and two different methods of computing the new centroids are implemented on the GPU, so that they can be compared with each other.

The range of data the program is intended for:

- number of points `N` – up to 50 million,
- number of dimensions `d` – from 1 to 20,
- number of clusters `k` – from 2 to 20.

## Running

The program is compiled with the `make` command and run as follows:

```
./KMeans data_format computation_method input_file output_file
```

where:

- `data_format` – format of the input file: `txt` or `bin`,
- `computation_method` – computation method: `cpu`, `gpu1` or `gpu2`,
- `input_file` – path to the data file,
- `output_file` – path to the file the results will be written to.

All parameters are mandatory and they are case-sensitive (`GPU1` will not work). If the program is called incorrectly, it prints the correct syntax and exits.


### Input files

The text format is convenient for testing on small data. The first line contains the numbers `N d k`, and each of the following `N` lines contains the `d` coordinates of one point.

The binary format contains the same data, but it loads much faster. First there are three numbers of type `int` (`N`, `d`, `k`), followed by the coordinates of consecutive points as numbers of type `double`.

### Results

The output file first contains `k` lines with the coordinates of the centroids, followed by `N` lines with the number of the cluster each point was assigned to.

While running, the program prints to standard output:

- the data parameters (`N`, `d`, `k`, format) and the chosen method,
- the consecutive phases of execution (loading, copying to the GPU, computation, copying from the GPU, writing) together with the duration of each of them,
- the number of each iteration and the number of points that changed cluster in it.

## Algorithm

The initial centroids are the first `k` points from the file. Each iteration consists of two steps:

1. **Assignment** – each point goes to the cluster whose centroid is the closest.
2. **Update** – each centroid is moved to the mean of the points that belong to it.

The algorithm stops when no point changes cluster in a given iteration, or after 100 iterations. If any cluster becomes empty, its centroid stays unchanged.

The first step is independent for each point, so parallelizing it is simple. The second step is harder: millions of points have to be summed into `k` centroids, each with `d` coordinates, and neighbouring points usually belong to different clusters. This is exactly where the `gpu1` and `gpu2` methods differ.

## Data storage

In the file, the points are stored one after another, i.e. first all coordinates of the first point, then of the second one, and so on. After loading, I store them in the **structure of arrays (SoA)** layout: first the first coordinate of all points, then the second one, and so on.

In a given step, neighbouring threads handle neighbouring points. With the SoA layout, neighbouring threads read neighbouring memory cells, so reads from global memory are coalesced into a single transaction. With the layout from the file (AoS), each thread would read from a different place and memory bandwidth would be wasted.

I perform all computations in double precision (`double`), the same as the input data is stored in.

## GPU memory

- Points (SoA) – global memory, at most 8 GB.
- Cluster numbers of the points – global memory, at most 200 MB.
- Centroids – constant memory, at most 3200 B.
- Cluster sums and counters – global memory, in `gpu1` additionally a per-block copy in shared memory.
- `gpu2` – keys and indices for sorting, at most 400 MB.

## Data transfer

- Host → device: points and initial centroids, once before the loop.
- In each iteration, device → host only the number of points that changed cluster.
- New centroids are copied to constant memory within the card (device → device).
- Device → host after finishing: centroids and cluster numbers.

## CPU version

A plain, single-threaded implementation of both steps of the algorithm. It serves as a reference point when comparing times and for checking the correctness of the GPU results.

## Blocks and threads

Blocks have 256 threads each. Each thread handles many points with a grid-stride loop. The number of blocks per multiprocessor is determined with the `cudaOccupancyMaxActiveBlocksPerMultiprocessor` function.

## GPU versions

The assignment step is the same in both versions. Each thread computes the distance from its point to all centroids and picks the closest one. I keep the centroids in constant memory (`__constant__`), because at any given moment all threads read the same value. Along the way, the number of points that changed cluster is counted. Changes are counted within a block, and a single `atomicAdd` per block goes to the global counter.

### gpu1 – sums in shared memory

Each thread block has, in shared memory, its own array of coordinate sums and point counters for each cluster. A thread adds its point to the sums of the appropriate cluster using `atomicAdd`. When the whole block finishes, its partial sums are added (also atomically) to the global sums. Finally, a separate kernel divides the sums by the counters, which gives us the new centroids.

The mean cannot be computed separately in each block and then averaged, because blocks have different numbers of points from a given cluster. That is why sums and counters are passed between blocks, and the division happens once, at the very end.

The method goes through the data only once. Its weak point is that with a small number of clusters, many threads add to the same cells at the same time and the atomic operations start to queue up.

Assignment and summation are performed by a single kernel. One iteration looks like this:

1. Zeroing the sums and counters.
2. Assignment and summation kernel.
3. Kernel dividing the sums by the counters.
4. Copying the change counter to the host.

### gpu2 – sorting and reduction (Thrust)

This version uses the Thrust library. The cluster numbers are sorted with the `sort_by_key` function together with the point indices. After sorting, points from the same cluster lie next to each other, although the coordinates themselves are not moved in memory, only the index array is rearranged.

Then the `reduce_by_key` function sums contiguous segments with the same key: once to count the points in each cluster, and once for each dimension to compute the coordinate sums. Finally, as in `gpu1`, the sums are divided by the counters.

One iteration looks like this:

1. Assignment kernel.
2. Copying the cluster numbers to the key array and filling the index array with the `sequence` function.
3. `sort_by_key` on the keys and indices.
4. `reduce_by_key` for the counters and for each dimension, where the coordinates are read through the sorted indices, without copying.
5. A kernel that writes the results according to the returned keys and divides the sums by the counters.

There are no atomic operations or write conflicts here. However, in each iteration all points have to be sorted and `d + 1` reductions have to be performed, which is why this version is expected to be slower than `gpu1`.

## Environment

Compilation:

- `nvcc` and `Makefile`

Libraries:

- Thrust implemented in the CUDA Toolkit

## Notes

- In `gpu1` the order of atomic additions is not fixed, so the sums may differ in the last bits between runs. In rare cases, a point lying almost exactly between two centroids may therefore end up in a different cluster than in the CPU version.
- The `atomicAdd` operation on the `double` type is available in hardware only from the sm_60 architecture onwards, which is why the program is intended for the T4 and not for the older cards on `gpunode1` and `gpunode2`.
