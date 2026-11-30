NVCC  ?= nvcc
ARCH  ?= sm_75
FLAGS  = -O2 -arch=$(ARCH) -Xcompiler -Wall,-Wextra

OBJ = main.o io.o kmeans_cpu.o kmeans_gpu1.o kmeans_gpu2.o
HDR = $(wildcard *.h)

KMeans: $(OBJ)
	$(NVCC) $(FLAGS) -o $@ $(OBJ)

%.o: %.cpp $(HDR)
	$(NVCC) $(FLAGS) -c $< -o $@

%.o: %.cu $(HDR)
	$(NVCC) $(FLAGS) -c $< -o $@

clean:
	rm -f KMeans *.o

.PHONY: clean
