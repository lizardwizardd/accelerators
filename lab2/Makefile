CXX      := g++
CXXFLAGS := -O3 -std=c++17 -march=native -ffast-math -fopenmp -Wall -Wextra
NVCC     := nvcc
NVCC_HOST ?= g++-11
NVCCFLAGS := -O3 -std=c++14 -ccbin $(NVCC_HOST)

.PHONY: all cpu cuda clean

all: cpu

cpu: matmul_cpu

matmul_cpu: main.cpp matmul_cpu.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o $@ -lm

cuda: matmul_cuda

matmul_cuda: matmul_cuda.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -f matmul_cpu matmul_cuda
