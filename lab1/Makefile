CXX      := g++
CXXFLAGS := -O3 -std=c++17 -march=native -ffast-math -fopenmp -Wall -Wextra
NVCC     := nvcc
NVCC_HOST ?= g++-11
NVCCFLAGS := -O3 -std=c++14 -ccbin $(NVCC_HOST)

.PHONY: all cpu cuda clean

all: cpu

cpu: softmax_cpu

softmax_cpu: main.cpp softmax_cpu.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o $@ -lm

cuda: softmax_cuda

softmax_cuda: softmax_cuda.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -f softmax_cpu softmax_cuda
