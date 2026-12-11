# Сборка. На Polus при необходимости: make CXX=<компилятор>
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall
OMPFLAGS ?= -fopenmp
MPICXX   ?= mpicxx
NVCC     ?= nvcc
CUDAFLAGS ?= -O3 -std=c++11 -arch=sm_60

all: wave_seq wave_omp wave_vis wave_omp_vis wave_mpi wave_mpi_vis wave_mpi_omp wave_mpi_omp_vis

wave_seq: src/wave_seq.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# OpenMP-версия (этап 2)
wave_omp: src/wave_omp.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ $<

# Копия программы со сбором данных для визуализации (этап 1В)
wave_vis: src/wave_vis.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# Копия OpenMP-программы со сбором данных для визуализации
wave_omp_vis: src/wave_omp_vis.cpp
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ $<

# MPI-версия (этап 3)
wave_mpi: src/wave_mpi.cpp
	$(MPICXX) $(CXXFLAGS) -o $@ $<

# Отдельная копия MPI-программы для визуализации (D41)
wave_mpi_vis: src/wave_mpi_vis.cpp
	$(MPICXX) $(CXXFLAGS) -o $@ $<

# MPI + OpenMP (этап 4)
wave_mpi_omp: src/wave_mpi_omp.cpp
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ $<

# Отдельная копия гибрида для визуализации (D41, D62)
wave_mpi_omp_vis: src/wave_mpi_omp_vis.cpp
	$(MPICXX) $(CXXFLAGS) $(OMPFLAGS) -o $@ $<

# CUDA собирается явно: локальная сборка CPU не требует установленного Toolkit.
wave_cuda: src/wave_cuda.cu
	$(NVCC) $(CUDAFLAGS) -ccbin $(CXX) -Xcompiler=-Wall -o $@ $<

# Отдельная CUDA-копия со сбором кадров; обычный all не требует Toolkit.
wave_cuda_vis: src/wave_cuda_vis.cu
	$(NVCC) $(CUDAFLAGS) -ccbin $(CXX) -Xcompiler=-Wall -o $@ $<

clean:
	rm -f wave_seq wave_omp wave_vis wave_omp_vis wave_mpi wave_mpi_vis wave_mpi_omp wave_mpi_omp_vis wave_cuda wave_cuda_vis

.PHONY: all clean
