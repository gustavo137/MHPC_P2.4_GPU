#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>

#ifdef _OPENACC
#include <curand.h>
#include <openacc.h>
#define PARALLEL_FOR _Pragma("acc parallel loop collapse(2)")
#else
#include <omp.h>
#define PARALLEL_FOR _Pragma("omp parallel for collapse(2)")
#endif

void matmul_square(int N, const std::vector<double> &A, const std::vector<double> &B, std::vector<double> &C)
{
    PARALLEL_FOR
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            double sum = 0;
            for (int k = 0; k < N; ++k)
            {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

void initialize_matrix(std::vector<double> &mat, int N)
{
    for (int i = 0; i < N * N; ++i)
    {
        mat[i] = static_cast<double>(rand()) / RAND_MAX;
    }
}

void run_and_report(int N)
{
    std::vector<double> A(N * N), B(N * N), C(N * N, 0);
    initialize_matrix(A, N);
    initialize_matrix(B, N);

    auto start = std::chrono::high_resolution_clock::now();
    matmul_square(N, A, B, C);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed = end - start;
    double time_sec = elapsed.count();

    double flops = 2.0 * N * N * N / time_sec;

    std::string unit = "";
    double scaled = flops;
    if (flops >= 1e9)
    {
        scaled = flops / 1e9;
        unit = "GFLOP/s";
    }
    else if (flops >= 1e6)
    {
        scaled = flops / 1e6;
        unit = "MFLOP/s";
    }
    else if (flops >= 1e3)
    {
        scaled = flops / 1e3;
        unit = "KFLOP/s";
    }
    else
    {
        unit = "FLOP/s";
    }

#ifdef _OPENACC
    std::string backend = "OpenACC";
#else
    std::string backend = "OpenMP";
#endif

    std::cout << backend << " | N = " << N << ", Time = " << time_sec << " s, Performance = " << scaled << " " << unit << "\n";
}

int main()
{
    std::vector<int> sizes = {500, 1000, 1500, 2000, 2500, 3000};
    for (int N : sizes)
    {
        run_and_report(N);
    }
    return 0;
}
// Compile with: g++ -fopenmp -o mm_v2 mm_v2.cpp
