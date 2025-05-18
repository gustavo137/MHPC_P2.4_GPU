// This program performs matrix multiplication using OpenMP for parallelization.

#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <omp.h>

void matmul_square(int N, const std::vector<double> &A, const std::vector<double> &B, std::vector<double> &C, int num_threads)
{
#pragma omp parallel for collapse(2) num_threads(num_threads)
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

void run_and_report(int N, int num_threads)
{
    std::vector<double> A(N * N), B(N * N), C(N * N, 0);
    initialize_matrix(A, N);
    initialize_matrix(B, N);

    auto start = std::chrono::high_resolution_clock::now();
    matmul_square(N, A, B, C, num_threads);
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

    std::cout << "N = " << N << ", Threads = " << num_threads << ", Time = " << time_sec << " s, Performance = " << scaled << " " << unit << "\n";
}

int main()
{
    std::vector<int> sizes = {500, 1500, 2000, 2500, 3000};
    std::vector<int> thread_counts = {1, 2, 4, 8};

    for (int t : thread_counts)
    {
        for (int N : sizes)
        {
            run_and_report(N, t);
        }
    }

    return 0;
}
