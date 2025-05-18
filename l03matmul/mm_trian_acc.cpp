#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <openacc.h>

void matmul_lower_triangular(int N, const std::vector<double>& A, const std::vector<double>& B, std::vector<double>& C) {
        double* a = const_cast<double*>(A.data());
            double* b = const_cast<double*>(B.data());
                double* c = C.data();

                    #pragma acc data copyin(a[0:N*N], b[0:N*N]) copyout(c[0:N*N])
                    #pragma acc parallel loop collapse(2)
                    for (int i = 0; i < N; ++i) {
                                for (int j = 0; j < N; ++j) {
                                                double sum = 0;
                                                            for (int k = 0; k <= i; ++k) {
                                                                                sum += a[i * N + k] * b[k * N + j];
                                                                                            }
                                                                        c[i * N + j] = sum;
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

void zero_upper_triangle(std::vector<double> &mat, int N)
{
    for (int i = 0; i < N; ++i)
    {
        for (int j = i + 1; j < N; ++j)
        {
            mat[i * N + j] = 0.0;
        }
    }
}

void run_and_report(int N)
{
    std::vector<double> A(N * N), B(N * N), C(N * N, 0);
    initialize_matrix(A, N);
    zero_upper_triangle(A, N); // Ensure A is lower triangular
    initialize_matrix(B, N);

    auto start = std::chrono::high_resolution_clock::now();
    matmul_lower_triangular(N, A, B, C);
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed = end - start;
    double time_sec = elapsed.count();

    double flops = static_cast<double>(N) * N * N / time_sec;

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

    std::cout << "OpenACC | Triangular A | N = " << N << ", Time = " << time_sec << " s, Performance = " << scaled << " " << unit << "\n";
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
