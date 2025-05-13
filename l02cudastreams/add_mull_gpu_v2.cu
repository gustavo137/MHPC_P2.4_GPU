#include <cstdio>
#include <cuda_runtime.h>
#include <cassert>

__global__ void mulArray(int n, double *E, const double *A, const double *B)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        E[i] = A[i] * B[i];
}

__global__ void addArray(int n, double *D, const double *E, const double *C)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        D[i] = E[i] + C[i];
}

void check_correctness(int n, double *A, double *B, double *C, double *D, double *E)
{
    for (int i = 0; i < n; ++i)
    {
        double expectedE = A[i] * B[i];
        double expectedD = expectedE + C[i];
        assert(fabs(E[i] - expectedE) < 1e-10);
        assert(fabs(D[i] - expectedD) < 1e-10);
    }
    printf("Results are correct!\n");
}

int main()
{
    int n = 1 << 20;
    size_t size = n * sizeof(double);

    double *h_A = new double[n];
    double *h_B = new double[n];
    double *h_C = new double[n];
    double *h_D = new double[n];
    double *h_E = new double[n];

    for (int i = 0; i < n; ++i)
    {
        h_A[i] = 1.0 + i * 0.000001;
        h_B[i] = 2.0 - i * 0.000001;
        h_C[i] = 3.0;
    }

    double *d_A, *d_B, *d_C, *d_D, *d_E;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMalloc(&d_D, size);
    cudaMalloc(&d_E, size);

    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);

    cudaEvent_t start, stop, mul_done, add_done;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventCreate(&mul_done);
    cudaEventCreate(&add_done);

    cudaEventRecord(start);

    // Transfer inputs
    cudaMemcpyAsync(d_A, h_A, size, cudaMemcpyHostToDevice, stream1);
    cudaMemcpyAsync(d_B, h_B, size, cudaMemcpyHostToDevice, stream1);
    cudaMemcpyAsync(d_C, h_C, size, cudaMemcpyHostToDevice, stream2);

    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;

    // Kernel 1: multiply A * B → E on stream1
    mulArray<<<gridSize, blockSize, 0, stream1>>>(n, d_E, d_A, d_B);
    cudaEventRecord(mul_done, stream1);

    // stream2 will wait for mul_done before running addArray
    cudaStreamWaitEvent(stream2, mul_done, 0);
    addArray<<<gridSize, blockSize, 0, stream2>>>(n, d_D, d_E, d_C);
    cudaEventRecord(add_done, stream2);

    // Copy results to host — but wait for completion via events
    cudaStreamWaitEvent(stream1, mul_done, 0);
    cudaMemcpyAsync(h_E, d_E, size, cudaMemcpyDeviceToHost, stream1);

    cudaStreamWaitEvent(stream2, add_done, 0);
    cudaMemcpyAsync(h_D, d_D, size, cudaMemcpyDeviceToHost, stream2);

    // Wait until both transfers complete (using events not stream sync)
    cudaEventRecord(stop, stream2);
    cudaEventSynchronize(stop);

    float ms;
    cudaEventElapsedTime(&ms, start, stop);
    printf("⏱️ GPU time: %.4f ms\n", ms);

    check_correctness(n, h_A, h_B, h_C, h_D, h_E);

    // Clean up
    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_D;
    delete[] h_E;
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_D);
    cudaFree(d_E);
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(stream2);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(mul_done);
    cudaEventDestroy(add_done);

    return 0;
}
