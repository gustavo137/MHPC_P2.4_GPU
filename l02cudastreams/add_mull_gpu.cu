#include <cstdio>
#include <cuda_runtime.h>
#include <cassert>

// GPU kernel for multiplication A * B = E
__global__ void mulArray(int n, double *E, const double *A, const double *B)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        E[i] = A[i] * B[i];
}

// GPU kernel for adding E + C = D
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
    // Set n to 2 raised to the power of 20, which is 1,048,576 (approximately 1 million elements)
    //  It shifts the binary 1 left by 20 positions.
    //  In binary, that means: 1 << 0 = 1, 1 << 1 = 2, 1 << 2 = 4, 1 << 3 = 8, ..., 1 << 20 = 1,048,576
    //  This is a common trick in high-performance computing to quickly define
    //  large array sizes that are powers of 2 (which are often GPU-friendly).
    int n = 1 << 20; // 1M elements //is a bitwise left shift operation //
    size_t size = n * sizeof(double);

    // Host arrays
    double *h_A = new double[n];
    double *h_B = new double[n];
    double *h_C = new double[n];
    double *h_D = new double[n];
    double *h_E = new double[n];

    // Initialize host data
    for (int i = 0; i < n; ++i)
    {
        h_A[i] = 1.0 + i * 0.000001;
        h_B[i] = 2.0 - i * 0.000001;
        h_C[i] = 3.0;
    }

    // Device arrays
    double *d_A, *d_B, *d_C, *d_D, *d_E;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMalloc(&d_D, size);
    cudaMalloc(&d_E, size);

    // Create streams
    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);

    // Create events for timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);

    // Transfer input data to device asynchronously using different streams
    cudaMemcpyAsync(d_A, h_A, size, cudaMemcpyHostToDevice, stream1);
    cudaMemcpyAsync(d_B, h_B, size, cudaMemcpyHostToDevice, stream2);
    cudaMemcpyAsync(d_C, h_C, size, cudaMemcpyHostToDevice, stream1);

    int blockSize = 256; // Number of threads per block
    // Calculate the number of blocks needed
    int gridSize = (n + blockSize - 1) / blockSize;

    // Launch mul kernel on stream1
    mulArray<<<gridSize, blockSize, 0, stream1>>>(n, d_E, d_A, d_B);

    // Launch add kernel on stream2 after mul kernel finishes (ensure order if needed)
    addArray<<<gridSize, blockSize, 0, stream2>>>(n, d_D, d_E, d_C);

    // Copy results back to host
    cudaMemcpyAsync(h_E, d_E, size, cudaMemcpyDeviceToHost, stream1);
    cudaMemcpyAsync(h_D, d_D, size, cudaMemcpyDeviceToHost, stream2);

    // Synchronize streams and measure time
    cudaStreamSynchronize(stream1);
    cudaStreamSynchronize(stream2);

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0;
    cudaEventElapsedTime(&ms, start, stop);
    printf("GPU time: %.4f ms\n", ms);

    // Validate on CPU
    check_correctness(n, h_A, h_B, h_C, h_D, h_E);

    // Free memory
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

    return 0;
}
// Compile with: nvcc -o add_mull_gpu add_mull_gpu.cu