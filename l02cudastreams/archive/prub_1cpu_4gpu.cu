#include <cstdio>
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>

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
        if (fabs(E[i] - expectedE) >= 1e-10 || fabs(D[i] - expectedD) >= 1e-10)
        {
            printf("Mismatch at i=%d: A=%.6f, B=%.6f, C=%.6f, E=%.6f (exp=%.6f), D=%.6f (exp=%.6f)\n",
                   i, A[i], B[i], C[i], E[i], expectedE, D[i], expectedD);
            assert(false);
        }
    }
    printf(" Results are correct!\n");
}

int main()
{
    int n = 1 << 20;
    int numDevices = 0;
    cudaGetDeviceCount(&numDevices);
    if (numDevices < 1)
    {
        printf("No CUDA devices found.\n");
        return 1;
    }

    printf("Found %d CUDA device(s)\n", numDevices);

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

    // Use device 0 to measure total time
    cudaSetDevice(0);
    cudaEvent_t totalStart, totalStop;
    cudaEventCreate(&totalStart);
    cudaEventCreate(&totalStop);
    cudaEventRecord(totalStart);

    for (int dev = 0; dev < numDevices; ++dev)
    {
        cudaError_t err = cudaSetDevice(dev);
        if (err != cudaSuccess)
        {
            printf("Failed to set device %d: %s\n", dev, cudaGetErrorString(err));
            continue;
        }

        int start = dev * (n / numDevices);
        int end = (dev == numDevices - 1) ? n : (dev + 1) * (n / numDevices);
        int actualChunk = end - start;
        size_t actualSize = actualChunk * sizeof(double);

        double *d_A, *d_B, *d_C, *d_D, *d_E;
        cudaMalloc(&d_A, actualSize);
        cudaMalloc(&d_B, actualSize);
        cudaMalloc(&d_C, actualSize);
        cudaMalloc(&d_D, actualSize);
        cudaMalloc(&d_E, actualSize);

        cudaStream_t stream1, stream2;
        cudaStreamCreate(&stream1);
        cudaStreamCreate(&stream2);

        cudaEvent_t mul_start, mul_stop, add_start, add_stop, mul_done;
        cudaEventCreate(&mul_start);
        cudaEventCreate(&mul_stop);
        cudaEventCreate(&add_start);
        cudaEventCreate(&add_stop);
        cudaEventCreate(&mul_done);

        cudaMemcpyAsync(d_A, h_A + start, actualSize, cudaMemcpyHostToDevice, stream1);
        cudaMemcpyAsync(d_B, h_B + start, actualSize, cudaMemcpyHostToDevice, stream1);
        cudaMemcpyAsync(d_C, h_C + start, actualSize, cudaMemcpyHostToDevice, stream2);

        int blockSize = 256;
        int gridSize = (actualChunk + blockSize - 1) / blockSize;

        cudaEventRecord(mul_start, stream1);
        mulArray<<<gridSize, blockSize, 0, stream1>>>(actualChunk, d_E, d_A, d_B);
        cudaEventRecord(mul_stop, stream1);
        cudaEventRecord(mul_done, stream1);

        cudaStreamWaitEvent(stream2, mul_done, 0);
        cudaEventRecord(add_start, stream2);
        addArray<<<gridSize, blockSize, 0, stream2>>>(actualChunk, d_D, d_E, d_C);
        cudaEventRecord(add_stop, stream2);

        cudaMemcpyAsync(h_E + start, d_E, actualSize, cudaMemcpyDeviceToHost, stream1);
        cudaMemcpyAsync(h_D + start, d_D, actualSize, cudaMemcpyDeviceToHost, stream2);

        cudaStreamSynchronize(stream1);
        cudaStreamSynchronize(stream2);
        cudaDeviceSynchronize();

        float mul_ms = 0, add_ms = 0;
        cudaEventElapsedTime(&mul_ms, mul_start, mul_stop);
        cudaEventElapsedTime(&add_ms, add_start, add_stop);

        printf("[GPU %d] mulArray time: %.4f ms, addArray time: %.4f ms\n", dev, mul_ms, add_ms);

        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        cudaFree(d_D);
        cudaFree(d_E);
        cudaStreamDestroy(stream1);
        cudaStreamDestroy(stream2);
        cudaEventDestroy(mul_start);
        cudaEventDestroy(mul_stop);
        cudaEventDestroy(add_start);
        cudaEventDestroy(add_stop);
        cudaEventDestroy(mul_done);
    }

    // Make sure all GPUs are finished
    for (int d = 0; d < numDevices; ++d)
    {
        cudaSetDevice(d);
        cudaDeviceSynchronize();
    }

    // Return to device 0 to stop the timer
    cudaSetDevice(0);
    cudaEventRecord(totalStop);
    cudaEventSynchronize(totalStop);
    float total_ms = 0;
    cudaEventElapsedTime(&total_ms, totalStart, totalStop);
    // this time includes the time to copy data to and from the device
    // and the time to synchronize the device
    // and create/destroy streams/events
    printf(" Total GPU time across %d devices: %.4f ms\n", numDevices, total_ms);

    check_correctness(n, h_A, h_B, h_C, h_D, h_E);

#ifdef PRINT
    for (int i = 0; i < 10; ++i)
    {
        printf("[%d] A=%.3f, B=%.3f, C=%.3f, E=%.3f, D=%.3f\n",
               i, h_A[i], h_B[i], h_C[i], h_E[i], h_D[i]);
    }
#endif

    delete[] h_A;
    delete[] h_B;
    delete[] h_C;
    delete[] h_D;
    delete[] h_E;
    cudaEventDestroy(totalStart);
    cudaEventDestroy(totalStop);

    return 0;
}
