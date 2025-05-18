// This program demonstrates the use of CUDA streams and events
// to perform concurrent execution of two kernels on the GPU.

// Includes necessary headers
#include <cstdio>
#include <cuda_runtime.h>

// The header <cassert> gives you everything from the Standard C header <assert.h>
// but wrapped in namespace std; (This is a pattern, C++ provides <cXYZ>
// corresponding to each C header <XYZ.h>: <cstdlib>, <cmath>, etc.)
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
    // Set n to 2 raised to the power of 20, which is 1,048,576 (approximately 1 million elements)
    //  It shifts the binary 1 left by 20 positions.
    //  In binary, that means: 1 << 0 = 1, 1 << 1 = 2, 1 << 2 = 4, 1 << 3 = 8, ..., 1 << 20 = 1,048,576
    //  This is a common trick in high-performance computing to quickly define
    //  large array sizes that are powers of 2 (which are often GPU-friendly).
    int n = 1 << 20; // 1M elements //is a bitwise left shift operation //
    size_t size = n * sizeof(double);

    // Host arrays
    // Because we are using new double[n], and delete[] this code is C++ code
    // To make it C code, we could use malloc and free
    // Allocating memory on the host for the arrays
    double *h_A = new double[n];
    double *h_B = new double[n];
    double *h_C = new double[n];
    double *h_D = new double[n];
    double *h_E = new double[n];

    // We fill the host arrays
    for (int i = 0; i < n; ++i)
    {
        h_A[i] = 1.0 + i * 0.000001;
        h_B[i] = 2.0 - i * 0.000001;
        h_C[i] = 3.0;
    }
    // Device arrays
    // Allocating memory on the device for the arrays
    double *d_A, *d_B, *d_C, *d_D, *d_E;
    cudaMalloc(&d_A, size);
    cudaMalloc(&d_B, size);
    cudaMalloc(&d_C, size);
    cudaMalloc(&d_D, size);
    cudaMalloc(&d_E, size);

    // Create streams
    // Creating two CUDA streams for concurrent execution
    // Streams allow for overlapping data transfers and kernel execution
    // This can improve performance by utilizing the GPU more efficiently
    // by allowing one stream to perform computations while another stream is transferring data
    // between the host and device.
    // This is particularly useful for hiding memory transfer latencies.
    // The streams are created using cudaStreamCreate, which initializes a new stream
    // and returns a handle to it.
    // The streams are identified by the stream1 and stream2 variables.
    cudaStream_t stream1, stream2; // 2 GPU streams ****
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);

    // Create events
    // This code uses events to synchronize instead of cudaStreamSynchronize.
    // Creating CUDA events for timing and synchronization
    // Events are used to mark specific points in the execution of a CUDA program
    // and can be used to measure elapsed time or synchronize between different streams.
    // The events are created using cudaEventCreate, which initializes a new event
    // and returns a handle to it.
    // The events are identified by the start, stop, mul_done, add_done, mul_start, mul_stop, add_start, and add_stop variables.
    // The start and stop events are used to measure the total execution time,
    // while the mul_done and add_done events are used to synchronize between the two streams.
    // The mul_start, mul_stop, add_start, and add_stop events are used to measure the execution time of the individual kernels.
    cudaEvent_t start, stop, mul_done, add_done, mul_start, mul_stop, add_start, add_stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventCreate(&mul_done);
    cudaEventCreate(&add_done);
    cudaEventCreate(&mul_start);
    cudaEventCreate(&mul_stop);
    cudaEventCreate(&add_start);
    cudaEventCreate(&add_stop);

    // Record the start event
    // This marks the beginning of the execution time measurement
    // The cudaEventRecord function is used to record an event in a specific stream.
    // The start event is recorded in the default stream (stream1).
    // This allows us to measure the time taken for the entire execution of the program.
    // The cudaEventRecord function is non-blocking, meaning it returns immediately
    // and does not wait for the event to complete.
    cudaEventRecord(start);

    // Transfer inputs
    // Transfer input data to device asynchronously using different streams
    // The cudaMemcpyAsync function is used to transfer data between the host and device asynchronously.
    // This allows for overlapping data transfers and kernel execution,
    // which can improve performance by utilizing the GPU more efficiently.
    // The cudaMemcpyAsync function takes the following parameters:
    // - The destination pointer (d_A, d_B, d_C) on the device
    // - The source pointer (h_A, h_B, h_C) on the host
    // - The size of the data to be transferred (size)
    // - The direction of the transfer (cudaMemcpyHostToDevice or cudaMemcpyDeviceToHost)
    // - The stream in which the transfer should occur (stream1 or stream2)
    // The cudaMemcpyAsync function is non-blocking, meaning it returns immediately
    // and does not wait for the transfer to complete.
    // This allows the GPU to continue executing other tasks while the transfer is in progress.
    cudaMemcpyAsync(d_A, h_A, size, cudaMemcpyHostToDevice, stream1); // copy from CPU (h) to GPU (d)
    cudaMemcpyAsync(d_B, h_B, size, cudaMemcpyHostToDevice, stream1);
    cudaMemcpyAsync(d_C, h_C, size, cudaMemcpyHostToDevice, stream2);

    // blockSize is the number of threads per block
    // gridSize is the number of blocks needed to cover the entire array
    // The gridSize is calculated by dividing the total number of elements (n)
    // by the number of threads per block (blockSize).
    // If n is not a multiple of blockSize, we add blockSize - 1 to ensure we have enough blocks.
    // This is a common pattern in CUDA programming to ensure that all elements are processed.
    // The gridSize is used to launch the kernel with the appropriate number of blocks.
    // The blockSize and gridSize variables are used to configure the kernel launch parameters.
    // The blockSize variable is set to 256, which means each block will have 256 threads.
    int blockSize = 256;
    int gridSize = (n + blockSize - 1) / blockSize;

    // Kernel 1: multiply A * B → E on stream1
    cudaEventRecord(mul_start, stream1);
    mulArray<<<gridSize, blockSize, 0, stream1>>>(n, d_E, d_A, d_B);
    cudaEventRecord(mul_stop, stream1);
    cudaEventRecord(mul_done, stream1);

    // stream2 will wait for mul_done before running addArray
    cudaStreamWaitEvent(stream2, mul_done, 0);
    cudaEventRecord(add_start, stream2);
    addArray<<<gridSize, blockSize, 0, stream2>>>(n, d_D, d_E, d_C);
    cudaEventRecord(add_stop, stream2);
    cudaEventRecord(add_done, stream2);

    // Copy results to host — but wait for completion via events
    cudaStreamWaitEvent(stream1, mul_done, 0);
    cudaMemcpyAsync(h_E, d_E, size, cudaMemcpyDeviceToHost, stream1);

    cudaStreamWaitEvent(stream2, add_done, 0);
    cudaMemcpyAsync(h_D, d_D, size, cudaMemcpyDeviceToHost, stream2);

    // Wait until both transfers complete (using events not stream sync)
    cudaEventRecord(stop, stream2);
    cudaEventSynchronize(stop);

    // Calculate elapsed time and print it
    float total_ms, add_ms, mul_ms;
    // The cudaEventElapsedTime function is used to calculate the elapsed time
    // between two recorded events (start and stop).
    // The elapsed time is returned in milliseconds (ms).
    // The cudaEventElapsedTime function takes the following parameters:
    // - A pointer to a float variable (ms) where the elapsed time will be stored
    // - The start event (start) that marks the beginning of the measurement
    // - The stop event (stop) that marks the end of the measurement
    // The cudaEventElapsedTime function is blocking, meaning it waits for the events to complete
    // before calculating the elapsed time.
    // This ensures that the elapsed time is accurate and reflects the total execution time.
    cudaEventElapsedTime(&total_ms, start, stop);
    cudaEventElapsedTime(&mul_ms, mul_start, mul_stop);
    cudaEventElapsedTime(&add_ms, add_start, add_stop);

    // Print the elapsed time
    printf("Total GPU time: %.4f ms\n", total_ms);
    printf("Kernel 1 (mulArray) time: %.4f ms\n", mul_ms);
    printf("Kernel 2 (addArray) time: %.4f ms\n", add_ms);
    printf("Total time (CPU + GPU): %.4f ms\n", total_ms + add_ms + mul_ms);
    printf("Total time (CPU + GPU) in seconds: %.4f s\n", (total_ms + add_ms + mul_ms) / 1000.0);

    // Check correctness in the host CPU
    // The check_correctness function is used to verify the correctness of the results.
    // It compares the computed results (h_E and h_D) with the expected results
    // (A * B and (A * B) + C) for each element in the arrays.
    // The check_correctness function takes the following parameters:
    // - The size of the arrays (n)
    // - The input arrays (h_A, h_B, h_C)
    // - The output arrays (h_D, h_E)
    // The check_correctness function uses assertions to check if the computed results
    // are within a small tolerance (1e-10) of the expected results.
    // If the results are correct, it prints a message indicating that the results are correct.
    // If the results are incorrect, it will trigger an assertion failure and terminate the program.
    // This is a common practice in CUDA programming to ensure that the results are correct
    // and to catch any errors early in the development process.
    check_correctness(n, h_A, h_B, h_C, h_D, h_E);

#ifdef PRINT
    // Print the first 10 elements of the results
    printf("First 10 elements of A, B, C, E and D:\n");
    for (int i = 0; i < 10; ++i)
    {
        printf("[%d] A=%.3f, B=%.3f, C=%.3f, E=%.3f, D=%.3f\n",
               i, h_A[i], h_B[i], h_C[i], h_E[i], h_D[i]);
    }
#endif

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
    cudaEventDestroy(mul_start);
    cudaEventDestroy(mul_stop);
    cudaEventDestroy(add_start);
    cudaEventDestroy(add_stop);

    // Return 0 to indicate successful completion of the program
    return 0;
}
