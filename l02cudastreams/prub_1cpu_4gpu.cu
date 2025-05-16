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
	printf("\u2705 Results are correct!\n");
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

	//size_t totalSize = n * sizeof(double); // not needed 
	int chunk = n / numDevices;
	size_t chunkSize = chunk * sizeof(double);

	// Because we are using new double[n], and delete[] this code is C++ code
	// To make it C code, we could use malloc and free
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

	cudaEvent_t totalStart, totalStop;
	cudaEventCreate(&totalStart);
	cudaEventCreate(&totalStop);
	cudaEventRecord(totalStart);

	for (int dev = 0; dev < numDevices; ++dev)
	{
		cudaSetDevice(dev);

		double *d_A, *d_B, *d_C, *d_D, *d_E;
		cudaMalloc(&d_A, chunkSize);
		cudaMalloc(&d_B, chunkSize);
		cudaMalloc(&d_C, chunkSize);
		cudaMalloc(&d_D, chunkSize);
		cudaMalloc(&d_E, chunkSize);

		cudaStream_t stream1, stream2;
		cudaStreamCreate(&stream1);
		cudaStreamCreate(&stream2);

		int offset = dev * chunk;
		cudaMemcpyAsync(d_A, h_A + offset, chunkSize, cudaMemcpyHostToDevice, stream1);
		cudaMemcpyAsync(d_B, h_B + offset, chunkSize, cudaMemcpyHostToDevice, stream1);
		cudaMemcpyAsync(d_C, h_C + offset, chunkSize, cudaMemcpyHostToDevice, stream2);

		int blockSize = 256;
		int gridSize = (chunk + blockSize - 1) / blockSize;

		cudaEvent_t mul_start, mul_stop, add_start, add_stop;
		cudaEventCreate(&mul_start);
		cudaEventCreate(&mul_stop);
		cudaEventCreate(&add_start);
		cudaEventCreate(&add_stop);

		cudaEventRecord(mul_start, stream1);
		mulArray<<<gridSize, blockSize, 0, stream1>>>(chunk, d_E, d_A, d_B);
		cudaEventRecord(mul_stop, stream1);

		cudaEventRecord(add_start, stream2);
		addArray<<<gridSize, blockSize, 0, stream2>>>(chunk, d_D, d_E, d_C);
		cudaEventRecord(add_stop, stream2);

		cudaMemcpyAsync(h_E + offset, d_E, chunkSize, cudaMemcpyDeviceToHost, stream1);
		cudaMemcpyAsync(h_D + offset, d_D, chunkSize, cudaMemcpyDeviceToHost, stream2);

		cudaStreamSynchronize(stream1);
		cudaStreamSynchronize(stream2);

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
	}

	cudaEventRecord(totalStop);
	cudaEventSynchronize(totalStop);
	float total_ms = 0;
	cudaEventElapsedTime(&total_ms, totalStart, totalStop);
	printf("\n\u23F1\uFE0F Total GPU time across %d devices: %.4f ms\n", numDevices, total_ms);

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
