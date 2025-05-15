# CUDA Functions Summary (Used in Asynchronous Streams & Events Example)

## Memory Management

### `cudaMalloc(void **devPtr, size_t size)`
- **What**: Allocates memory on the device (GPU).
- **Why**: To create space on the GPU to store input/output arrays like `A`, `B`, `C`, `D`, `E`.

### `cudaFree(void *devPtr)`
- **What**: Frees the previously allocated memory on the device.
- **Why**: To release GPU memory when it's no longer needed, preventing memory leaks.

### `cudaMemcpyAsync(void *dst, const void *src, size_t count, cudaMemcpyKind kind, cudaStream_t stream)`
- **What**: Asynchronously copies memory between host and device using the specified stream.
- **Why**: Enables overlapping data transfers with computation by performing them in different streams (non-blocking).

---

## Stream Management

### `cudaStreamCreate(cudaStream_t *stream)`
- **What**: Creates a new CUDA stream (non-default).
- **Why**: To run operations concurrently. Separate streams allow for overlap of memory transfers and kernel execution.

### `cudaStreamDestroy(cudaStream_t stream)`
- **What**: Destroys the specified stream.
- **Why**: Cleans up the created streams once all operations are completed.

### `cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags)`
- **What**: Makes a stream wait until a specific event has occurred.
- **Why**: Ensures correct ordering and dependency between kernels or memory transfers across streams.

---

## Event Management

### `cudaEventCreate(cudaEvent_t *event)`
- **What**: Creates a CUDA event.
- **Why**: Used for timing and synchronization between streams.

### `cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0)`
- **What**: Records an event in a specific stream.
- **Why**: Marks a point in the stream's execution timeline (e.g., after kernel launch or memory copy).

### `cudaEventSynchronize(cudaEvent_t event)`
- **What**: Blocks the host until the event has completed.
- **Why**: Waits until GPU operations up to that event have finished.

### `cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t stop)`
- **What**: Calculates the elapsed time (in milliseconds) between two events.
- **Why**: Measures GPU kernel execution time or overall runtime between operations.

---

## Kernel Execution

### `<<<gridDim, blockDim, sharedMem, stream>>>`
- **What**: Launches a GPU kernel with specified execution configuration and stream.
- **Why**: Enables launching kernels asynchronously in different streams.

---

## Validation

### `assert(condition)`
- **What**: Checks a condition and aborts the program if it's false.
- **Why**: Used to verify that the computed result matches the expected result on the host (CPU).

---

## Additional Notes

- **Default vs. Custom Streams**: Using custom streams (not `NULL`) is required for overlapping operations.
- **Asynchronous Behavior**: `cudaMemcpyAsync` and kernel launches only overlap when using different streams and pinned memory (in more advanced cases).
- **Events** are essential to synchronize between asynchronous operations **without blocking the CPU** unnecessarily.

- The header **< cassert >** gives you everything from the Standard C header < assert.h > but wrapped in namespace std; (This is a pattern, C++ provides < cXYZ > corresponding to each C header < XYZ.h >: < cstdlib >, < cmath >, etc.)

# Literature

- **CUDA** [documentation](https://docs.nvidia.com/cuda/).

- **openACC** standar documentation: [openACC](https://www.openacc.org/specification), [openACC-pdf](https://www.openacc.org/sites/default/files/inline-images/Specification/OpenACC-3.2-final.pdf).

- **opeMP** standar documentation: [openMP](https://www.openmp.org/resources/refguides/), [openMP-pdf](https://www.openmp.org/wp-content/uploads/OpenMP-API-Specification-6-0.pdf), [openMP-guide-pdf](https://www.openmp.org/wp-content/uploads/OpenMP-RefGuide-6.0-OMP60SC24-web.pdf). 