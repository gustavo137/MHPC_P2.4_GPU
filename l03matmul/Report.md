# Performance Comparison: Square Matrix vs Triangular Matrix Multiplication (OpenACC)

This report compares the performance of matrix multiplication using OpenACC under two conditions:

1. **Square × Square Matrix Multiplication**
2. **Triangular (Matrix A) × Square Matrix Multiplication**

## Performance Comparison (GFLOP/s)

| Matrix Size (N) | Square Matrix | Triangular A | % Difference |
|-----------------|----------------|---------------|---------------|
| 500             | 2.23           | 1.20          | **-46.1%**    |
| 1000            | 123.66         | 100.43        | **-18.8%**    |
| 1500            | 119.18         | 112.66        | **-5.5%**     |
| 2000            | 113.82         | 110.59        | **-2.8%**     |
| 2500            | 127.55         | 109.20        | **-14.4%**    |
| 3000            | 127.99         | 121.88        | **-4.8%**     |

---

## Analysis

- **For small matrices (N = 500, 1000)**:
  - Triangular matrix multiplication shows a significant performance drop.
  - For N = 500, performance is **46% lower**.
  - For N = 1000, it's **about 19% lower**.
  - This is likely due to control-flow overhead having a larger impact when the overall workload is small.

- **For large matrices (N ≥ 1500)**:
  - The performance gap decreases considerably.
  - The GPU parallelism is better utilized, and the skipped elements in the triangular matrix have a smaller relative cost.

- **For specific sizes (e.g., N = 2500)**:
  - Variations in performance may be due to:
    - Memory coalescing,
    - Thread divergence,
    - SM occupancy,
    - Caching behavior.

---

## Conclusion

- Using a triangular matrix A **reduces performance**, but **the impact becomes minor as N increases**.
- For large matrices, triangular matrix multiplication **remains efficient** and may even be faster overall due to fewer floating-point operations required.

# FLOPs Analysis:

This section analyzes the number of floating-point operations (FLOPs) performed when multiplying a square matrix `B` by a **lower triangular matrix `A`**, optimized to skip multiplications by zero.

## 1. FLOPs in Full Square Matrix Multiplication

For two full $N \times N$ matrices, the number of operations is:

* Each output element: $N$ multiplications and $N - 1$ additions → approx. **2·N³ FLOPs** total.

## 2. FLOPs in Lower Triangular Matrix Multiplication (Optimized)

In our implementation, we limit the loop `k` to go from `0` to `i` (i.e., only non-zero elements of `A`):

```cpp
for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j)
        for (int k = 0; k <= i; ++k)
            sum += A[i * N + k] * B[k * N + j];
```

This means:

* In row `i`, only $i + 1$ multiplications are performed for each column `j`.
* Total FLOPs:

$$
\sum_{i=0}^{N-1} \sum_{j=0}^{N-1} 2(i + 1) = 2N \cdot \sum_{i=0}^{N-1} (i + 1) = 2N \cdot \frac{N(N + 1)}{2} = N^2(N + 1)
$$

## FLOPs Comparison Table

| N    | Full Matrix FLOPs                 | Triangular A FLOPs                             | % Reduction |
| ---- | --------------------------------- | ---------------------------------------------- | ----------- |
| 500  | $2 \cdot 500^3 = 250 \times 10^6$ | $500^2 \cdot 501 = 125.25 \times 10^6$         | \~50%       |
| 1000 | $2 \cdot 10^9$                    | $10^6 \cdot 1001 = 1.001 \cdot 10^9$           | \~50%       |
| 1500 | $6.75 \cdot 10^9$                 | $2.25 \cdot 10^6 \cdot 1501 = 3.38 \cdot 10^9$ | \~50%       |

As $N$ increases, the ratio of triangular FLOPs to full FLOPs approaches:

$$
\frac{N^2(N + 1)}{2N^3} = \frac{N + 1}{2N} \to 0.5 \text{ as } N \to \infty
$$

## Conclusion

* The optimized loop with `k <= i` effectively avoids unnecessary multiplications by zero.
* This reduces the number of FLOPs by nearly **50%**, especially for large matrices.
* This explains the improved performance observed in triangular matrix multiplication benchmarks.


