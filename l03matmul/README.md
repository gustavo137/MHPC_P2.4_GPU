
# Matrix multiplication with OpenMP or OpenACC #

1. Implement matrix multiplication for square dense matrices using
   either OpenACC or OpenMP directives. You can port it from your CUDA
   code if you already have it.  You don't have to get the best time but
   you have to use multiple thread configurations for comparison.
   Report the time for running your implementation on a single node of a
   cluster.  Use matrices of sizes from 500 to 3000 with a step of 500
   (N=500, 1000, 1500, 2000, 2500, 3000). Also report the associated
   performance rate as 2\*N\*N\*N/time where N is the size of all 3
   square matrices A, B, and C.  Remember to use SI unit prefixes to
   keep your result values at a reasonable level between 0 and 1000.

2. Change your code to multiply a triangular matrix (choose only one:
   upper or lower) by a square one. Repeat your tests using performance
   rate N*N*N/time. This will allow you to compare influence of
   non-square matrix shapes on GPU performance.
