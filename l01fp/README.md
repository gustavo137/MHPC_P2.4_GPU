
# Lab Exercise 1

1. Write and run code to compute epsilon (the largest positive number
   such that 1.0+epsilon is still 1.0 floating-point representation), an
   over/under-flow value, positive/negative infinity, and NaN (compare
   and test with C and C++ standard library constants and functions for
   special floating-point values).

   The exercise is called **ex1.cpp**.

   Why this is important:

   In High-Performance Computing (HPC), floating-point rounding errors can accumulate. Knowing epsilon helps you:

      - Design numerically stable algorithms

      - Understand precision limits

      - Handle convergence checks (if (abs(a - b) < epsilon))

   Floating point numbers (double) have finite precision, and cannot represent infinite decimal places. When you divide a number so much that it no longer fits in the format, the representation becomes 0.0 (under the data type boundaries).

   Difference between underflow and epsilon:

      - epsilon: smallest difference for which $1.0 + \epsilon \neq 1.0$

      - underflow: the smallest positive number that is not rounded to 0

2. Write and test code to compute min()/max(), abs(), hypot() for real
   numbers and cabs() for complex numbers. Test their behavior for
   special floating-point values from #1 above.


**Note:** The results sometimes exactly equal, depending on compiler and platform.



Please do not try to match the system-provided values exactly: only
close estimates are required.

Please comment your code extensively so it is comfortable to reada by a
human. This is especially important if you choose to ignore some of the
obscure corner cases of floating-point behavior.
