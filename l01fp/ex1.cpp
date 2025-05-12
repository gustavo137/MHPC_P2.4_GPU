/*
   This code demonstrates the use of floating-point types in C++.
   It includes the following features:

   Computes:
      Machine epsilon
      Overflow and underflow values
      Positive/negative infinity
      NaN (Not a Number)

   Demonstrates:
      min(), max(), abs(), hypot() for real numbers
      cabs() (complex absolute value) for complex numbers
      Behavior when using special floating-point values from part 1
*/

// C++ standard library headers

#include <iostream>
#include <limits>  // For std::numeric_limits
#include <cmath>   // For std::abs, std::hypot, isnan, isinf
#include <complex> // For std::complex, std::abs

int main()
{
   std::cout << "----- Floating Point Special Values -----\n";

   /*

   // 1. Estimate machine epsilon
   double epsilon = 1.0;
   while ((1.0 + epsilon / 2.0) != 1.0)
   {
      epsilon /= 2.0;
   }
   std::cout << "Estimated machine epsilon: " << epsilon << "\n";
   std::cout << "std::numeric_limits<double>::epsilon(): " << std::numeric_limits<double>::epsilon() << "\n";

   // 2. Estimate underflow (smallest positive number before zero)
   double underflow = 1.0;
   while (underflow / 2.0 > 0.0)
   {
      underflow /= 2.0;
   }
   std::cout << "Estimated underflow value: " << underflow << "\n";
   std::cout << "std::numeric_limits<double>::min(): " << std::numeric_limits<double>::min() << "\n";

   // 3. Estimate overflow (largest representable number)
   double overflow = 1.0;
   while (!std::isinf(overflow))
   {
      overflow *= 2.0;
   }
   std::cout << "Estimated overflow (reached infinity): " << overflow << "\n";
   std::cout << "std::numeric_limits<double>::max(): " << std::numeric_limits<double>::max() << "\n";

   // 4. Generate positive infinity
   double pos_inf = 1.0 / 0.0;
   std::cout << "Positive infinity: " << pos_inf << " (isinf: " << std::isinf(pos_inf) << ")\n";

   // 5. Generate negative infinity
   double neg_inf = -1.0 / 0.0;
   std::cout << "Negative infinity: " << neg_inf << " (isinf: " << std::isinf(neg_inf) << ")\n";

   // 6. Generate NaN (Not a Number)
   double nan_val = 0.0 / 0.0;
   std::cout << "NaN value: " << nan_val << " (isnan: " << std::isnan(nan_val) << ")\n";

   std::cout << "\n==== Standard Math Functions Test ====\n";

   double a = 3.0;
   double b = 4.0;

   std::cout << "max(" << a << ", " << b << ") = " << std::max(a, b) << "\n";
   std::cout << "min(" << a << ", " << b << ") = " << std::min(a, b) << "\n";
   std::cout << "abs(-" << a << ") = " << std::abs(-a) << "\n";
   std::cout << "hypot(" << a << ", " << b << ") = " << std::hypot(a, b) << " (should be 5.0)\n";

   // Complex absolute value: cabs (magnitude)
   std::complex<double> z(3.0, 4.0);
   std::cout << "cabs(3 + 4i) = " << std::abs(z) << " (should be 5.0)\n";

   std::cout << "\n==== Special Values in Math Functions ====\n";

   // Test behavior with special values
   std::cout << "abs(NaN) = " << std::abs(nan_val) << " (isnan: " << std::isnan(std::abs(nan_val)) << ")\n";
   std::cout << "abs(+inf) = " << std::abs(pos_inf) << " (isinf: " << std::isinf(std::abs(pos_inf)) << ")\n";
   std::cout << "min(NaN, 5) = " << std::fmin(nan_val, 5.0) << " (fmin handles NaN gracefully)\n";
   std::cout << "max(+inf, 100) = " << std::fmax(pos_inf, 100.0) << "\n";

   // Note: std::max/min return NaN if one arg is NaN, but fmin/fmax are safer alternatives

   */

   return 0;
}
