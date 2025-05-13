
void
addArray(int n, double *D, double *E, double *C) {
  int i;
  for (i = 0; i < n; ++i)
    D[i] = E[i] + C[i];
}

void
mulArray(int n, double *E, double *A, double *B) {
  int i;
  for (i = 0; i < n; ++i)
    E[i] = A[i] * B[i];
}

int
main(void) {
  int i, n=1000;
  double A[n], B[n], C[n], E[n], D[n];

  mulArray(n, E, A, B);
  addArray(n, D, E, C);

  return 0;
}
