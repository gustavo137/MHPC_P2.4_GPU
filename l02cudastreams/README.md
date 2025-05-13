
# Simple DAG with CUDA streams #

Rewrite example code shown in addmul.c to use GPU, streams, and
ansynchronous kerlnel launches overlapping with memory transfers.  Your
code should create three arrays and then multiply two of them together
(A and B) with `mulArray()` function and add the result to the third
array (C) with `addArray()` function: `D[i]=A[i]*B[i] + C[i]`. All the
calculations should be done on the GPU. The inputs should be copied from
the CPU. The result D should be copied back to the CPU. The intermediate
result E[i]=A[i]\*B[i] should also be copied to the CPU.  You will need
to use at least two GPU streams and all your data transfers have to be
asynchronous. You are *not* allowed to use the default (NULL) stream to
submit your kernels or memory transfers.  The answer must be checked for
correctness on the CPU. Make sure that you test your code for different
thread counts and array sizes.  You may use the same stream and event
structure as presented during the lecture if you think it will work for
your implementation. I included event\_timer.cu to show a simple GPU
event timing example.
