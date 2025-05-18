# SBATCH configuration

We will check how to set up the next variables in a **job.sh** for leonardo. 
~~~
#SBATCH -N 1                       ## Number of nodes
#SBATCH --ntasks-per-node=2        ## Number of MPI task per node
#SBATCH --cpus-per-task=8          ## Number of CPUs per MPI task
#SBATCH --gpus-per-node=2          ## Number of GPUs per node
~~~

In the previous exercise we have the **Total used CPUs**:
$$
(ntask\_per\_node) \times (cpus\_per\_task) = total\_CPUs,\\
2 \times 8 = 16,
$$
we use 16 CPUs of 32 per node and we have **2 used GPUs**.

| Directive           | Meaning                                                               |
| --------------------- | --------------------------------------------------------------------------- |
| `--ntasks-per-node=2` | Launch 2 **task MPI** (independent processes ) per node.                 |
| `--cpus-per-task=8`   | Each MPI task will use 8 **threads or CPUs** (useful if you use OpenMP internally). |
| `--gpus-per-node=2`   | Assigns 2 **GPUs** to the node.                                    |

Good practice: If we are using 2 GPUs and 2 tasks, ideally each task should use a different GPU. You can control this within your code with cudaSetDevice(rank) or similar.

**Visual view**
~~~
Nodo 0:
 ├── Tarea MPI 0 (rank 0)
 │    ├─ Usa 8 CPUs
 │    └─ Usa GPU 0
 └── Tarea MPI 1 (rank 1)
      ├─ Usa 8 CPUs
      └─ Usa GPU 1
~~~

In the code **add_mull_gpu_v2.cu** we are not using MPI instead we have a single process that launches CUDA kernels and streams from the CPU, the best combination of --ntasks-per-node, --cpus-per-task and -gpus-per-node must:

- Use 1 task (because you only have one process that calls CUDA kernels).

- Give enough CPUs (although you probably don’t use OpenMP, there is still CPU overload that launches kernels, handles memory, etc.).

- Use 1 GPU, since all your code launches kernels on a single device (no explicit selection with cudaSetDevice()).

~~~
#SBATCH -N 1                      # 1 node
#SBATCH --ntasks-per-node=1      # 1 task per node (we dont use MPI)
#SBATCH --cpus-per-task=4        # 4 CPUs to launch the kernels and manage memory
#SBATCH --gpus-per-node=1        # 1 GPU
~~~

Since we don’t use cudaSetDevice(), the process will default to GPU 0. This is fine as long as you only have one task running on a single GPU.

One way to use more than one GPU we need to consider:

- call cudaSetDevice(rank) or something similar.

- run in multiple processes (for example with MPI) or threads.

- divide data between devices.

Since the current code doesn’t do that, using --gpus-per-node=2 only works if we manually control the mapping with cudaSetDevice() (and that’s not done yet!).