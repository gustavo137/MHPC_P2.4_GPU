#!/bin/bash
#SBATCH --job-name=addmul_multiGPU        ## Job name
#SBATCH --output=out_1cpu_4gpu.datg         ## Output file
#SBATCH --error=error_Job_4gpu.err             ## standard error file
#SBATCH -N 1                              ## Number of nodes
#SBATCH --ntasks-per-node=1               ## One MPI task
#SBATCH --cpus-per-task=4                 ## CPUs per MPI task (adjust if needed)
#SBATCH --time=00:30:00                   ## Time limit
#SBATCH --gpus-per-node=4                 ## Request 4 GPUs on the node
#SBATCH --mem=32GB
#SBATCH -A ICT25_MHPC_0                   ## Project allocation
#SBATCH -p boost_usr_prod                 ## Partition
#SBATCH --qos=boost_qos_dbg               ## Sub-partition for debug/fast start

module load nvhpc
module load cuda

echo "Running with 1 task per node (No MPI used)  1 CPU to launch the kernes and 4 GPU"
# to compile and print use:
#nvc++ -DPRINTadd_mull_gpu_v2.cu -o add_mull_gpu_v2.xcu 
# to compile without the printing, nvcc for .c and nvc++ for .cpp
nvcc prub_1cpu_4gpu.cu -o prub_1cpu_4gpu.xcu 
# to run execute
./prub_1cpu_4gpu.xcu
