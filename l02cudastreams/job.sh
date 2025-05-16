#!/bin/bash
#SBATCH --job-name=addmull          ## Job name
#SBATCH --output=out_cpu1_gpu_1.datg     ## Output file
#SBATCH --error=error_Job.err            ## standard error file
#SBATCH -N 1                        ## Number of nodes
#SBATCH --ntasks-per-node=1         ## Number of MPI tasks per node
#SBATCH --cpus-per-task=4           ## CPUs per MPI task (each task uses 4 CPUs)
#SBATCH --time=00:30:00             ## Time limit hrs:min:sec
#SBATCH --gpus-per-node=1           ## --gres=gpu:1 Number of GPUs per node
#SBATCH --mem=32GB
#SBATCH -A ICT25_MHPC_0             ## Project allocation, account name
#SBATCH -p boost_usr_prod           ## Partition #SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg         ## Sub partition to star faster


module load nvhpc
module load cuda

#echo "Running first cuda program with nvc++ -cuda"
# to compile 
#nvc++ -cuda -DPRINT main.cu -o main.xcu -I. 
# to run execute 
#./main.xcu 9

#echo "Running first cuda program with nvc++"
## to compile and print use:
#nvc++ -DPRINT main.cu -o main.xcu -I.

echo "Running with 1 task per node (No MPI) 1 CPUs to launch the kernes and 1 GPU"
# to compile without the printing, nvcc for .c and nvc++ for .cpp
nvcc add_mull_gpu_v2.cu -o add_mull_gpu_v2.xcu 
#nvc++ -DPRINT main.cu -o main.xcu -I.
#nvcc event_timer.cu -o event_timer.xcu
# to run execute
./add_mull_gpu_v2.xcu

