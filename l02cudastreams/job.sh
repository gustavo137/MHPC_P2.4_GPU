#!/bin/bash
#SBATCH --job-name=addmull          ## Job name
#SBATCH --output=out_v1_gpu_1.datg     ## Output file
#SBATCH -N 1                        ## Number of nodes
#SBATCH --ntasks-per-node=1         ## Number of MPI tasks per node (matching GPUs, 4 CPUs original)
#SBATCH --cpus-per-task=8           ## CPUs per MPI task
#SBATCH --time=00:30:00             ## Time limit hrs:min:sec
#SBATCH --gpus-per-node=1         ## --gres=gpu:1
#SBATCH --mem=32GB
#SBATCH -A ICT25_MHPC_0             ## Project allocation
#SBATCH -p boost_usr_prod           ## basic

##SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg         ## Partition, to star faster use: #SBATCH --qos=boost_qos_dbg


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

echo "Running with gpu:1"
# to compile without the printing, nvcc for .c and nvc++ for .cpp
nvcc add_mull_gpu.cu -o add_mull_gpu.xcu 
#nvcc event_timer.cu -o event_timer.xcu
# to run execute
./add_mull_gpu.xcu

