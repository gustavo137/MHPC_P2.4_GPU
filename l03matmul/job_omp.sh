#!/bin/bash
#SBATCH --job-name=mm_omp          ## Job name
#SBATCH --output=out_mm_omp.datg     ## Output file
#SBATCH --error=err_omp.err            ## standard error file
#SBATCH -N 1                        ## Number of nodes
#SBATCH --ntasks-per-node=1         ## Number of MPI tasks per node
#SBATCH --cpus-per-task=4           ## CPUs per MPI task (each task uses 4 CPUs)
#SBATCH --time=00:30:00             ## Time limit hrs:min:sec
#SBATCH --gpus-per-node=1           ## --gres=gpu:1 Number of GPUs per node
#SBATCH --mem=32GB
#SBATCH -A ICT25_MHPC_0             ## Project allocation, account name
#SBATCH -p boost_usr_prod           ## Partition #SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg         ## Sub partition to star faster

# Load the required modules
module load gcc  

echo "Compiling..."
g++ -O3 mm_omp.cpp -o mm_omp.x -fopenmp

echo "Running with $t threads"
export OMP_NUM_THREADS=8
./mm_omp.x

# for t in 4, 8
# do
#     echo "Running with $t threads"
#     export OMP_NUM_THREADS=$t
#     ./mm_omp.x
# done


