#!/bin/bash
#SBATCH --job-name=mmt_acc          ## Job name
#SBATCH --output=out_mm_tri_acc.datg     ## Output file
#SBATCH --error=err_tri_acc.err            ## standard error file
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
module load nvhpc

echo "Compiling..."
nvc++ -O3 -acc mm_trian_acc.cpp -o mm_trian_acc.xcu
# running
./mm_trian_acc.xcu
#rm mm_trian_acc.xcu
