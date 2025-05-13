#!/bin/bash
#SBATCH --job-name=mm_cu50          ## Job name
#SBATCH --output=out_gpu_1.datg     ## Output file
#SBATCH -N 1                        ## Number of nodes
#SBATCH --ntasks-per-node=1         ## Number of MPI tasks per node (matching GPUs, 4 CPUs original)
#SBATCH --cpus-per-task=8           ## CPUs per MPI task
#SBATCH --time=00:30:00             ## Time limit hrs:min:sec
#SBATCH --gpus-per-node=1           ## --gres=gpu:1
##SBATCH --mem=32GB
#SBATCH -A ICT24_MHPC               ## Project allocation
#SBATCH -p boost_usr_prod           ## Partition, to star faster use: #SBATCH --qos=boost_qos_dbg
                                    ## -p boost_usr_prod the basic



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

# to compile without the printing 
#nvc++ add_mull_gpu.cu -o add_mull_gpu.xcu
nvc++ event_timer.cu -o event_timer.xcu
# to run execute
./add_mull_gpu.xcu