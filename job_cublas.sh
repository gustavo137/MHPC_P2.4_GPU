#!/bin/bash
#SBATCH --job-name=mm_cu50    ## Job name
#SBATCH --output=out_1N50k.datg   ## Output file
#SBATCH -N 1                       ## Number of nodes
#SBATCH --ntasks-per-node=4        ## Number of MPI tasks per node (matching GPUs)
#SBATCH --cpus-per-task=8          ## CPUs per MPI task
#SBATCH --time=00:30:00            ## Time limit hrs:min:sec
#SBATCH --gpus-per-node=4          ## --gres=gpu:1
##SBATCH --mem=32GB
#SBATCH -A ICT24_MHPC              ## Project allocation
#SBATCH -p boost_usr_prod           ## Partition, to star faster use: #SBATCH --qos=boost_qos_dbg
         ## -p boost_usr_prod the basic
ulimit -u unlimited 

echo "Running mm N1"
#module load ...

module load openmpi/4.1.6--nvhpc--24.3
module load openblas/0.3.24--nvhpc--23.11

#to compile: Ivan:mpic++ -cuda -cudalib:cublas -O3 main.cpp -o main.x -I. -I${OPENBLAS_INC} -L${OPENBLAS_LIB} -lopenblas
# mpic++ -O3 -march=native -cudalib:cublas main.cpp -o main.x -I. -lopenblas

mpic++ -cuda -cudalib:cublas -O3 -march=native main.cpp -o main.xcu -I. -I${OPENBLAS_INC} -L${OPENBLAS_LIB} -lopenblas
#to run
mpirun ./main.xcu 50000