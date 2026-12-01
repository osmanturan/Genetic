#!/bin/bash
#$ -N Furkan
#$ -cwd
#$ -o out
#$ -e err
#$ -pe mpi 24
#$ -S /bin/bash
#$ -V
~/miniconda3/bin/mpirun --mca btl vader,self -np 24 python run_mpi.py
