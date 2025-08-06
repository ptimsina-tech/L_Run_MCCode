#!/bin/bash
#SBATCH --job-name=h-series
#SBATCH --output=MCout.out
#SBATCH --error=MCout.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=07:00:00
#SBATCH --partition=standard
#SBATCH --account=t25_laccmss2025

# Load Modules #
module load intel-mkl/2021.4.0
module load cray-hdf5-parallel
module load cray-parallel-netcdf

## Load modules
module load spack/2022a
module load gcc/12.1.0-2022a-gcc_8.5.0-ivitefn
module load openmpi/4.1.3-2022a-gcc_12.1.0-slurm-pmix_v4-qg3dxke

## Compile C++ code
mpic++ -o Code_Salvage Code_Salvage.cpp

## --- Run the Application --- ##
##srun -n 4 $QE_PREFIX/bin/pw.x < scf.in > scf.out
srun -n 1 ./Code_Salvage 50