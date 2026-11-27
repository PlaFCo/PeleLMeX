#!/bin/bash
#SBATCH --job-name=N2_10slm_600W_no-harps
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --ntasks=8
#SBATCH --time=24:00:00

# Load/activate whatever environment you normally use here.
source ~/spack/share/spack/setup-env.sh
spack load petsc
spack load openmpi
export LD_LIBRARY_PATH=$(spack location -i petsc)/lib:$LD_LIBRARY_PATH

# Compile the code
# make -j4

# Run the code
mpirun -np 8 ./PeleLMeX2d.gnu.MPI.AXISWIRL.ex \
                input.2d-test

