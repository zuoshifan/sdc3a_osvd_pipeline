#!/usr/bin/env bash


#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o job.%j.out
#SBATCH -p cpu
#SBATCH -J osvd


srun python plot_sdc3a_first_cube.py
srun python plot_sdc3a_first_cube_as_matrix.py
srun python plot_sdc3a_first_cube_svd_sigvals.py
srun python plot_sdc3a_first_cube_osvd_sigvals.py
srun python pipe_pca.py
srun python pipe_osvd.py
srun python plot_pk2d.py
