#!/bin/bash -l
#SBATCH --job-name=prep_dataset                   # Job name
#SBATCH --nodes=1                         # Number of nodes
#SBATCH --cpus-per-task=32                # Number of CPU cores per task
#SBATCH --mem=16GB
#SBATCH --tmp=4GB
#SBATCH -o slurm/logs/slurm-%j.out
#SBATCH --time=12:00:00


################################################################################
#                                 Environment                                  #
################################################################################
# Load any necessary modules or activate your virtual environment here
micromamba activate hocuspocus


################################################################################
#                                 Process Data                                 #
################################################################################
# 1. HP-Atlas (scrape from POCUS Atlas then process video)
srun python -m hocuspocus.scripts.create_dataset download_pocus_atlas
srun python -m hocuspocus.scripts.create_dataset process_pocus_atlas_dataset --extract_background=False --overwrite

# 2. HP-Quality (manually download from GrandChallenge - USEnhance 2023)
srun python -m hocuspocus.scripts.create_dataset download_pocus_quality
srun python -m hocuspocus.scripts.create_dataset create_pocus_quality_metadata

# 3. HP-Noise (generate data)
srun python -m hocuspocus.scripts.create_dataset create_pocus_noise_dataset
