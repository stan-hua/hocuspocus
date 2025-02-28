#!/bin/bash -l
#SBATCH --job-name=id_train                  # Job name
#SBATCH --nodes=1                         # Number of nodes
#SBATCH --gres=gpu:1          # Request one GPU
#SBATCH --cpus-per-task=6                 # Number of CPU cores per task
#SBATCH --mem=16GB
#SBATCH --tmp=8GB
#SBATCH -o slurm/logs/slurm-train-%j.out
#SBATCH --time=12:00:00

# If you want to do it in the terminal,
# salloc --job-name=my_shell --nodes=1 --gres=gpu:NVIDIA_L40S:1 --cpus-per-task=6 --mem=32GB
# srun (command)

################################################################################
#                                 Environment                                  #
################################################################################
# TODO: Change environment as needed
# micromamba activate hocuspocus


################################################################################
#                                Model Training                                #
################################################################################
# srun python -m scripts.train_model -c "exp_adult_knee-baseline.ini"
# srun python -m scripts.train_model -c "exp_fetal-baseline.ini"
# srun python -m scripts.train_model -c "exp_peds_renal_sickkids-baseline.ini"

# srun python -m scripts.train_model -c "exp_adult_knee-baseline-aug.ini"
# srun python -m scripts.train_model -c "exp_fetal-baseline-aug.ini"
# srun python -m scripts.train_model -c "exp_peds_renal_sickkids-baseline-aug.ini"

# srun python -m scripts.train_model -c "exp_adult_knee-aug-exclude_label.ini"
# srun python -m scripts.train_model -c "exp_fetal-aug-exclude_label.ini"