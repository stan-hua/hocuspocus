#!/bin/bash -l
#SBATCH --job-name=ood_eval                   # Job name
# --gres=gpu:NVIDIA_H100_NVL:1                      # Request one GPU
#SBATCH --nodes=1                         # Number of nodes
#SBATCH --cpus-per-task=8                 # Number of CPU cores per task
#SBATCH --mem=48GB
#SBATCH -o slurm/logs/slurm-eval-%j.out
#SBATCH --time=48:00:00

# If you want to do it in the terminal,
# salloc --job-name=my_shell --nodes=1 --cpus-per-task=6 --mem=32GB
# salloc --job-name=my_shell --nodes=1 --gres=gpu:1 --cpus-per-task=6 --mem=32GB
# NVIDIA_H100_80GB_HBM3, NVIDIA_H100_NVL
# srun (command)

################################################################################
#                              Setup Environment                               #
################################################################################
# TODO: Change environment as needed
# micromamba activate hocuspocus
# TODO: Change data directory
# export OOD_DATA_DIR="$HOME/data/OODUltrasound"

################################################################################
#                                  Constants                                   #
################################################################################
# Specify experiment to evaluate
EXP_NAMES=(
    # exp_adult_knee-baseline-aug
    # exp_adult_knee-aug-exclude_label

    # exp_fetal-baseline-aug
    # exp_fetal-baseline-aug-exclude_label

    exp_peds_renal_sickkids-baseline-aug
)

# Best/Last Checkpoint
CKPT_OPTION="best"

DSETS=(
    # [HocusPOCUS]
    "hocuspocus_atlas_without_bg"
    "hocuspocus_quality"
    "hocuspocus_noise"
    "hocuspocus_atlas_with_bg"

    # # [Adult Knee] 
    # "adult_knee"

    # # [Fetal]
    # "fetal"
    # "fetal_africa"
    # "fetal_sinai"

    # [Peds Renal]
    "peds_renal_sickkids"
    "peds_renal_stanford"
)
SPLITS=(
    "val"
    "test"
)

# If True, overwrite existing results
OVERWRITE="True"


################################################################################
#                                  Inference                                   #
################################################################################
# Perform inference
for EXP_NAME in "${EXP_NAMES[@]}"; do
    for DSET in "${DSETS[@]}"; do
        for SPLIT in "${SPLITS[@]}"; do
            srun python -m scripts.eval_model main \
                --task "infer" \
                --exp_name $EXP_NAME \
                --dset $DSET\
                --split $SPLIT \
                --overwrite_existing $OVERWRITE \
                --ckpt_option $CKPT_OPTION \
                --use_comet_logger;
        done
    done
done
