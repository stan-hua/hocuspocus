"""
constants.py

Description: Contains global constants used throughout project
"""

# Standard libraries
import os
from os.path import join, dirname


SEED = 42

################################################################################
#                                  Data Paths                                  #
################################################################################
# Project directories to load data (images, metadata)
DIR_HOME = os.environ["HOME"]
DIR_PROJECT = dirname(dirname(__file__))

# Path to data directory
DIR_DATA = os.environ.get("OOD_EXAMPLES_DATA_DIR", join(DIR_PROJECT, "data"))
DIR_DATA_MAP = {
    "save": join(DIR_DATA, "save_data"),
    "metadata": join(DIR_DATA, "metadata"),
    "adult_knee": join(DIR_DATA, "adult_knee_planes"),
    "fetal": join(DIR_DATA, "fetal_planes"),
    "peds_renal_sickkids": join(DIR_DATA, "peds_renal_sickkids"),
    "peds_renal_stanford": join(DIR_DATA, "peds_renal_stanford"),
}
DIR_METADATA_MAP = {
    "adult_knee": join(DIR_DATA_MAP["metadata"], "adult_knee-metadata.csv"),
    "fetal": join(DIR_DATA_MAP["metadata"], "fetal-metadata.csv"),
    "peds_renal_sickkids": join(DIR_DATA_MAP["metadata"], "peds_renal_sickkids-metadata.csv"),
    "peds_renal_stanford": join(DIR_DATA_MAP["metadata"], "peds_renal_stanford-metadata.csv"),
}

# Directory containing configurations
DIR_CONFIG = join(DIR_PROJECT, "config")
# Directory containing config specifications
DIR_CONFIG_SPECS = join(DIR_CONFIG, "configspecs")

# Local directory to save data (model weights, embeddings, figures)
DIR_SAVE_DATA = DIR_DATA_MAP["save"]
DIR_TRAIN_RUNS = join(DIR_SAVE_DATA, "train_runs")
DIR_INFERENCE = join(DIR_SAVE_DATA, "inference")
DIR_EMBEDS = join(DIR_SAVE_DATA, "embeddings")
DIR_FIGURES = join(DIR_SAVE_DATA, "figures")
DIR_FINDINGS = join(DIR_SAVE_DATA, "findings")

# Directory containing eda figures
DIR_FIGURES_EDA = join(DIR_FIGURES, "eda")
# Directory containing UMAP figures
DIR_FIGURES_UMAP = join(DIR_FIGURES, "umap")
# Directory containing GradCAM figures
DIR_FIGURES_CAM = join(DIR_FIGURES, "grad_cam")
# Directory containing prediction-related figures
DIR_FIGURES_PRED = join(DIR_FIGURES, "predictions")


################################################################################
#                                 Data Related                                 #
################################################################################
# Image size
IMG_SIZE = (224, 224)

# List of datasets
ALL_DATASETS = ["adult_knee", "fetal", "peds_renal_sickkids", "peds_renal_stanford"]

# Mapping of dataset to label column to classes
DSET_TO_COL_TO_CLASSES = {
    "adult_knee": {
        "label": [
            "anterior suprapatellar longitudinal",
            "anterior suprapatellar transverse in 30 degrees flexion",
            "anterior suprapatellar transverse in maximal flexion",
            "lateral longitudinal",
            "medial longitudinal",
            "posterior medial transverse",
        ],
    },
    "fetal": {
        "label": [
            "fetal_abdomen",
            "fetal_brain",
            "fetal_femur",
            "fetal_thorax",
            "maternal_cervix",
        ],
    },
    "peds_renal_sickkids": {
        "label": ["Transverse", "Sagittal"],
    },
    "peds_renal_stanford": {
        "label": ["Transverse", "Sagittal"],
    },
}

# Mapping of dataset to label column to weights
DSET_TO_COL_TO_CLASSES = {
    "adult_knee": {
        "label": [
            "anterior suprapatellar longitudinal",
            "anterior suprapatellar transverse in 30 degrees flexion",
            "anterior suprapatellar transverse in maximal flexion",
            "lateral longitudinal",
            "medial longitudinal",
            "posterior medial transverse",
        ],
    },
    "fetal": {
        "label": [
            "fetal_abdomen",
            "fetal_brain",
            "fetal_femur",
            "fetal_thorax",
            "maternal_cervix",
        ],
    },
    "peds_renal_sickkids": {
        "label": ["Transverse", "Sagittal"],
    },
    "peds_renal_stanford": {
        "label": ["Transverse", "Sagittal"],
    },
}


# Mapping of dataset to normalizing constants
DSET_TO_NORM = {}

# Column containing image ID
ID_COL = "id"
