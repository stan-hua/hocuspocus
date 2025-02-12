"""
constants.py

Description: Containts global constants
"""

# Standard libraries
import os


################################################################################
#                                  Constants                                   #
################################################################################
# Random seed
SEED = 42

# Set data directories
DATA_DIR = os.environ.get("OOD_DATA_DIR", "ood_data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
CLEAN_DATA_DIR = os.environ.get("DIR_HOCUS_POCUS", os.path.join(DATA_DIR, "clean"))

# Mapping of dataset name to directories
DATASET_TO_DIR = {
    "raw": {
        "pocus_atlas": os.path.join(RAW_DATA_DIR, "pocus_atlas"),
    },
    "clean": {
        "pocus_with_bg": os.path.join(CLEAN_DATA_DIR, "pocus_with_bg"),
        "pocus_without_bg": os.path.join(CLEAN_DATA_DIR, "pocus_without_bg"),
        "background": os.path.join(CLEAN_DATA_DIR, "pocus_extracted_bg"),
        "pocus_noise": os.path.join(CLEAN_DATA_DIR, "pocus_noise"),
        "pocus_quality": os.path.join(CLEAN_DATA_DIR, "pocus_quality"),
    }
}

# List of views for HocusPOCUS - Atlas dataset
ADULT_VIEWS = [
    "renal", "ocular", "ob_gyn", "biliary", "musculoskeletal", "lung", "trauma",
    "echocardiography", "peds_lung", "soft_tissue", "aorta", "gastrointestinal",
    "vascular",
]
PEDS_VIEWS = [
    "pediatric", "peds_gastrointestinal", "peds_musculoskeletal", "peds_biliary",
    "peds_lung",
]
ALL_VIEWS = ADULT_VIEWS + PEDS_VIEWS

# Mapping of dataset to views
DATASET_TO_VIEWS = {
    "pocus_atlas": {
        "adult": ADULT_VIEWS,
        "pediatric": PEDS_VIEWS,
        "all": ALL_VIEWS,
    },
    "pocus_quality": {
        "all": ["breast", "carotid", "kidney", "liver", "thyroid"],
    }
}
