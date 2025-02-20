"""
constants.py

Description: Containts global constants
"""

# Standard libraries
import os


################################################################################
#                              Create Root Folder                              #
################################################################################
def create_hocuspocus_root():
    """
    Create `.hocuspocus` directory at root to store data
    """
    home = os.path.expanduser("~")
    dirpath = os.path.join(home, ".hocuspocus")
    try:
        os.makedirs(dirpath, exist_ok=True)
        return dirpath
    except:
        warnings.warn("Failed to setup default `.hocuspocus` in $HOME directory!")
        return None


################################################################################
#                                  Constants                                   #
################################################################################
# Random seed
SEED = 42

# Set data directories
# NOTE: The raw data directory stores temporary data used to make the HocusPOCUS datasets
# NOTE: The clean data directory stores the final HocusPOCUS data files
DATA_DIR = os.environ.get("OOD_DATA_DIR", create_hocuspocus_root())
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
# CLEAN_DATA_DIR = os.environ.get("DIR_HOCUS_POCUS", os.path.join(DATA_DIR, "clean"))
CLEAN_DATA_DIR = os.environ.get("DIR_HOCUS_POCUS", create_hocuspocus_root())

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


################################################################################
#                             Dataset Information                              #
################################################################################
DATASET_INFO = {
    "atlas": {
        "name": "HocusPOCUS - Atlas dataset",
        "description": "POCUS Atlas data to test OODness of ultrasounds in various specialties",
        # TODO: Add Zenodo links after uploading it later
        "url": "",
        "filename": "",
        "md5": "",
        "license": "CC BY-NC 4.0",
        "n_videos": {
            "ood_train": 176,
            "ood_val": 217,
            "ood_test": 461,
        },
        "n_images": {
            "ood_train": 9900,
            "ood_val": 12031,
            "ood_test": 26768,
        },
        "n_videos_by_view": {
            'lung': 108,
            'renal': 100,
            'musculoskeletal': 78,
            'biliary': 67,
            'soft_tissue': 63,
            'ob_gyn': 57,
            'aorta': 52,
            'vascular': 52,
            'trauma': 45,
            'peds_musculoskeletal': 43,
            'ocular': 42,
            'peds_gastrointestinal': 41,
            'peds_lung': 34,
            'pediatric': 29,
            'gastrointestinal': 26,
            'peds_biliary': 13,
            'echocardiography': 4,
        },
    },
    "quality": {
        "name": "HocusPOCUS - Quality dataset",
        "description": "USEnhance data of paired images from high-end vs. POCUS ultrasound machines to test OODness due to quality difference",
        # TODO: Add Zenodo links after uploading it later
        "url": "",
        "md5": "",
        "filename": "",
        "license": "Unknown",
        "n_images": {
            "ood_train": 426,
            "ood_val": 520,
            "ood_test": 1154,
        },
        "n_images_by_view": {
            'thyroid': 582,
            'carotid': 572,
            'breast': 404,
            'liver': 298,
            'kidney': 244
        },
    },
    "noise": {
        "name": "HocusPOCUS - Noise dataset",
        "description": "Simulated POCUS images with controlled noise",
        # TODO: Add Zenodo links after uploading it later
        "url": "",
        "md5": "",
        "filename": "",
        "license": "CC BY",
        "n_images": {
            "ood_train": 480,
            "ood_val": 480,
            "ood_test": 960,
        },
        "n_images_by_view": {
            'noise-gradient': 1680,
            'noise-solid': 240,
        },
    },
}
