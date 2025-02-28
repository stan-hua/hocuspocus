"""
prep_data.py

Description: Used to prepare data 
"""

# Standard libraries
import json
import logging
import os
import random
import re
import sys
from glob import glob
from joblib import Parallel, delayed

# Non-standard libraries
import numpy as np
import pandas as pd
import shortuuid
import shutil
import torchvision
import ultraml
from fire import Fire
from sklearn.utils import shuffle
from tqdm import tqdm
from PIL import Image

# Custom libraries
from config import constants
from src.utils.data import utils as data_utils


################################################################################
#                                  Constants                                   #
################################################################################
# Configure logging
LOGGER = logging.getLogger(__name__)
LOGGER.setLevel(level=logging.DEBUG)
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)

# Flag to check if DICOM file exists before trying to read DICOM
FLAG_CHECK_FILE_EXISTS = False

# Flag to extract metadata from DICOM file
FLAG_EXTRACT_METADATA = False

# Random seed
SEED = 42


################################################################################
#                                Main Functions                                #
################################################################################
def process_knee_dataset(data_dir=None, seed=SEED, overwrite=False):
    """
    Process the Knee Ultrasound classification dataset from Harvard Dataverse.

    Parameters
    ----------
    data_dir : str
        Directory containing the downloaded dataset.
    seed : int, optional
        Random seed for reproducibility, by default SEED.
    overwrite : bool, optional
        If False, skip processing if the dataset already exists, by default False
    """
    dataset_name = "Knee"
    dataset_key = "adult_knee"

    # Set default directories
    data_dir = data_dir if data_dir else constants.DIR_DATA_MAP[dataset_key]
    img_save_dir = os.path.join(data_dir, "processed_images")
    metadata_subdir = constants.DIR_DATA_MAP["metadata"]

    # If overwriting, delete existing images
    if overwrite:
        cleanup_img_dir(img_save_dir)
    os.makedirs(img_save_dir, exist_ok=True)

    # Set seed for reproducibility
    random.seed(seed)

    # Load raw metadata and its category encodings
    raw_metadata_subdir = os.path.join(data_dir, "reference")
    df_metadata_raw = pd.read_csv(os.path.join(raw_metadata_subdir, "dataTable.SUBJECT.csv"))
    with open(os.path.join(raw_metadata_subdir, "dvDatasetMetadata.json"), "r") as handler:
        metadata_descriptors = json.load(handler)
        patient_metadata_encoding = metadata_descriptors["files"][0]["variables"]
        knee_metadata_encoding = metadata_descriptors["files"][1]["variables"]

    # Decode all categorical columns
    cols_to_decode = {
        "E03GENDER": "gender",
        "E03AGE": "age",
        "E03RADLPAKKL": "oa_severity_left",
        "E03RADRPAKKL": "oa_severity_right",
    }
    for col_metadata in patient_metadata_encoding:
        cat_col = col_metadata["name"]
        if cat_col not in cols_to_decode:
            continue
        # Getting mapping
        decode_map = col_metadata["value"]["category"]
        new_col = cols_to_decode[cat_col]
        df_metadata_raw[new_col] = df_metadata_raw[cat_col].map(lambda x: decode_map[str(x)])

    # Rename id column
    df_metadata_raw["patient_id"] = df_metadata_raw["E03SUBJECTID"]
    df_metadata_raw = df_metadata_raw[["patient_id", "age", "gender", "oa_severity_left", "oa_severity_right"]]

    # Get all existing images
    df_metadata_imgs = pd.DataFrame({
        "img_path": glob(os.path.join(data_dir, "image", "ultrasound", "*.png")),
    })
    df_metadata_imgs["filename"] = df_metadata_imgs["img_path"].map(os.path.basename)
    df_metadata_imgs["patient_id"] = df_metadata_imgs["filename"].map(
        lambda x: x.replace(".png", "").split("_")[0]
    )
    df_metadata_imgs["view"] = df_metadata_imgs["filename"].map(
        lambda x: x.replace(".png", "").split("_")[1]
    )
    # Join tables
    df_metadata_raw = df_metadata_imgs.merge(df_metadata_raw, on="patient_id", how="left")

    # Parse view / knee plane
    view_mapping = knee_metadata_encoding[1]["value"]["category"]
    df_metadata_raw["view"] = df_metadata_raw["view"].map(
        lambda x: view_mapping[str(x)]
    )

    # Extract side and osteoarthritis severity
    df_metadata_raw["side"] = df_metadata_raw["view"].map(
        lambda x: x.split(" ")[0].lower()
    )
    df_metadata_raw["oa_severity"] = df_metadata_raw.apply(
        lambda row: row[f"oa_severity_{row['side']}"],
        axis=1
    )

    # Get paths to all images
    orig_img_paths = df_metadata_raw["filename"].map(
        lambda x: os.path.join(data_dir, "image", "ultrasound", x)
    ).tolist()
    extra_metadata_cols = df_metadata_raw[["patient_id", "age", "gender", "view", "side", "oa_severity"]].to_dict(orient="list")

    # Create ID prefixes
    prefixes = df_metadata_raw.apply(
        lambda row: "-".join(map(str, [row["patient_id"], row["view"]])),
        axis=1,
    )

    # Save sampled images as PNG
    # NOTE: Infix function saves annotated organ specified in image filename
    df_metadata = re_anonymize_and_save_as_png(
        orig_img_paths, dataset_key, img_save_dir, metadata_subdir,
        prefixes=prefixes,
        overwrite=overwrite,
        **extra_metadata_cols
    )

    # Create label column
    df_metadata["label"] = df_metadata["view"]

    # Create train/val/test splits
    df_metadata = assign_train_val_test_splits(df_metadata, group_col="patient_id", label_col="label")
    df_metadata.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-metadata.csv"), index=False)

    # Remove images not in final metadata table
    remove_unlisted_images(img_save_dir, df_metadata["filename"].tolist())

    print(f"[{dataset_name}] Dataset creation started...DONE")


def process_fetal_dataset(data_dir=None, seed=SEED, overwrite=False):
    """
    Process the Fetal Planes Ultrasound dataset from Zenodo.

    Parameters
    ----------
    data_dir : str
        Directory containing the downloaded dataset.
    seed : int, optional
        Random seed for reproducibility, by default SEED.
    overwrite : bool, optional
        If True, overwrite existing files, by default False.
    """
    dataset_name = "Fetal - Planes"
    dataset_key = "fetal"

    # Set default directories
    data_dir = data_dir if data_dir else constants.DIR_DATA_MAP[dataset_key]
    img_save_dir = os.path.join(data_dir, "processed_images")
    metadata_subdir = constants.DIR_DATA_MAP["metadata"]

    # If overwriting, delete existing images
    if overwrite:
        cleanup_img_dir(img_save_dir)
    os.makedirs(img_save_dir, exist_ok=True)

    # Set seed for reproducibility
    random.seed(seed)

    # Load raw metadata
    df_metadata_raw = pd.read_csv(os.path.join(data_dir, "FETAL_PLANES_DB_data.csv"), sep=";")

    # Rename columns
    df_metadata_raw = df_metadata_raw.rename(
        columns={
            "Patient_num": "patient_id",
            "US_Machine": "machine",
            "Plane": "view",
            "Brain_plane": "sub_view",
            "Operator": "operator",
            "Image_name": "filename",
            "Train ": "Train",
        }
    )

    # Create split
    df_metadata_raw["split"] = df_metadata_raw["Train"].map(lambda x: "train" if x == 1 else "test")

    # Process view labels
    df_metadata_raw["view"] = df_metadata_raw["view"].map(
        lambda x: x.lower().replace(" ", "_").replace("other", "fetal_other")
    )
    df_metadata_raw["sub_view"] = df_metadata_raw["sub_view"].map(
        lambda x: x.lower().replace(" ", "_") if x != "Not A Brain" else None
    )
    df_metadata_raw["sub_view"] = "fetal_brain-" + df_metadata_raw["sub_view"]

    # Get paths to all images
    orig_img_paths = df_metadata_raw["filename"].map(
        lambda x: os.path.join(data_dir, "Images", x + ".png")
    ).tolist()

    # Get sequence number (per view)
    df_metadata_raw["seq_number"] = df_metadata_raw["filename"].map(
        lambda x: int(x.split("_of_")[0].split("_")[-1])
    )

    extra_metadata_cols = df_metadata_raw[["split", "patient_id", "view", "sub_view", "seq_number", "machine", "operator"]].to_dict(orient="list")

    # Create ID prefixes
    prefixes = df_metadata_raw.apply(
        lambda row: "-".join(map(str, [row["patient_id"], row["view"], row["seq_number"]])),
        axis=1,
    )

    # Save sampled images as PNG
    # NOTE: Infix function saves annotated organ specified in image filename
    df_metadata = re_anonymize_and_save_as_png(
        orig_img_paths, dataset_key, img_save_dir, metadata_subdir,
        prefixes=prefixes,
        overwrite=overwrite,
        **extra_metadata_cols
    )

    # Create label column
    df_metadata["label"] = df_metadata["view"].map(lambda x: x if x != "fetal_other" else None)

    # Create train/val/test splits
    df_metadata = assign_train_val_test_splits(
        df_metadata,
        group_col="patient_id",
        label_col="label",
        overwrite=False,
    )
    df_metadata.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-metadata.csv"), index=False)

    # Remove images not in final metadata table
    remove_unlisted_images(img_save_dir, df_metadata["filename"].tolist())

    print(f"[{dataset_name}] Dataset creation started...DONE")


def process_fetal_africa_dataset(data_dir=None, seed=SEED, overwrite=False):
    """
    Process the Africa Fetal Planes Ultrasound dataset from Zenodo.

    Parameters
    ----------
    data_dir : str
        Directory containing the downloaded dataset.
    seed : int, optional
        Random seed for reproducibility, by default SEED.
    overwrite : bool, optional
        If True, overwrite existing files, by default False.
    """
    dataset_name = "Fetal - Planes (Africa)"
    dataset_key = "fetal_africa"

    # Set default directories
    data_dir = data_dir if data_dir else constants.DIR_DATA_MAP[dataset_key]
    img_save_dir = os.path.join(data_dir, "processed_images")
    metadata_subdir = constants.DIR_DATA_MAP["metadata"]

    # If overwriting, delete existing images
    if overwrite:
        cleanup_img_dir(img_save_dir)
    os.makedirs(img_save_dir, exist_ok=True)

    # Set seed for reproducibility
    random.seed(seed)

    # Load raw metadata
    df_metadata_raw = pd.read_csv(os.path.join(data_dir, "images", "African_planes_database.csv"))

    # Rename columns
    df_metadata_raw = df_metadata_raw.rename(
        columns={
            "Patient_num": "patient_id",
            "Plane": "view",
            "Center": "country",
            "Filename": "filename",
        }
    )

    # Process view labels
    df_metadata_raw["view"] = df_metadata_raw["view"].map(
        lambda x: x.lower().replace(" ", "_").replace("other", "fetal_other")
    )
    # Get paths to all images
    orig_img_paths = df_metadata_raw.apply(
        lambda row: os.path.join(data_dir, "images", row["country"], row["filename"] + ".png"),
        axis=1
    ).tolist()

    # Create new patient ID from patient ID number and the country
    df_metadata_raw["patient_id"] = df_metadata_raw["patient_id"].astype(str) + "_" + df_metadata_raw["country"].astype(str)

    # Get metadata to save
    extra_metadata_cols = df_metadata_raw[["patient_id", "view", "country"]].to_dict(orient="list")

    # Create ID prefixes
    prefixes = df_metadata_raw.apply(
        lambda row: "-".join(map(str, [row["patient_id"], row["view"]])),
        axis=1,
    )

    # Save sampled images as PNG
    # NOTE: Infix function saves annotated organ specified in image filename
    df_metadata = re_anonymize_and_save_as_png(
        orig_img_paths, dataset_key, img_save_dir, metadata_subdir,
        prefixes=prefixes,
        overwrite=overwrite,
        **extra_metadata_cols
    )

    # Create label column
    df_metadata["label"] = df_metadata["view"].map(lambda x: x if x != "fetal_other" else None)

    # All images are used for testing
    df_metadata["split"] = "test"
    df_metadata.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-metadata.csv"), index=False)

    # Remove images not in final metadata table
    remove_unlisted_images(img_save_dir, df_metadata["filename"].tolist())

    print(f"[{dataset_name}] Dataset creation started...DONE")


def process_fetal_sinai_dataset(data_dir=None, seed=SEED, overwrite=False):
    """
    Process the (private) Mount Sinai Fetal Planes Ultrasound dataset.

    Parameters
    ----------
    data_dir : str
        Directory containing the downloaded dataset.
    seed : int, optional
        Random seed for reproducibility, by default SEED.
    overwrite : bool, optional
        If True, overwrite existing files, by default False.
    """
    dataset_name = "Fetal - Planes (Mount Sinai)"
    dataset_key = "fetal_sinai"

    # Set default directories
    data_dir = data_dir if data_dir else constants.DIR_DATA_MAP[dataset_key]
    raw_data_dir = os.path.join(data_dir, "raw")
    img_save_dir = os.path.join(data_dir, "processed_images")
    metadata_subdir = constants.DIR_DATA_MAP["metadata"]

    # If overwriting, delete existing images
    if overwrite:
        cleanup_img_dir(img_save_dir)
    os.makedirs(img_save_dir, exist_ok=True)

    # Set seed for reproducibility
    random.seed(seed)

    # Load patient metadata
    df_patients = load_metadata_fetal_sinai(raw_data_dir)

    # Raise error, if there are any duplicates
    if not (df_patients["patient_id"].value_counts() == 1).all():
        counts = df_patients["patient_id"].value_counts()
        dup_patient_ids = sorted(counts[counts > 1].index.tolist())
        LOGGER.warning(
            "Multiple conflicting metadata exist for 1+ patients! Dropping..."
            f"\b\tPatient IDs: {dup_patient_ids}"
        )
        df_patients = df_patients.drop_duplicates(subset="patient_id", keep=False)

    # Mapping of views
    view_mapping = {
        1: "fetal_brain",
        2: "fetal_crown_rump",
        3: "fetal_crown",
        4: "fetal_face",
        5: "fetal_thorax",
        6: "fetal_abdomen",
        7: "fetal_rump",
    }

    # Get all images
    img_paths = glob(os.path.join(raw_data_dir, "cleaned_and_cropped", "*", "*.*"))
    img_paths += glob(os.path.join(raw_data_dir, "cleaned_and_cropped_test", "*", "*.*"))
    # Filter out crops and segmentations
    regex_str = r"(\d+)\.(\d+)(\(\d+\))?(\_cropped)?\.(jpg|jpeg|tif|tiff|png|bmp|)$"

    # Get metadata for each row
    accum_data = []
    for img_path in img_paths:
        match_obj = re.match(regex_str, os.path.basename(img_path).lower())
        if match_obj is None:
            continue
        curr_data = {}
        curr_data["path"] = img_path
        curr_data["patient_id"] = match_obj.group(1)
        curr_data["view_idx"]  = int(match_obj.group(2))
        curr_data["view"] = view_mapping[curr_data["view_idx"]]
        curr_data["seq_number"] = int((match_obj.group(3) or "0").replace("(", "").replace(")", ""))
        curr_data["is_cropped"] = match_obj.group(4) is not None
        accum_data.append(curr_data)

    # NOTE: Later when evaluating, need to filter for cropped vs. non-cropped
    # Join with patient labels
    df_images = pd.DataFrame(accum_data)
    df_metadata_raw = df_images.merge(df_patients, how="left", on="patient_id")
    keep_cols = [
        'patient_id', "seq_number", "is_cropped",
        'view', 'view_idx', 'thick_nt', 'nt_quality',
        'abnormal_it', 'it_quality', 'has_anencephaly', 'head_quality',
        'gestational_age_days', 'maternal_bmi', 'maternal_age_years', 'gravida',
        'parity', 'cosanguinity'
    ]

    # Get paths to all images
    orig_img_paths = df_metadata_raw["path"].tolist()

    # Get metadata to save
    extra_metadata_cols = df_metadata_raw[keep_cols].to_dict(orient="list")

    # Create ID prefixes
    prefixes = df_metadata_raw.apply(
        lambda row: "-".join(map(str, [row["patient_id"], row["view"], row["seq_number"]])),
        axis=1,
    )

    # Save sampled images as PNG
    # NOTE: Infix function saves annotated organ specified in image filename
    df_metadata = re_anonymize_and_save_as_png(
        orig_img_paths, dataset_key, img_save_dir, metadata_subdir,
        prefixes=prefixes,
        overwrite=overwrite,
        **extra_metadata_cols
    )

    # Create label column
    df_metadata["label"] = df_metadata["view"].map(lambda x: x if x != "fetal_other" else None)

    # All images are used for testing
    df_metadata["split"] = "test"
    df_metadata.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-metadata.csv"), index=False)

    # Remove images not in final metadata table
    remove_unlisted_images(img_save_dir, df_metadata["filename"].tolist())

    print(f"[{dataset_name}] Dataset creation started...DONE")


def process_peds_renal_sickkids_dataset(data_dir=None, seed=SEED, overwrite=False):
    """
    Process the Peds SickKids Kidney dataset.

    Parameters
    ----------
    data_dir : str
        Directory containing the downloaded dataset.
    seed : int, optional
        Random seed for reproducibility, by default SEED.
    overwrite : bool, optional
        If True, overwrite existing files, by default False.
    """
    dataset_name = "Peds - Renal (SickKids)"
    dataset_key = "peds_renal_sickkids"

    # Set default directories
    data_dir = data_dir if data_dir else constants.DIR_DATA_MAP[dataset_key]
    img_save_dir = os.path.join(data_dir, "processed_images")
    metadata_subdir = constants.DIR_DATA_MAP["metadata"]

    # If overwriting, delete existing images
    if overwrite:
        cleanup_img_dir(img_save_dir)
    os.makedirs(img_save_dir, exist_ok=True)

    # Set seed for reproducibility
    random.seed(seed)

    # Load raw metadata
    df_metadata_raw = pd.read_csv(os.path.join(data_dir, "peds_renal_sickkids-metadata.csv"))

    # Get paths to all images
    orig_img_paths = df_metadata_raw["dir_name"] + df_metadata_raw["filename"]

    # Store old ID
    keep_cols = ["split", "video_id", "patient_id", "visit", "seq_number", "view", "label", "machine", "hn", "surgery"]
    extra_metadata_cols = df_metadata_raw[keep_cols].to_dict(orient="list")

    # Create ID prefixes
    prefixes = df_metadata_raw.apply(
        lambda row: "-".join(map(str, [row["patient_id"], row["view"], row["seq_number"]])),
        axis=1,
    )

    # Save sampled images as PNG
    # NOTE: Infix function saves annotated organ specified in image filename
    df_metadata = re_anonymize_and_save_as_png(
        orig_img_paths, dataset_key, img_save_dir, metadata_subdir,
        prefixes=prefixes,
        overwrite=overwrite,
        **extra_metadata_cols
    )
    df_metadata.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-metadata.csv"), index=False)

    # Remove images not in final metadata table
    remove_unlisted_images(img_save_dir, df_metadata["filename"].tolist())

    print(f"[{dataset_name}] Dataset creation started...DONE")


def process_peds_renal_stanford_dataset(data_dir=None, seed=SEED, overwrite=False):
    """
    Process the Peds Stanford Kidney dataset.

    Parameters
    ----------
    data_dir : str
        Directory containing the downloaded dataset.
    seed : int, optional
        Random seed for reproducibility, by default SEED.
    overwrite : bool, optional
        If True, overwrite existing files, by default False.
    """
    dataset_name = "Peds - Renal (Stanford)"
    dataset_key = "peds_renal_stanford"

    # Set default directories
    data_dir = data_dir if data_dir else constants.DIR_DATA_MAP[dataset_key]
    img_save_dir = os.path.join(data_dir, "processed_images")
    metadata_subdir = constants.DIR_DATA_MAP["metadata"]

    # If overwriting, delete existing images
    if overwrite:
        cleanup_img_dir(img_save_dir)
    os.makedirs(img_save_dir, exist_ok=True)

    # Set seed for reproducibility
    random.seed(seed)

    # Load raw metadata
    df_metadata_raw = pd.read_csv(os.path.join(data_dir, "peds_renal_stanford-metadata.csv"))

    # Get paths to all images
    orig_img_paths = df_metadata_raw["dir_name"] + df_metadata_raw["filename"]

    # Store old ID
    keep_cols = ["split", "video_id", "patient_id", "visit", "seq_number", "view", "label", "hn", "surgery"]
    extra_metadata_cols = df_metadata_raw[keep_cols].to_dict(orient="list")

    # Create ID prefixes
    prefixes = df_metadata_raw.apply(
        lambda row: "-".join(map(str, [row["patient_id"], row["view"], row["seq_number"]])),
        axis=1,
    )

    # Save sampled images as PNG
    # NOTE: Infix function saves annotated organ specified in image filename
    df_metadata = re_anonymize_and_save_as_png(
        orig_img_paths, dataset_key, img_save_dir, metadata_subdir,
        prefixes=prefixes,
        overwrite=overwrite,
        **extra_metadata_cols
    )
    df_metadata.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-metadata.csv"), index=False)

    # Remove images not in final metadata table
    remove_unlisted_images(img_save_dir, df_metadata["filename"].tolist())

    print(f"[{dataset_name}] Dataset creation started...DONE")


################################################################################
#                               Helper Functions                               # 
################################################################################
def re_anonymize_and_save_as_png(
        img_paths, dataset_key, img_subdir, metadata_subdir,
        prefixes=None,
        overwrite=False,
        **extra_metadata_cols,
    ):
    """
    Re-anonymize image paths and save images as PNG format with new unique identifiers.

    Parameters
    ----------
    img_paths : list of str
        List of file paths to the original images.
    dataset_key : str
        Unique key for the dataset used as prefix for new image identifiers.
    img_subdir : str
        Directory to save the new PNG images.
    metadata_subdir : str
        Directory to save metadata files containing path mappings and identifiers.
    prefixes : list of str, optional
        List of prefixes to use for each file instead of the dataset key, by default None
    overwrite : bool, optional
        If True, existing files with the same name will be overwritten, by default False.
    extra_metadata_cols : Keyword arguments
        Each keyword argument is a list of metadata corresponding to each image
        path that can be saved additionally, even after anonymizing

    Side Effects
    ------------
    - Saves the images in the specified subdirectory in PNG format.
    - Generates and saves two CSV metadata files:
        1. Mapping of old image paths to new paths.
        2. Mapping of new identifiers to new image paths.

    Returns
    -------
    pd.DataFrame
        Contains created metadata file with new IDs and paths
    """
    # Get existing filenames
    exist_files = os.listdir(img_subdir)

    def process_image(idx):
        """
        Process each image in `img_paths`
        """
        old_img_path = img_paths[idx]

        # Create ID
        curr_id = f"{dataset_key}-{shortuuid.uuid()}"
        # 1. Filename prefix provided
        if prefixes is not None:
            curr_id = f"{prefixes[idx]}-{shortuuid.uuid()}"

            # If not overwrite and file potentially exists, check
            if exist_files and not overwrite:
                matching_fnames = [f for f in exist_files if f.startswith(prefixes[idx] + "-")]
                if matching_fnames:
                    assert len(matching_fnames) == 1, f"Unexpected! More than 1 prefix matches \n\tMatches: " + '\n\t'.join(matching_fnames)
                    exist_files.remove(matching_fnames[0])
                    curr_id = matching_fnames[0].split(".png")[0]

        # Create new path and store old path
        dst_path = os.path.join(img_subdir, f"{curr_id}.png")
        ret = {
            "old_path": old_img_path,
            "new_path": dst_path,
            "id": curr_id
        }

        # Process image if it doesn't exist or overwriting
        if not os.path.exists(dst_path) or overwrite:
            load_and_process_image(old_img_path, save_path=dst_path)
        return ret

    # Process images in parallel
    ordered_results = Parallel(n_jobs=-1)(
        delayed(process_image)(idx)
        for idx in range(len(img_paths))
    )
    map_path = {"old_path": [], "new_path": []}
    new_ids = []
    for curr_ret in ordered_results:
        map_path["old_path"].append(curr_ret["old_path"])
        map_path["new_path"].append(curr_ret["new_path"])
        new_ids.append(curr_ret["id"])

    # Ensure IDs are unique
    assert len(new_ids) == len(set(new_ids)), "ShortUUIDs are not unique! Need to fix this manually!"

    # Remove base directory from paths
    for key, paths in map_path.items():
        map_path[key] = [remove_home_dir(path) for path in paths]

    # Store mapping of old path to new filename
    df_old_to_new = pd.DataFrame(map_path)
    df_old_to_new.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-old_file_mapping.csv"), index=False)

    # Extract directory name and filename
    dir_names = [os.path.dirname(f) for f in map_path["new_path"]]
    file_names = [os.path.basename(f) for f in map_path["new_path"]]

    # Store mapping of UUID to new path
    df_metadata = pd.DataFrame({
        "id": new_ids,
        "path": map_path["new_path"],
        "dir_name": dir_names,
        "filename": file_names,
        **extra_metadata_cols,
    })
    df_metadata.to_csv(os.path.join(metadata_subdir, f"{dataset_key}-metadata.csv"), index=False)

    return df_metadata


def load_and_process_image(img_path, save_path=None, remove_background=True, resize_shape=None, **kwargs):
    """
    Loads any image and normalizes between [0, 255].

    Parameters
    ----------
    img_path : str
        Path to the image file
    save_path : str, optional
        If provided, save processed image to file
    remove_background : bool, optional
        If True, remove background, by default True
    resize_shape : tuple, optional
        If provided, resize image to this shape before saving
    **kwargs : Any
        Keyword arguments to pass into `normalize`

    Returns
    -------
    PIL.Image
        Processed PIL Image normalized between 0 and 255
    """
    # Ignore, if already exists
    if save_path and os.path.exists(save_path):
        # Attempt to read image
        try:
            torchvision.io.read_image(save_path, mode="RGB")
            return
        except:
            LOGGER.info(f"[Processing Image] Image exists, but failed to load! File: {save_path}")

    # Open JPEG and store at destination as PNG
    img = Image.open(img_path)
    if img.mode == "RGBA":
        img = img.convert("RGB")

    img_arr = np.array(img)

    # Get max pixel value
    max_val = 255
    if img_arr.max() <= 1:
        max_val = 1
    elif img_arr.max() <= 255:
        max_val = 255
    elif img_arr.max() <= 65535:
        max_val = 65535

    # Normalize
    img_arr = (255 * (img_arr / max_val)).astype(np.uint8)

    # Remove background
    if remove_background:
        img_arr, _ = ultraml.extract_ultrasound_image_foreground(img_arr)

    # Convert image to int8
    img_arr = img_arr.astype(np.uint8)
    img = Image.fromarray(img_arr)

    # Resize, if specified
    if resize_shape:
        img = img.resize(resize_shape, Image.LANCZOS)

    # Save image, if specified
    if save_path is not None:
        img.save(save_path)

    return img


def remove_home_dir(path):
    """
    Remove home directory from path

    Parameters
    ----------
    path : str
        Arbitrary path

    Returns
    -------
    str
        Path without home directory
    """
    return path.replace("~/", "").replace(f"{constants.DIR_DATA}/", "")


def cleanup_img_dir(img_dir):
    """
    Remove all images in the specified directory if it is empty.

    Parameters
    ----------
    img_dir : str
        Path to the directory containing images to be removed.
    """
    if not os.path.exists(img_dir) or not os.listdir(img_dir):
        return
    print(f"Removing images processed from earlier run...")
    # Ensure using absolute path
    img_dir = os.path.realpath(img_dir)
    shutil.rmtree(img_dir)
    print(f"Removing images processed from earlier run...DONE")


def remove_unlisted_images(dirname, fnames):
    """
    Remove unlisted files from directory

    Parameters
    ----------
    dirname : str
        Name of directory
    fnames : list of str
        List of filenames
    """
    unlisted_fnames = list(set(os.listdir(dirname)) - set(fnames))
    for fname in unlisted_fnames:
        os.remove(os.path.join(dirname, fname))


################################################################################
#                                Data Splitting                                #
################################################################################
def assign_train_val_test_splits(
        df_metadata,
        group_col="video_id",
        label_col="label",
        test_split=0.25,
        val_split=0.25,
        overwrite=True,
    ):
    """
    Assigns splits for the dataset into training, validation, and test sets.

    Parameters
    ----------
    df_metadata : pd.DataFrame
        The metadata dataframe containing information about the dataset,
        including a 'video_id' column for identification.
    group_col : str, optional
        Name of column to identify a group of images to keep together, by default
        "video_id"
    label_col : str, optional
        Name of column containing labels, by default "label"
    test_split : float, optional
        The proportion of the dataset to be used for the test set, by default 0.5.
    val_split : float, optional
        The proportion of the remaining data (after test set) to be used for the
        validation set, by default 0.25.
    overwrite : bool, optional
        If True, overwrite existing validation/test splits.

    Returns
    -------
    pd.DataFrame
        The updated metadata dataframe with an assigned 'split' column
        indicating the split type ('train', 'val', or 'test') for each entry.
    """
    print(f"[Dataset] Assigning splits (Val: {val_split}, Test: {test_split})...")

    # If label doesn't exist, add temporarily
    remove_label_col = False
    if label_col not in df_metadata.columns:
        df_metadata[label_col] = -1
        remove_label_col = True

    # Split data
    # Set aside data for evaluation
    df_metadata = assign_split_table(
        df_metadata, other_split="test", train_split=(1-test_split),
        id_col=group_col, label_col=label_col,
        overwrite=overwrite,
    )
    test_mask = df_metadata["split"] == "test"
    df_test, df_train_val = df_metadata[test_mask], df_metadata[~test_mask]

    # Compute training split from remaining percent
    true_test_split = test_mask.mean()
    train_split = (1-true_test_split-val_split) / (1-true_test_split)

    # Set aside data for validation and for training
    df_train_val = assign_split_table(
        df_train_val, other_split="val", train_split=train_split,
        id_col=group_col, label_col=label_col,
        overwrite=overwrite,
    )
    val_mask = df_train_val["split"] == "val"
    df_val, df_train = df_train_val[val_mask].copy(), df_train_val[~val_mask].copy()

    # Rename training split to "train"
    df_train["split"] = "train"

    # Concatenate dataframes
    df_metadata = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # Remove temporary label column
    if remove_label_col:
        df_metadata.drop(columns=[label_col], inplace=True)

    return df_metadata


def assign_split_table(df_metadata,
                       other_split="test",
                       id_col="id",
                       label_col="label",
                       overwrite=False,
                       **split_kwargs):
    """
    Split table into train and test, and add "split" column to specify which
    split.

    Note
    ----
    If image has no label, it's not part of any split.

    Parameters
    ----------
    df_metadata : pd.DataFrame
        Each row represents an US image at least a patient ID and label
    other_split : str, optional
        Name of other split. For example, ("val", "test"), by default "test"
    id_col : str, optional
        Column name for patient/video ID to split on
    label_col : str, optional
        Name of column in df_metadata that contains labels
    overwrite : bool, optional
        If val/test splits already exists, then don't overwrite
    **split_kwargs : Any
        Keyword arguments to pass into `split_by_ids`

    Returns
    -------
    pd.DataFrame
        Metadata table
    """
    # Reset index
    df_metadata = df_metadata.reset_index(drop=True)

    # If split already exists, then don't overwrite and return early
    if (not overwrite and "split" in df_metadata.columns.tolist()
            and other_split in df_metadata["split"].unique().tolist()):
        LOGGER.info(f"Split `{other_split}` already exists! Not overwriting...")
        return df_metadata

    # Add column for split
    if "split" in df_metadata.columns:
        LOGGER.warning(f"Overwriting existing data splits for (train/{other_split})!")
    df_metadata["split"] = None

    # Split into tables with labels and without
    df_labeled = df_metadata[~df_metadata[label_col].isna()].reset_index(drop=True)
    df_unlabeled = df_metadata[df_metadata[label_col].isna()].reset_index(drop=True)

    # If specified, only modify val/test if there are none that exist
    # Split labeled data into train and test
    patient_ids = df_labeled[id_col].tolist()
    train_idx, test_idx = split_by_ids(patient_ids, **split_kwargs)
    df_labeled.loc[train_idx, "split"] = "train"
    df_labeled.loc[test_idx, "split"] = other_split

    # Recombine data
    df_metadata = pd.concat([df_labeled, df_unlabeled], ignore_index=True)

    return df_metadata


def split_by_ids(patient_ids, train_split=0.8,
                 force_train_ids=None,
                 seed=constants.SEED):
    """
    Splits list of patient IDs into training and val/test set.

    Note
    ----
    Split may not be exactly equal to desired train_split due to imbalance of
    patients.

    Parameters
    ----------
    patient_ids : np.array or array-like
        List of patient IDs (IDs can repeat).
    train_split : float, optional
        Proportion of total data to leave for training, by default 0.8
    force_train_ids : list, optional
        List of patient IDs to force into the training set
    seed : int, optional
        If provided, sets random seed to value, by default constants.SEED

    Returns
    -------
    tuple of (np.array, np.array)
        Contains (train_indices, val_indices), which are arrays of indices into
        patient_ids to specify which are used for training or validation/test.
    """
    # Get expected # of items in training set
    n = len(patient_ids)
    n_train = int(n * train_split)

    # Add soft lower/upper bounds (5%) to expected number. 
    # NOTE: Assume it won't become negative
    n_train_min = int(n_train - (n * 0.05))
    n_train_max = int(n_train + (n * 0.05))

    # Create mapping of patient ID to number of occurrences
    id_to_len = {}
    for _id in patient_ids:
        if _id not in id_to_len:
            id_to_len[_id] = 0
        id_to_len[_id] += 1

    # Shuffle unique patient IDs
    unique_ids = list(id_to_len.keys())
    shuffled_unique_ids = shuffle(unique_ids, random_state=seed)

    # Randomly choose patients to add to training set until full
    train_ids = set()
    n_train_curr = 0

    # If provided, strictly move patients into training set
    if force_train_ids:
        for forced_id in force_train_ids:
            if forced_id in id_to_len:
                train_ids.add(forced_id)
                n_train_curr += 1
                shuffled_unique_ids.remove(forced_id)

    for _id in shuffled_unique_ids:
        # Add patient if number of training samples doesn't exceed upper bound
        if n_train_curr + id_to_len[_id] <= n_train_max:
            train_ids.add(_id)
            n_train_curr += id_to_len[_id]

        # Stop when there is roughly enough in the training set
        if n_train_curr >= n_train_min:
            break

    # Create indices
    train_idx = []
    val_idx = []
    for idx, _id in enumerate(patient_ids):
        if _id in train_ids:
            train_idx.append(idx)
        else:
            val_idx.append(idx)

    # Convert to arrays
    train_idx = np.array(train_idx)
    val_idx = np.array(val_idx)

    return train_idx, val_idx


################################################################################
#                      Dataset-Specific Helper Functions                       #
################################################################################
def load_metadata_fetal_sinai(data_dir=None):
    """
    Loads metadata for the Fetal-Sinai dataset.

    Parameters
    ----------
    data_dir : str, optional
        Directory containing the downloaded dataset. If not provided, the
        default directory in `constants.DIR_DATA_MAP` is used.

    Returns
    -------
    pd.DataFrame
        Contains all the metadata for the Fetal-Sinai dataset.
    """
    data_dir = data_dir if data_dir else os.path.join(constants.DIR_DATA_MAP["fetal_sinai"], "raw")

    # Column name for having thick NT
    NT_COL = "thick_nt"
    # Column name for having abnormal IT
    IT_COL = "abnormal_it"
    # Column name for having anencephaly
    AN_COL = "has_anencephaly"

    ############################################################################
    #                          1. Original Images                              #
    ############################################################################
    # Read excel files
    df_nt = pd.read_excel(os.path.join(data_dir, "AI  image 3 review final.xlsx"))
    df_it = pd.read_excel(os.path.join(data_dir, "AI  image 3 - IT .xlsx"))
    df_an = pd.read_excel(os.path.join(data_dir, "AI  image 3 - Head.xlsx"))
    df_nt = df_nt.set_index("Number")
    df_it = df_it.set_index("Number")
    df_an = df_an.set_index("Number")

    # Extract anomalies
    df_nt[NT_COL] = df_nt["Finding"].map(lambda x: ("thick nt" in x.lower().strip() or "thicknt" in x.lower().strip()) if isinstance(x, str) else False)
    df_it[IT_COL] = df_it["Finding"].map(lambda x: "abnormal it" in x.lower().strip() if isinstance(x, str) else False)
    df_an[AN_COL] = df_an["Finding"].map(lambda x: "anencephaly" in x.lower().strip() if isinstance(x, str) else False)

    # Extract quality
    df_nt["nt_quality"] = df_nt["Quality"]
    df_it["it_quality"] = df_it["Quality "]
    df_an["head_quality"] = df_an["Quality "]

    # Filter tables
    df_nt = df_nt[[NT_COL, "nt_quality"]]
    df_it = df_it[[IT_COL, "it_quality"]]
    df_an = df_an[[AN_COL, "head_quality"]]

    # Join tables
    df_original = df_nt.join(df_it, how="outer")
    df_original = df_original.join(df_an, how="outer")

    # Fill missing values, assuming missing annotations means normal
    df_original = df_original.fillna(False)

    # Reset index
    df_original = df_original.reset_index()
    df_original = df_original.rename(columns={"Number": "patient_id"})

    ############################################################################
    #                         2. Additional Images                             #
    ############################################################################
    # Additional images
    df_additional = pd.read_excel(os.path.join(data_dir, "Added images", "NT IT HEAD quality certainty.xlsx"))
    df_additional = df_additional.set_index("Case")
    finding_col = "Pathology "

    # Extract if thick NT or not
    df_additional[NT_COL] = df_additional[finding_col].map(lambda x: ("thick nt" in x.lower().strip() or "thicknt" in x.lower().strip()) if isinstance(x, str) else False)

    # Extract if abnormal IT
    regex_str = r"(dandy)|(prominent it)|(no it)|(absent it)|(abnormal it)|(thick it)"
    df_additional[IT_COL] = df_additional[finding_col].map(lambda x: True if re.search(regex_str, x.lower()) else False)

    # Extract if anencephaly
    regex_str = r"(anencephaly)|(acrania)"
    df_additional[AN_COL] = df_additional[finding_col].map(lambda x: True if re.search(regex_str, x.lower()) else False)

    # Extract quality
    df_additional = df_additional.rename(columns={
        "Quality NT": "nt_quality",
        "Quality IT": "it_quality",
        "Quality Headseg ": "head_quality",
    })

    # Filter tables
    cols = [
        NT_COL, IT_COL, AN_COL,
        "nt_quality", "it_quality", "head_quality",
    ]
    df_additional = df_additional[cols]

    # Fill missing values, assuming missing annotations means normal
    df_additional = df_additional.fillna(False)

    # Reset index
    df_additional = df_additional.reset_index()
    df_additional = df_additional.rename(columns={"Case": "patient_id"})

    # Combine tables
    df_labels = pd.concat([df_original, df_additional], ignore_index=True)
    df_labels["patient_id"] = df_labels["patient_id"].astype(str).map(lambda x: x.split(".0")[0])

    ############################################################################
    #                          Load Demographics                               #
    ############################################################################
    df_demographics = pd.read_excel(os.path.join(data_dir, "DataDemographics_20230409.xlsx"))
    df_demographics.rename(
        columns={
            "Pt_id": "patient_id",
            "Gestational age (days)": "gestational_age_days",
            "Maternal BMI": "maternal_bmi",
            "Maternal age (years)": "maternal_age_years",
            "Gravida": "gravida",
            "Parity": "parity",
            "Cosanguinity": "cosanguinity",
        },
        inplace=True,
    )
    df_demographics["patient_id"] = df_demographics["patient_id"].astype(str).map(lambda x: x.split(".0")[0])

    # Combine all metadata for each patient
    df_patients = pd.merge(df_labels, df_demographics, how="left", on="patient_id")
    return df_patients


################################################################################
#                                User Interface                                #
################################################################################
if __name__ == "__main__":
    # Set up interface
    Fire()
