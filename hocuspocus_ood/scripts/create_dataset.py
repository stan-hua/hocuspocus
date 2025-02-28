"""
prep_ood_us_dataset.py

Description: Script to prepare image and metadata for OOD-US dataset

Note
----
The following datasets are used to create the "POCUS Out-Of-View Dataset"
1. [POCUS Atlas](https://www.thepocusatlas.com/) (1.7K videos)
    - CC BY-NC 4.0 - needs attribution and cannot be used for commercial purposes
    - NOTE: OOD between adult vs. pediatric data
2. [USEnhance dataset - Thyroid / Carotid Artery / Breast / Liver / Kidney](https://ultrasoundenhance2023.grand-challenge.org/ultrasoundenhance2023/) (_ images, _ patients)
    - Unknown license, made publicly available
    - NOTE: OOD between high vs. low quality ultrasound machines
3. Simulated Ultrasound Noise Dataset
    - NOTE: Simulate by generating artificial speckle noise and applying different cone/rectangle masks in the center
    - NOTE: Can insert background information from images
"""

# Standard libraries
import logging
import os
import random
import shutil
from itertools import product
from glob import glob

# Non-standard libraries
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import ultraml
from bs4 import BeautifulSoup
from fire import Fire
from skimage.draw import ellipse
from sklearn.utils import shuffle
from tqdm import tqdm

# Custom libraries
import constants
from hocuspocus_ood.utils import download_utils


################################################################################
#                                  Constants                                   #
################################################################################
LOGGER = logging.getLogger(__name__)


################################################################################
#                               Downloading Data                               #
################################################################################
def download_pocus_atlas(save_dir=None):
    """
    Download GIFs from the POCUS Atlas (https://www.thepocusatlas.com/)

    The website is scraped and GIFs are downloaded from all sections, with their
    associated text stored in a metadata CSV file.

    Parameters
    ----------
    save_dir : str, optional
        Path to directory to save images
    """
    # Create save directory for POCUS atlas
    save_dir = save_dir if save_dir else constants.DATASET_TO_DIR["raw"]["hp_atlas"]

    # List of website paths to visit
    base_url = "https://www.thepocusatlas.com/"
    view_to_sub_url = {
        # Adult Data
        "aorta": "aorta",
        "biliary": "hepatobiliary",
        "echocardiography": "echocardiography",
        "gastrointestinal": "gastrointestinal",
        "musculoskeletal": "softtissue-msk",
        "ob_gyn": "obgyn",
        "ocular": "ocular",
        "lung": "lung",
        "renal": "renal",
        "soft_tissue": "softtissuemsk",
        "trauma": "trauma",
        "vascular": "dvt",

        # Pediatric Data
        "pediatric": "pediatrics-1",
        "peds_biliary": "pedsbiliary",
        "peds_gastrointestinal": "pedsgastrointestinal",
        "peds_musculoskeletal": "pedsmsk",
        "peds_lung": "pedslung",
    }

    # For each area, visit the website and download the GIFs
    # NOTE: Store case text associated with each GIF for later reference
    # NOTE: Also create a new ID for each image
    accum_data = {
        "view": [],
        "description": [],
        "src_url": [],
    }
    print("[POCUS Atlas] Finding GIFs to download...")
    for view, sub_path in view_to_sub_url.items():
        print(f"[POCUS Atlas] Finding GIFs for {view}...")
        # Create new URL
        curr_url = f"{base_url}{sub_path}"
        # Load website
        response = requests.get(curr_url)
        soup = BeautifulSoup(response.content, 'html.parser')
        # Get all GIFs on website
        gifs = soup.find_all('img', {'data-src': lambda x: x and x.endswith('.gif')})

        # Store metadata associated with GIF
        for gif in gifs:
            accum_data["view"].append(view)
            accum_data["description"].append(gif["alt"])
            accum_data["src_url"].append(gif["data-src"])
        print(f"[POCUS Atlas] Finding GIFs for {view}...DONE")
    print(f"[POCUS Atlas] Number of GIFs found: {len(accum_data['src_url'])}")

    # Deduplicate found URLs
    df_metadata = pd.DataFrame(accum_data)
    df_metadata = df_metadata.groupby("src_url").apply(
        pocus_filter_duplicate_views
    ).reset_index(drop=True)
    print(f"[POCUS Atlas] Number of deduplicated GIFs: {len(df_metadata)}")

    # Create new IDs for each image in each view
    df_metadata["video_id"] = df_metadata.groupby("view").apply(
        lambda x: pd.Series(range(len(x)), index=x.index).map(
            lambda y: f"{x['view'].iloc[0]}-{y}")
    ).reset_index(level="view", drop=True).sort_index()

    # Create local save path
    df_metadata["local_save_path"] = df_metadata.apply(
        lambda row: os.path.join(save_dir, row["view"], f"{row['video_id']}.gif"),
        axis=1
    )

    # Download the GIFs in parallel
    print(f"[POCUS Atlas] Downloading GIFs in Parallel...")
    src_urls = df_metadata["src_url"].tolist()
    local_save_paths = df_metadata["local_save_path"].tolist()
    download_utils.download_from_url_parallel(src_urls, local_save_paths, save_dir=".")
    print(f"[POCUS Atlas] Downloading GIFs in Parallel...DONE")

    # Remove images, which weren't downloaded properly
    exists_mask = df_metadata["local_save_path"].map(os.path.exists)
    print(f"[POCUS Atlas] Number of downloaded GIFs: {exists_mask.sum()} / {len(exists_mask)}")
    df_metadata = df_metadata[exists_mask]

    # Save metadata
    orig_metadata_path = os.path.join(save_dir, "metadata.csv")

    # Remove data directory from path
    df_metadata["local_save_path"] = df_metadata["local_save_path"].map(remove_home_dir)
    df_metadata.to_csv(orig_metadata_path, index=False)


def pocus_filter_duplicate_views(df):
    """
    If a POCUS atlas video appears in multiple collections, select only one
    collection / view to be part of.

    Note
    ----
    Prioritize in the following order:
    1. "peds_" if 1+ views is in the "peds" view-specific collection
    2. "pediatric" if other views are adult views
    3. Otherwise, remaining are assumed to be among adult views. Randomly
        choose one (only known case = (echocardiography, lung))

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame containing the entries to deduplicate. Must contain a column
        "view" with view types.

    Returns
    -------
    pd.DataFrame
        A DataFrame with only one row retained based on the deduplication logic.
    """
    if len(df) == 1:
        return df
    # Get unique views
    views = df["view"].unique().tolist()
    # CASE 0: Only 1 unique view, choose the first
    if len(views) == 1:
        return df.iloc[[0]]
    # CASE 1: Views part of peds collection
    peds_views = [view for view in views if view.startswith("peds_")]
    if peds_views:
        # TODO: If this case is encountered, consider just sampling one or
        #       adding a special case.
        assert len(peds_views) == 1, f"[POCUS Deduplication] Unexpected error! Multiple 'peds_' views found: `{peds_views}`"
        return df[df["view"] == peds_views[0]].iloc[[0]]
    # CASE 2: Views part of general pediatric collection
    # NOTE: Part of pediatric category & another view (e.g., renal)
    if "pediatric" in views:
        return df[df["view"] == "pediatric"].iloc[[0]]
    # CASE 3: Multiple views that are from different collections
    # SPECIAL CASE: Echocardiography & Lung
    # NOTE: Was observed to be lung
    if "echocardiography" in views and "lung" in views:
        return df[df["view"] == "lung"].iloc[[0]]
    # GENERAL CASE: Randomly select one
    random.seed(seed)
    chosen_view = random.choice(views)
    print(f"[POCUS Deduplication] Chosen view: `{chosen_view}` of {views}")
    return df[df["view"] == chosen_view].iloc[[0]]


def download_pocus_quality():
    """
    Print out location to save manually downloaded US Enhance dataset
    """
    # Create save directory for US Enhance
    save_dir = constants.DATASET_TO_DIR["clean"]["hp_quality"]
    img_dir = os.path.join(save_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    # Print save directory
    if not os.listdir(img_dir):
        raise NotImplementedError(
            f"Please download the dataset and extract the sub-folder (e.g., breast, carotid) to `{img_dir}`\n"
            "\tDownload Can Be Found: https://ultrasoundenhance2023.grand-challenge.org/ultrasoundenhance2023/"
        )


################################################################################
#                    Processing Functions (Video Datasets)                     #
################################################################################
def process_pocus_atlas_dataset(
        data_dir=None, save_dir=None,
        seed=constants.SEED,
        overwrite=False,
        extract_background=True,
    ):
    """
    Process the scraped POCUS Atlas dataset.

    Parameters
    ----------
    data_dir : str
        Directory containing the downloaded dataset.
    save_dir : str
        Directory to store the processed dataset.
    seed : int, optional
        Random seed for reproducibility, by default constants.SEED.
    overwrite : bool, optional
        If True, overwrite existing files, by default False.
    """
    print(f"[HOCUS POCUS] Extract background = {extract_background}...")
    dataset_name = "POCUS Atlas"
    dataset_key = "pocus_atlas"

    # Set default directories
    data_dir = data_dir if data_dir else constants.DATASET_TO_DIR["raw"][dataset_key]
    save_key = "hp_atlas_without_bg" if extract_background else "hp_atlas_with_bg"
    save_dir = save_dir if save_dir else constants.DATASET_TO_DIR["clean"][save_key]
    print(f"[HOCUS POCUS] Saving to directory: {save_dir}")

    # Set seed for reproducibility
    random.seed(seed)

    # Create directory paths
    video_subdir = os.path.join(save_dir, "video")
    metadata_subdir = os.path.join(save_dir, "metadata")

    # If overwriting, delete existing images
    if overwrite and os.path.exists(video_subdir):
        print(f"[{dataset_name}] Removing existing videos...")
        cleanup_img_dir(video_subdir)

    # Create directories
    os.makedirs(video_subdir, exist_ok=True)
    os.makedirs(metadata_subdir, exist_ok=True)
    print(f"[{dataset_name}] Dataset creation started...")

    # Load metadata
    df_metadata = pd.read_csv(os.path.join(data_dir, "metadata.csv"))

    # Get all the video files
    local_paths = df_metadata["local_save_path"].map(lambda x: os.path.join(constants.RAW_DATA_DIR, x)).tolist()

    # Convert each video into image frames
    accum_old_new_mapping = {"old_video_path": [], "new_video_id": [], "num_frames": []}
    # NOTE: `id` refer to image/frame ID, while `video_id` refers to video ID
    accum_metadata = {
        "id": [],
        "video_id": [],
        "path": [],
        "view": [],
        "description": [],
        "background_removed": [],
    }
    for idx, local_path in tqdm(enumerate(local_paths)):
        # Get view (e.g., organ/pathology)
        view = df_metadata["view"].iloc[idx]
        description = df_metadata["description"].iloc[idx]

        # Create video index using dataset, view and index
        video_idx = f"{dataset_key}-{view}-{idx+1}"
        # Create subdirectory for this video's frames
        curr_video_subdir = os.path.join(video_subdir, video_idx)
        os.makedirs(curr_video_subdir, exist_ok=True)

        # Convert video to frames
        # NOTE: Separate foreground/background from ultrasound
        background_save_path = None
        if extract_background:
            background_save_path = os.path.join(
                constants.DATASET_TO_DIR["clean"]["hp_atlas_only_bg"],
                f"{video_idx}-background.png"
            )
        frames_paths, background_save_path = ultraml.convert_video_to_frames(
            local_path, curr_video_subdir, f"{video_idx}-",
            overwrite=overwrite,
            background_save_path=background_save_path,
            extract_beamform=extract_background,
            crop=extract_background,                # NOTE: This is so that it doesn't crop out the background
        )
        num_frames = len(frames_paths)

        # Check if background was extracted properly
        was_background_removed = background_save_path is not None

        # Create indices for each frame/image
        frame_indices = [f"{video_idx}-{i+1}" for i in range(num_frames)]
        accum_metadata["id"].extend(frame_indices)
        accum_metadata["video_id"].extend([video_idx] * num_frames)
        # Store new path
        accum_metadata["path"].extend([remove_home_dir(x) for x in frames_paths])
        # Store view and description
        accum_metadata["view"].extend([view] * num_frames)
        accum_metadata["description"].extend([description] * num_frames)
        # Store if the background was extracted properly
        accum_metadata["background_removed"].extend([was_background_removed] * num_frames)

        # Store old video filename and new assigned filename
        accum_old_new_mapping["old_video_path"].append(remove_home_dir(local_path))
        accum_old_new_mapping["new_video_id"].append(video_idx)
        accum_old_new_mapping["num_frames"].append(num_frames)

    # Save dataframe of old path to new path
    df_old_new = pd.DataFrame(accum_old_new_mapping)
    df_old_new["src_url"] = df_metadata["src_url"]
    df_old_new["view"] = df_metadata["view"]
    df_old_new["description"] = df_metadata["description"]
    df_old_new.to_csv(os.path.join(metadata_subdir, f"old_file_mapping.csv"), index=False)

    # Prepare new metadata table
    df_new_metadata = pd.DataFrame(accum_metadata)

    # Assign OOD splits
    df_new_metadata = assign_ood_splits(df_new_metadata, group_col="video_id", test_split=0.5, val_split=0.25)

    # Save table
    df_new_metadata.to_csv(os.path.join(metadata_subdir, f"metadata.csv"), index=False)

    # Create a text file with the provenance
    write_provenance_file(
        dataset_name, metadata_subdir,
        {
            "Source":  "POCUS Atlas",
            "URL": "https://www.thepocusatlas.com/",
            "Seed": seed,
            "(Before) Number of Videos": len(df_metadata),
            "(After) Number of Images": len(df_new_metadata),
        }
    )
    print(f"[{dataset_name}] Dataset creation started...DONE")


################################################################################
#                        Create POCUS Quality Metadata                         #
################################################################################
def create_pocus_quality_metadata(save_dir=None):
    """
    Create POCUS OOD quality metadata

    Parameters
    ----------
    save_dir : str, optional
        Directory to save metadata in
    """
    # Get save directory for US Enhance
    save_dir = constants.DATASET_TO_DIR["clean"]["hp_quality"]
    img_dir = os.path.join(save_dir, "images")
    metadata_dir = os.path.join(save_dir, "metadata")

    # Check that it exists
    assert os.path.exists(img_dir) and os.listdir(img_dir), "[POCUS Quality] USEnhance data is not yet downloaded!"

    # Create metadata using image directory
    img_paths = glob(os.path.join(img_dir, "*", "*", "*.png"))
    accum_data = []
    for img_path in tqdm(img_paths):
        base_path = img_path.split(img_dir + os.sep)[-1]
        # Use filename as the patient ID
        patient_id = os.path.basename(base_path).split(".png")[0]
        # The first sub-dir is the organ/view (i.e., breast), the second is the image quality
        dir_path = os.path.dirname(base_path)
        dir_path_components = os.path.split(dir_path)
        assert len(dir_path_components) == 2, f"[POCUS Quality] Unexpected directory structure! Expected `[organ]/[quality]/*.png`. Found {base_path}"
        view, quality = dir_path_components
        # Create unique image ID from video ID and image quality
        image_id = f"{patient_id}-" + ("0" if quality == "low_quality" else "1")
        accum_data.append({
            "id": image_id,
            "patient_id": patient_id,
            "view": view,
            "quality": quality,
            "path": remove_home_dir(img_path),
        })

    # Assert image IDs are unique
    df_metadata = pd.DataFrame(accum_data)
    assert df_metadata["id"].nunique() == len(df_metadata), "[POCUS Quality] Unexpected error! Found duplicate image IDs..."

    # Assign OOD splits
    df_metadata = assign_ood_splits(df_metadata, group_col="patient_id", test_split=0.5, val_split=0.25)
    df_metadata = df_metadata.sort_values(by=["patient_id", "id"])

    # Save metadata
    df_metadata.to_csv(os.path.join(metadata_dir, "metadata.csv"), index=False)
    print(f"[POCUS Quality] Dataset creation started...DONE")


################################################################################
#                          Create POCUS Noise Dataset                          #
################################################################################
def create_pocus_noise_dataset(save_dir=None, seed=constants.SEED):
    """
    Create POCUS OOD noise dataset

    Parameters
    ----------
    save_dir : str, optional
        Directory to save dataset in
    seed : int, optional
        Random seed, by default constants.SEED
    """
    random.seed(seed)

    # Set save directory
    save_dir = save_dir if save_dir else constants.DATASET_TO_DIR["clean"]["hp_noise"]
    save_img_dir = os.path.join(save_dir, "images")
    save_metadata_dir = os.path.join(save_dir, "metadata")
    os.makedirs(save_img_dir, exist_ok=True)
    os.makedirs(save_metadata_dir, exist_ok=True)

    # Define parameters for generating images
    image_size = (256, 256)
    color_values = [0.2, 0.4, 0.6, 0.8]
    zoomout_scales = [0.6, 0.8, 1.0]
    noise_scales = [0.1, 0.5, 1, 2, 4]
    blend_ratios = [0.5]
    cone_angles = [0, np.pi/3]
    # NOTE: Gradient only parameters
    gradient_angles = [0, 30, 60, 90, 120, 150, 180]

    metadata = []
    image_idx = 0
    # 1. Generate all possible solid color images
    image_type = "solid"
    all_solid_combinations = list(product(color_values, zoomout_scales, noise_scales, blend_ratios, cone_angles))
    for idx in tqdm(range(len(all_solid_combinations))):
        image_idx += 1
        # Select random combination
        color_value, zoomout_scale, noise_scale, blend_ratio, cone_angle = all_solid_combinations[idx]
        base_metadata = {
            "id": f"pocus_noise-{image_idx}",
            "view": f"noise-{image_type}",
            "image_type": image_type,
            "color_value": color_value,
            "zoomout_scale": zoomout_scale,
            "noise_scale": noise_scale,
            "blend_ratio": blend_ratio,
            "cone_angle": cone_angle,
        }
        # Generate two images: one for train/val and one for testings
        for gen_idx in range(2):
            # Assign split
            split = "ood_train" if gen_idx == 0 else "ood_test"
            if gen_idx == 1:
                image_idx += 1

            # Generate image
            generated_image, add_metadata = generate_noisy_image(image_size, **base_metadata)

            # Save image
            save_path = os.path.join(save_img_dir, f"pocus_noise-{image_idx}.png")
            plt.imsave(save_path, generated_image, cmap='gray')

            # Update metadata
            curr_metadata = base_metadata.copy()
            curr_metadata.update(add_metadata)
            curr_metadata["path"] = remove_home_dir(save_path)
            curr_metadata["split"] = split
            metadata.append(curr_metadata)

    # 2. Generate all possible gradient images
    all_gradient_combinations = list(product(color_values, zoomout_scales, noise_scales, blend_ratios, cone_angles, gradient_angles))
    image_type = "gradient"
    for idx in tqdm(range(len(all_gradient_combinations))):
        image_idx += 1
        # Select random combination
        color_value, zoomout_scale, noise_scale, blend_ratio, cone_angle, gradient_angle = all_gradient_combinations[idx]
        base_metadata = {
            "id": f"pocus_noise-{image_idx}",
            "view": f"noise-{image_type}",
            "image_type": image_type,
            "color_value": color_value,
            "zoomout_scale": zoomout_scale,
            "noise_scale": noise_scale,
            "blend_ratio": blend_ratio,
            "cone_angle": cone_angle,
            "angle": gradient_angle,
        }

        # Generate two images: one for train/val and one for testings
        for gen_idx in range(2):
            # Assign split
            split = "ood_train" if gen_idx == 0 else "ood_test"
            if gen_idx == 1:
                image_idx += 1

            # Generate image
            generated_image, add_metadata = generate_noisy_image(image_size, **base_metadata)

            # Save image
            save_path = os.path.join(save_img_dir, f"pocus_noise-{image_idx}.png")
            plt.imsave(save_path, generated_image, cmap='gray')

            # Update metadata
            curr_metadata = base_metadata.copy()
            curr_metadata.update(add_metadata)
            curr_metadata["path"] = remove_home_dir(save_path)
            curr_metadata["split"] = split
            metadata.append(curr_metadata)

    # Accumulate metadata
    df_metadata = pd.DataFrame(metadata)
    df_train_val = df_metadata[df_metadata["split"] != "ood_test"]
    df_test = df_metadata[df_metadata["split"] == "ood_test"]

    # Randomly split into train/val
    df_train_val = df_train_val.sample(frac=1, random_state=constants.SEED)
    df_train = df_train_val.iloc[:int(0.5*len(df_train_val))]
    df_val = df_train_val.iloc[int(0.5*len(df_train_val)):]
    df_val["split"] = "ood_val"
    # Reconcatenate
    df_metadata = pd.concat([df_train, df_val, df_test], ignore_index=True)
    df_metadata = df_metadata.sort_values("id")

    # Save metadata
    save_path = os.path.join(save_metadata_dir, "metadata.csv")
    df_metadata.to_csv(save_path, index=False)


def generate_noisy_image(
        size, image_type,
        return_base=False,
        color_value=0.5,
        noise_scale=1,
        blend_ratio=0.5,
        cone_angle=np.pi/3,
        zoomout_scale=1,
        **kwargs,
    ):
    """
    Generate a sample image of a specified type.

    Parameters
    ----------
    size : tuple
        Size of the image.
    image_type : str
        Type of the image ('gradient', 'solid', 'ellipse', 'blob').
    return_base : bool, optional
        If True, return the base image without noise/zoomout.
    color_value : float, optional
        Value of the color, by default 0.5
    noise_scale : float, optional
        Scale factor for speckle noise.
    blend_ratio : float, optional
        Blend ratio in (0, 1] for mixing speckle noise multiplied image and
        original image.
    cone_angle : float, optional
        Angle of the conical mask.
    zoomout_scale : float, optional
        Scale factor in (0, 1] for zoomout.
    **kwargs : dict
        Additional parameters for specific image types.

    Returns
    -------
    tuple of (ndarray, dict)
        (i) Generated image.
        (ii) Metadata associated with image generation
    """
    height, width = size

    # Store relevant metadata, related to the generation
    metadata = {
        "image_type": image_type,
        "color_value": color_value,
        "noise_scale": noise_scale,
        "blend_ratio": blend_ratio,
        "cone_angle": cone_angle,
        "zoomout_scale": zoomout_scale,
    }
    # Default arguments
    type_to_default_kwargs = {
        "gradient": {
            "center": (height // 2, width // 2),
            "angle": random.choice([0, 30, 45, 60, 90, 120, 135, 150, 180]),
        },
        "solid": {},
        "ellipse": {
            "center": (height // 2, width // 2),
            "axes": (60, 40),
            "angle": random.choice([0, 30, 45, 60, 90, 120, 135, 150, 180]),
        },
        "blob": {
            "num_blobs": random.randint(2, 10),
        }
    }
    # Add missing arguments with defaults
    kwargs.update({k:v for k,v in type_to_default_kwargs[image_type].items() if k not in kwargs})

    # Generate base image
    # 1. Gradient
    if image_type == "gradient":
        pixel_val = int(np.ceil(color_value * 255))
        image = np.tile(np.linspace(0, pixel_val, size[1]), (size[0], 1))
        # Rotate 
        M = cv2.getRotationMatrix2D(kwargs["center"], kwargs["angle"], 1.)
        image = cv2.warpAffine(image, M, (width, height), borderMode=cv2.BORDER_REFLECT)
    # 2. Solid color
    elif image_type == "solid":
        image = np.full(size, color_value * 255)
    # 3. Ellipse
    elif image_type == "ellipse":
        # Generate base image
        image, _ = generate_noisy_image(size, "solid", color_value=color_value, return_base=True)
        rr, cc = ellipse(*kwargs["center"], *kwargs["axes"], rotation=np.deg2rad(kwargs["angle"]), shape=size)
        image[rr, cc] = 255
        metadata.update({k:v for k,v in kwargs.items() if k in ["center", "axis", "angle"]})
    # 4. Multiple blobs
    elif image_type == "blob":
        # Generate base image
        image, _ = generate_noisy_image(size, "solid", color_value=color_value, return_base=True)
        # Add blobs
        metadata["num_blobs"] = kwargs["num_blobs"]
        for _ in range(kwargs["num_blobs"]):
            # Create blobs in the middle
            min_height, max_height = int(height * 0.3), int(height * 0.7)
            min_width, max_width = int(width * 0.3), int(width * 0.7)
            center = (np.random.randint(min_height, max_height), np.random.randint(min_width, max_width))
            axes = (np.random.randint(10, 50), np.random.randint(10, 50))
            angle = np.random.randint(0, 360)
            rr, cc = ellipse(center[0], center[1], axes[0], axes[1], rotation=np.deg2rad(angle), shape=size)
            image[rr, cc] = 255

    # Return base image, if specified
    if return_base:
        return image, metadata

    # Apply speckle noise and blend with the original image
    image = create_speckle_noise_image(image, noise_scale, blend_ratio)

    # Make grayscale images 3-channel for plotting and apply conical mask
    image = apply_conical_mask(convert_to_3_channel(image), cone_angle=cone_angle).astype(np.uint8)

    # Apply zoomout
    image = zoomout_image(image, scale=zoomout_scale)

    return image, metadata


def generate_rayleigh_speckle_noise(image_shape, scale=1.0, epsilon=1e-6):
    """
    Generate Rayleigh speckle noise.

    Parameters
    ----------
    image_shape : tuple
        Shape of the image.
    scale : float, optional
        Scale parameter for the Rayleigh distribution (default is 1.0).
    epsilon : float, optional
        Small constant to avoid zero values (default is 1e-6).

    Returns
    -------
    noise : ndarray
        Rayleigh speckle noise.
    """
    noise = np.random.rayleigh(scale, size=image_shape)
    noise += epsilon
    return noise


def create_speckle_noise_image(image, scale=1.0, blend_ratio=0.5):
    """
    Apply (multiplicative) Rayleigh speckle noise to an image, then blend
    the noised image with the original image to retrieve details from the
    original image.

    Parameters
    ----------
    image : ndarray
        Input image.
    scale : float, optional
        Scale parameter for the Rayleigh distribution (default is 1.0).
    blend_ratio : float, optional
        Ratio to blend the noisy image with the original image.
        1.0 will only take the noised image.

    Returns
    -------
    noisy_image : ndarray
        Image with speckle noise applied.
    """
    speckle_noise = generate_rayleigh_speckle_noise(image.shape, scale)
    noisy_image = image * speckle_noise
    # Blend with original image
    noisy_image = noisy_image * blend_ratio + image * (1 - blend_ratio)
    return noisy_image


def convert_to_3_channel(image):
    """
    Convert a grayscale image to a 3-channel image by stacking.

    Parameters
    ----------
    image : ndarray
        Input grayscale image.

    Returns
    -------
    image_3ch : ndarray
        3-channel image.
    """
    return np.stack((image,)*3, axis=-1)


def create_cone_mask(image_shape, cone_angle=np.pi/6):
    """
    Create a conical mask for an image. If cone_angle is 0, creates a rectangular mask.

    Parameters
    ----------
    image_shape : tuple
        Shape of the image.
    cone_angle : float, optional
        Angle of the cone in radians (default is pi/6).

    Returns
    -------
    mask : ndarray
        Boolean mask with the conical region set to True.
    """
    height, width = image_shape[0], image_shape[1]
    mask = np.zeros((height, width), dtype=bool)
    center_x = width // 2

    # SPECIAL CASE: If the cone angle is 0, create a rectangular mask
    if cone_angle == 0:
        # Create a rectangular mask at the center of the image
        rect_height, rect_width = int(height * 0.6), int(width * 0.9)
        start_y, end_y = (height - rect_height) // 2, (height + rect_height) // 2
        start_x, end_x = (width - rect_width) // 2, (width + rect_width) // 2
        mask[start_y:end_y, start_x:end_x] = True
    # GENERAL CASE: Create a conical mask
    else:
        for y in range(height):
            for x in range(width):
                angle = np.arctan2(y, x - center_x)
                distance = np.sqrt((x - center_x)**2 + y**2)
                max_distance = height
                if np.abs(angle - np.pi/2) <= cone_angle / 2 and distance <= max_distance:
                    mask[y, x] = True

    return mask


def apply_conical_mask(image, **kwargs):
    """
    Apply a conical mask to an image.

    Parameters
    ----------
    image : ndarray
        Input image.
    **kwargs : dict
        Additional parameters for the conical mask.

    Returns
    -------
    masked_image : ndarray
        Image with the conical mask applied.
    """
    masked_image = np.zeros_like(image)
    mask = create_cone_mask(image.shape[:2], **kwargs)
    masked_image[mask] = image[mask]
    return masked_image


def zoomout_image(image, scale=1):
    """
    Zoom out an image by cropping it to a smaller region.

    Parameters
    ----------
    image : ndarray
        Input image.
    scale : float, optional
        Zoom factor (default is 1.0).

    Returns
    -------
    np.ndarray
        Zoomed-out image.
    """
    # Early return, if scale is 1 (no change)
    if scale == 1:
        return image

    height, width = image.shape[:2]

    # Downsize to smaller size
    new_height, new_width = int(height * scale), int(width * scale)
    resized_image = cv2.resize(image, (new_width, new_height))

    # Zero-pad to original size
    height_diff = height - new_height
    width_diff = width - new_width
    height_bottom_pad, height_top_pad = int(np.floor(height_diff/2)), int(np.ceil(height_diff/2))
    width_left_pad, width_right_pad = int(np.floor(width_diff/2)), int(np.ceil(width_diff/2))
    padding = [height_bottom_pad, height_top_pad, width_left_pad, width_right_pad]
    zoomout_image = cv2.copyMakeBorder(
        resized_image, *padding, cv2.BORDER_CONSTANT, value=0,
    )
    return zoomout_image


################################################################################
#                          Download Helper Functions                           #
################################################################################
def write_provenance_file(dataset_name, metadata_dir, text_kwargs):
    """
    Creates a text file with the provenance for a dataset.

    Parameters
    ----------
    dataset_name : str
        Name of dataset
    metadata_dir : str
        Path to metadata directory to store provenance in
    text_kwargs : dict
        Any additional text to include in the provenance file. Should be a dictionary
        where each key is a string and each value is a string. For example:
        `{"URL": "https://example.com", "Date": "2023-02-16"}`
    """
    # Create a text file with the provenance
    with open(os.path.join(metadata_dir, "provenance.txt"), "a") as f:
        f.write(
f"""\n################################################################################
                             `{dataset_name}` Dataset                             
################################################################################""")
        f.write("\nCreated with `prep_ood_us_dataset.py`")
        for k, v in text_kwargs.items():
            f.write(f"\n{k}: {v}")
        f.write("\n\n")


def cleanup_img_dir(img_dir):
    """
    Remove all images in the specified directory if it is empty.

    Parameters
    ----------
    img_dir : str
        Path to the directory containing images to be removed.
    """
    if not os.listdir(img_dir):
        return
    print(f"Removing images processed from earlier run...")
    shutil.rmtree(img_dir)
    print(f"Removing images processed from earlier run...DONE")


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
    return path.replace("~/", "").replace(f"{constants.RAW_DATA_DIR}/", "").replace(f"{constants.CLEAN_DATA_DIR}/", "")


################################################################################
#                          Metadata Helper Functions                           #
################################################################################
def assign_ood_splits(df_metadata, group_col="video_id", test_split=0.5, val_split=0.25):
    """
    Assigns out-of-distribution (OOD) splits for the dataset into training,
    validation, and test sets based on specified proportions.

    Parameters
    ----------
    df_metadata : pd.DataFrame
        The metadata dataframe containing information about the dataset,
        including a 'video_id' column for identification.
    group_col : str, optional
        Name of column to identify a group of images to keep together, by default
        "video_id"
    test_split : float, optional
        The proportion of the dataset to be used for the test set, by default 0.5.
    val_split : float, optional
        The proportion of the remaining data (after test set) to be used for the
        validation set, by default 0.25.

    Returns
    -------
    pd.DataFrame
        The updated metadata dataframe with an assigned 'split' column
        indicating the split type ('train', 'val', or 'test') for each entry.

    Notes
    -----
    - If a 'label' column is not present in the dataframe, a temporary one is
      added to facilitate splitting and removed afterwards.
    """
    print(f"[OOD Dataset] Assigning splits (Val: {val_split}, Test: {test_split})...")

    # HACK: Add temporary label column to create split
    remove_label = False
    if "label" not in df_metadata.columns.tolist():
        remove_label = True
        df_metadata["label"] = -1

    # Split data
    # Set aside data for evaluation
    df_metadata = assign_split_table(
        df_metadata, other_split="ood_test", train_split=(1-test_split),
        id_col=group_col, overwrite=True,
    )
    test_mask = df_metadata["split"] == "ood_test"
    df_test, df_train_val = df_metadata[test_mask], df_metadata[~test_mask]

    # Compute training split from remaining percent
    train_split = (1-test_split-val_split) / (1-test_split)

    # Set aside data for validation and for training
    df_train_val = assign_split_table(
        df_train_val, other_split="ood_val", train_split=train_split,
        id_col=group_col, overwrite=True,
    )
    val_mask = df_train_val["split"] == "ood_val"
    df_val, df_train = df_train_val[val_mask].copy(), df_train_val[~val_mask].copy()

    # Rename training split to "ood_train"
    df_train["split"] = "ood_train"

    # Concatenate dataframes
    df_metadata = pd.concat([df_train, df_val, df_test], ignore_index=True)

    # Remove label, if added
    if remove_label:
        df_metadata = df_metadata.drop(columns=["label"])

    return df_metadata


def create_train_val_test_splits(df_metadata):
    """
    Given the "cleaned" metadata for 1 organ dataset, create train, validation,
    and test splits

    Parameters
    ----------
    df_metadata : pd.DataFrame
        Cleaned metadata for 1 organ (e.g., abdomen/lung)
    """
    # Check if split column exists and found splits
    contains_split_col = "split" in df_metadata.columns.tolist()
    found_splits = []
    if contains_split_col:
        found_splits = df_metadata["split"].unique().tolist()
        # Skip, if train/val/test splits already made
        if len(found_splits) == 3:
            return df_metadata

    # Create copy to avoid in-place modification
    df_metadata = df_metadata.copy()

    # Split on image OR video ID, if applicable
    id_col = "id"
    if "video_id" in df_metadata.columns:
        id_col = "video_id"

    # Split only on IDs
    df_metadata = df_metadata.sample(frac=1, random_state=constants.SEED)
    ids = df_metadata[id_col].unique()

    # Add split column if not already present
    if not contains_split_col:
        df_metadata["split"] = None

    # Create test split, if not already done
    # NOTE: Set aside 50% for held-out testing
    if "test" not in found_splits:
        test_size = int(0.5 * len(ids))
        test_ids = ids[:test_size]
        test_mask = df_metadata[id_col].isin(test_ids)
        df_metadata.loc[test_mask, "split"] = "test"
    other_ids = df_metadata[df_metadata["split"] != "test"][id_col].unique()

    # Create validation set split, if not already done
    if "val" not in found_splits:
        val_size = int(0.5 * len(other_ids))
        val_ids = other_ids[:val_size]
        val_mask = df_metadata[id_col].isin(val_ids)
        df_metadata.loc[val_mask, "split"] = "val"

    # Remaining unassigned samples will be used for training
    df_metadata["split"] = df_metadata["split"].fillna("train")

    # Sort by image IDs
    df_metadata = df_metadata.sort_values(id_col, ignore_index=True)

    return df_metadata


def merge_tables(left, right, on, how="inner", reset_index=True):
    """
    Merge two tables.

    Parameters
    ----------
    left : pd.DataFrame
        First table to merge
    right : pd.DataFrame
        Second table to merge
    on : str
        Column to join on
    how : str, optional
        Join type, by default "inner"
    reset_index : bool, optional
        Reset index of merged table, by default True`

    Returns
    -------
    pd.DataFrame
        Merged table
    """
    df_all = left.merge(right, how=how, on=on, suffixes=("", "__dup"))
    df_all = df_all.loc[:, ~df_all.columns.str.endswith('__dup')]
    if reset_index:
        df_all = df_all.reset_index(drop=True)
    return df_all


def assign_split_table(df_metadata,
                       other_split="test",
                       id_col="id",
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
    df_labeled = df_metadata[~df_metadata["label"].isna()]
    df_unlabeled = df_metadata[df_metadata["label"].isna()]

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
#                                User Interface                                #
################################################################################
if __name__ == "__main__":
    from fire import Fire
    Fire()