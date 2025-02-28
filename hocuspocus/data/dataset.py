"""
dataset.py

Description: Contains dataset class for loading and preprocessing data.
"""

# Standard libraries
import os

# Non-standard libraries
import pandas as pd
import torch
import torchvision.transforms.v2 as T
from torch.utils.data import DataLoader, Dataset
from torchvision.io import read_image, ImageReadMode

# Custom libraries
import constants


################################################################################
#                                  Constants                                   #
################################################################################
MAP_IMG_MODE = {1: ImageReadMode.GRAY, 3: ImageReadMode.RGB}


################################################################################
#                                   Classes                                    #
################################################################################
class HocusPocusAtlasDataset(Dataset):
    f"""
    HocusPocusAtlasDataset class.

    Note
    ----
    Used to load atlas OOD POCUS data (from the POCUS Atlas).

    Adult Views: {constants.ADULT_VIEWS}
    Pediatric Views: {constants.PEDS_VIEWS}
    """

    def __init__(
            self,
            transform=None,
            separate_background=True,
            load_image_func=None,
            load_image_kwargs=None,
            img_mode=3,
            img_size=(224, 224),
            scale=True,
            download=False,
            **metadata_kwargs
        ):
        """
        Instantiate HocusPocusAtlasDataset instance.

        Parameters
        ----------
        transform : torchvision.transforms, optional
            Image transforms, by default None
        separate_background : bool, optional
            If True, return image foreground and extracted background separately.
            Otherwise, return the original image with
        load_image_func : Callable, optional
            If provided, use this function to load the image given the image path.
            Otherwise, load using torchvision.io
        load_image_kwargs : dict, optional
            Keyword arguments to pass to `load_image_func`
        img_mode : int, optional
            Number of channels in the image, by default 3
        img_size : tuple, optional
            Size to resize each image, by default (224, 224)
        scale : bool, optional
            If True, scale to float, by default True
        download : bool, optional
            If True, download dataset, by default False
        **metadata_kwargs : Any
            Additional keyword arguments to pass to `load_atlas_metadata`, which
            includes split, include_views, exclude_views, and peds_only
        """
        self.load_image_func = load_image_func
        self.load_image_kwargs = load_image_kwargs or {}
        self.img_mode = img_mode

        # Prepare transforms
        self.transform = prepare_transforms({"transform": transform, "img_size": img_size, "scale": scale})

        # If no custom function is provided, use torchvision's read_image
        if self.load_image_func is None:
            self.load_image_func = read_image
            self.load_image_kwargs["mode"] = MAP_IMG_MODE[self.img_mode]
        else:
            assert callable(self.load_image_func), "Invalid `load_image_func`! Must be a callable function."

        self.separate_background = separate_background

        # Load metadata
        dset_key = "atlas"
        metadata_kwargs["separate_background"] = separate_background
        if not separate_background:
            dset_key = "atlas_with_bg"
        try:
            self.df_metadata = load_hocuspocus_metadata(dset_key, **metadata_kwargs)
        except FileNotFoundError:
            if not download:
                raise FileNotFoundError(f"HocusPOCUS Atlas dataset not found! Run with `download=True` to download it.")
            # Attempt to download
            download_hocuspocus(dset_key)
            self.df_metadata = load_hocuspocus_metadata(dset_key, **metadata_kwargs)


    def __len__(self):
        return len(self.df_metadata)


    def __getitem__(self, idx):
        row = self.df_metadata.iloc[idx].to_dict()
        # Package return
        ret = {
            "id": row["id"],
            "video_id": row["video_id"],
            "img": None,
            "background_img": None,
            "label": row["view"],
        }

        # Load image
        img_path = os.path.join(constants.CLEAN_DATA_DIR, row["path"])
        ret["img"] = self.load_image_func(img_path, **self.load_image_kwargs)

        # Transform the foreground image
        if self.transform is not None:
            ret["img"] = self.transform(ret["img"])

        # Load background image, if specified and available
        if self.separate_background:
            background_path = row["background_path"]
            # CASE 1: Background exists
            if background_path is not None:
                ret["background_img"] = self.load_image_func(background_path, **self.load_image_kwargs)
            # CASE 2: Background doesn't exist, so add stand-in
            else:
                ret["background_img"] = torch.zeros_like(ret["img"])
            
            # Transform background too
            if self.transform is not None:
                ret["background_img"] = self.transform(ret["background_img"])

        return ret


    def get_labels(self):
        """
        Return the "view" labels for each image in the HocusPocusAtlas dataset

        Note
        ----
        This may be needed, if you're doing stochastic sampling from the dataset
        """
        return self.df_metadata["view"].tolist()


    def get_metadata(self):
        return self.df_metadata


class HocusPocusQualityDataset(Dataset):
    f"""
    HocusPocusQualityDataset class.

    Note
    ----
    Used to load high vs. low quality images from the US Enhance challenge
    """

    def __init__(
            self,
            transform=None,
            load_image_func=None,
            load_image_kwargs=None,
            img_mode=3,
            img_size=(224, 224),
            scale=True,
            download=False,
            **metadata_kwargs
        ):
        """
        Instantiate HocusPocusQualityDataset instance.

        Parameters
        ----------
        transform : torchvision.transforms, optional
            Image transforms, by default None
        load_image_kwargs : dict, optional
            Keyword arguments to pass to `load_image_func`
        img_mode : int, optional
            Number of channels in the image, by default 3
        img_size : tuple, optional
            Size to resize each image, by default (224, 224)
        scale : bool, optional
            If True, scale to float, by default True
        download : bool, optional
            If True, download dataset, by default False
        **metadata_kwargs : Any
            Additional keyword arguments to pass to `load_atlas_metadata`, which
            includes split, include_views, exclude_views, and peds_only
        """
        self.load_image_func = load_image_func
        self.load_image_kwargs = load_image_kwargs or {}
        self.img_mode = img_mode

        # Prepare transforms
        self.transform = prepare_transforms({"transform": transform, "img_size": img_size, "scale": scale})

        # If no custom function is provided, use torchvision's read_image
        if self.load_image_func is None:
            self.load_image_func = read_image
            self.load_image_kwargs["mode"] = MAP_IMG_MODE[self.img_mode]
        else:
            assert callable(self.load_image_func), "Invalid `load_image_func`! Must be a callable function."

        # Load metadata
        dset_key = "quality"
        try:
            self.df_metadata = load_hocuspocus_metadata(dset_key, **metadata_kwargs)
        except FileNotFoundError:
            if not download:
                raise FileNotFoundError(f"HocusPOCUS Quality dataset not found! Run with `download=True` to download it.")
            # Attempt to download
            download_hocuspocus(dset_key)
            self.df_metadata = load_hocuspocus_metadata(dset_key, **metadata_kwargs)


    def __len__(self):
        return len(self.df_metadata)


    def __getitem__(self, idx):
        row = self.df_metadata.iloc[idx]
        # Package return
        ret = {
            "id": row["id"],
            "img": None,
            "label": row["view"],
            "quality": row["quality"],
        }

        # Load image
        img_path = os.path.join(constants.CLEAN_DATA_DIR, row["path"])
        ret["img"] = self.load_image_func(img_path, **self.load_image_kwargs)

        # Transform the image
        if self.transform is not None:
            ret["img"] = self.transform(ret["img"])

        return ret


    def get_labels(self):
        """
        Return the "view" labels for each image in the HocusPocusAtlas dataset

        Note
        ----
        This may be needed, if you're doing stochastic sampling from the dataset
        """
        return self.df_metadata["view"].tolist()


    def get_metadata(self):
        return self.df_metadata


class HocusPocusNoiseDataset(Dataset):
    """
    HocusPocusNoiseDataset class.

    Note
    ----
    Used to load simulated OOD POCUS noise data.
    """

    def __init__(
            self,
            transform=None,
            load_image_func=None,
            load_image_kwargs=None,
            img_mode=3,
            img_size=(224, 224),
            scale=True,
            download=False,
            **metadata_kwargs
        ):
        """
        Instantiate HocusPocusNoiseDataset instance.

        Parameters
        ----------
        transform : torchvision.transforms, optional
            Image transforms, by default None
        load_image_func : Callable, optional
            If provided, use this function to load the image given the image path.
            Otherwise, load using torchvision.io
        load_image_kwargs : dict, optional
            Keyword arguments to pass to `load_image_func`
        img_mode : int, optional
            Number of channels in the image, by default 3
        img_size : tuple, optional
            Size to resize each image, by default (224, 224)
        scale : bool, optional
            If True, scale to float, by default True
        download : bool, optional
            If True, download dataset, by default False
        **metadata_kwargs : Any
            Additional keyword arguments to pass to `load_noise_metadata`, which
            includes split
        """
        self.load_image_func = load_image_func
        self.load_image_kwargs = load_image_kwargs or {}
        self.img_mode = img_mode

        # Prepare transforms
        self.transform = prepare_transforms({"transform": transform, "img_size": img_size, "scale": scale})

        # If no custom function is provided, use torchvision's read_image
        if self.load_image_func is None:
            self.load_image_func = read_image
            self.load_image_kwargs["mode"] = MAP_IMG_MODE[self.img_mode]
        else:
            assert callable(self.load_image_func), "Invalid `load_image_func`! Must be a callable function."

        # Load metadata
        dset_key = "noise"
        try:
            self.df_metadata = load_hocuspocus_metadata(dset_key, **metadata_kwargs)
        except FileNotFoundError:
            if not download:
                raise FileNotFoundError(f"HocusPOCUS Noise dataset not found! Run with `download=True` to download it.")
            # Attempt to download
            download_hocuspocus(dset_key)
            self.df_metadata = load_hocuspocus_metadata(dset_key, **metadata_kwargs)


    def __len__(self):
        return len(self.df_metadata)


    def __getitem__(self, idx):
        row = self.df_metadata.iloc[idx]
        # Package return
        ret = {
            "id": row["id"],
            "img": None,
            "label": row["view"],
        }

        # Load image
        img_path = os.path.join(constants.CLEAN_DATA_DIR, row["path"])
        ret["img"] = self.load_image_func(img_path, **self.load_image_kwargs)

        # Transform only the foreground image
        if self.transform is not None:
            ret["img"] = self.transform(ret["img"])

        return ret


    def get_labels(self):
        """
        Return the "view" labels for each image in the HocusPocusAtlas dataset

        Note
        ----
        This may be needed, if you're doing stochastic sampling from the dataset
        """
        return self.df_metadata["view"].tolist()


    def get_metadata(self):
        return self.df_metadata


class _MetaDataset(type):
    def __call__(cls, dataset_name, *args, **kwargs):
        name_to_class = {
            "atlas": HocusPocusAtlasDataset,
            "quality": HocusPocusQualityDataset,
            "noise": HocusPocusNoiseDataset,
        }
        return name_to_class[dataset_name](*args, **kwargs)


class HocusPocusDataset(metaclass=_MetaDataset):
    """
    HocusPocusDataset class.

    Parameters
    ----------
    dataset_name : str
        Name of dataset (atlas, quality, noise)
    split : str, optional
        If one of ('ood_train', 'ood_val', 'ood_test') provided, only sample
        from those. Otherwise, uses data from all splits
    transform : torchvision.transforms, optional
        Image transforms, by default None
    load_image_func : Callable, optional
        If provided, use this function to load the image given the image path.
        Otherwise, load using torchvision.io
    load_image_kwargs : dict, optional
        Keyword arguments to pass to `load_image_func`
    img_mode : int, optional
        Number of channels in the image, by default 3
    img_size : tuple, optional
        Size to resize each image, by default (224, 224)
    scale : bool, optional
        If True, scale to float, by default True
    download : bool, optional
        If True, download dataset, by default False
    *args : Any
        Additional positional arguments to pass to the specific dataset class.
    **kwargs : Any
        Additional keyword arguments to pass to the specific dataset class.

    Parameters (Atlas)
    ------------------
    separate_background : bool, optional
        If True, return image foreground and extracted background separately.
        Otherwise, return the original image with the background, by default True
    include_views : list, optional
        Whitelist of views whose images are included, by default None
    exclude_views : list, optional
        Blacklist of views whose images are excluded, by default None
    peds_only : bool, optional
        If True, only include pediatric views, by default False

    Parameters (Quality)
    --------------------
    include_views : list, optional
        Whitelist of views whose images are included, by default None
    exclude_views : list, optional
        Blacklist of views whose images are excluded, by default None
    """
    pass


################################################################################
#                                Data Download                                 #
################################################################################
def download_hocuspocus(dataset_name="atlas"):
    """
    Download a specific HocusPOCUS dataset
    """
    try:
        from torchvision.datasets.utils import download_and_extract_archive
    except ImportError:
        raise ImportError("[HocusPOCUS Download] Please ensure `torchvision` is installed!")
    try:
        # Download and extract zip files
        download_and_extract_archive(
            url=constants.DATASET_INFO[dataset_name]["url"],
            download_root=constants.DATA_DIR,
            filename=constants.DATASET_INFO[dataset_name]["filename"],
            md5=constants.DATASET_INFO[dataset_name]["md5"],
        )
        # If downloading atlas without bg, download backgrounds as well
        if dataset_name == "atlas":
            download_hocuspocus("atlas_bg_only")
    except:
        raise RuntimeError(
f"""
 [HocusPOCUS Download] Automatic download failed! Please download `{dataset_name}` data file manually.
1. Navigate to the Zenodo repository
    {os.path.basename(constants.DATASET_INFO[dataset_name]["url"])}
2. Download the zip file from the Zenodo repository or its Zenodo data link: 
    {constants.DATASET_INFO[dataset_name]["url"]}
3. [Optional] Verify the MD5: 
    {constants.DATASET_INFO[dataset_name]["md5"]}
4. Extract the zip file to your HocusPOCUS root folder: 
    {constants.DATA_DIR}
"""
        )


################################################################################
#                               Helper Functions                               #
################################################################################
def load_hocuspocus_metadata(dataset_name, *args, **kwargs):
    """
    Load metadata for a specific HocusPOCUS dataset.

    Parameters
    ----------
    dataset_name : str
        Name of the HocusPOCUS dataset to load metadata for.
        One of ("atlas", "quality", "noise").
    *args : Any
        Additional positional arguments to pass to the specific metadata loading
        function.
    **kwargs : Any
        Additional keyword arguments to pass to the specific metadata loading
        function.

    Returns
    -------
    pd.DataFrame
        Metadata table for the specified dataset.
    """
    name_to_func = {
        "atlas": load_atlas_metadata,
        "quality": load_quality_metadata,
        "noise": load_noise_metadata,
    }
    return name_to_func[dataset_name](*args, **kwargs)


def load_atlas_metadata(
        split=None,
        include_views=None,
        exclude_views=None,
        peds_only=False,
        separate_background=True,
    ):
    """
    Load metadata for HocusPocus Atlas dataset.

    Parameters
    ----------
    split : str, optional
        If one of ('ood_train', 'ood_val', 'ood_test') provided, only sample
        from those. Otherwise, uses data from all splits
    include_views : list, optional
        Whitelist of views whose images are included, by default None
    exclude_views : list, optional
        Blacklist of views whose images are excluded, by default None
    peds_only : bool, optional
        If True, only include pediatric views, by default False
    """
    include_views = set(include_views) if include_views is not None else set(constants.ALL_VIEWS)
    exclude_views = set(exclude_views) if exclude_views is not None else set([])

    # Specify data directory
    key = "hp_atlas_without_bg" if separate_background else "hp_atlas_with_bg"
    data_dir = constants.DATASET_TO_DIR["clean"][key]

    # Get metadata file
    df_metadata = pd.read_csv(os.path.join(data_dir, "metadata", "metadata.csv"))

    # Prepend data directory
    df_metadata["path"] = df_metadata["path"].apply(
        lambda x: os.path.join(constants.CLEAN_DATA_DIR, x)
    )

    # Filter for the split if specified
    if split:
        assert split in ["ood_train", "ood_val", "ood_test"], f"Invalid `split` ({split})! Must be one of (ood_train, ood_val, ood_test)"
        df_metadata = df_metadata[df_metadata["split"] == split]

    # Filter for views
    # If peds only, only include pediatric views
    if peds_only:
        include_views.intersection_update(constants.PEDS_VIEWS)
    assert include_views, "No valid views pass the current filters! Check `include_views` and `peds_only`"
    df_metadata = df_metadata[df_metadata["view"].isin(include_views)]
    if exclude_views:
        df_metadata = df_metadata[~df_metadata["view"].isin(exclude_views)]

    # Create path to background, if specified
    df_metadata["background_path"] = None
    if separate_background:
        background_dir = constants.DATASET_TO_DIR["clean"]["hp_atlas_only_bg"]
        df_metadata["background_path"] = df_metadata["video_id"].apply(
            lambda video_idx: os.path.join(background_dir, f"{video_idx}-background.png")
        )
        mask = ~df_metadata["background_removed"]
        df_metadata.loc[mask, "background_path"] = None

    return df_metadata


def load_quality_metadata(
        split=None,
        include_views=None,
        exclude_views=None,
    ):
    """
    Load metadata for HocusPocus Quality dataset.

    Parameters
    ----------
    split : str, optional
        If one of ('ood_train', 'ood_val', 'ood_test') provided, only sample
        from those. Otherwise, uses data from all splits
    include_views : list, optional
        Whitelist of views whose images are included, by default None
    exclude_views : list, optional
        Blacklist of views whose images are excluded, by default None
    """
    key = "hp_quality"
    valid_views = constants.DATASET_TO_VIEWS[key]["all"]
    include_views = set(include_views) if include_views is not None else set(valid_views)
    exclude_views = set(exclude_views) if exclude_views is not None else set([])

    # Specify data directory
    data_dir = constants.DATASET_TO_DIR["clean"][key]

    # Get metadata file
    df_metadata = pd.read_csv(os.path.join(data_dir, "metadata", "metadata.csv"))

    # Prepend data directory
    df_metadata["path"] = df_metadata["path"].apply(
        lambda x: os.path.join(constants.CLEAN_DATA_DIR, x)
    )

    # Filter for the split if specified
    if split:
        assert split in ["ood_train", "ood_val", "ood_test"], f"Invalid `split` ({split})! Must be one of (ood_train, ood_val, ood_test)"
        df_metadata = df_metadata[df_metadata["split"] == split]

    # Filter for views
    df_metadata = df_metadata[df_metadata["view"].isin(include_views)]
    if exclude_views:
        df_metadata = df_metadata[~df_metadata["view"].isin(exclude_views)]

    return df_metadata


def load_noise_metadata(split=None):
    """
    Load metadata for HocusPocus Noise dataset.

    Parameters
    ----------
    split : str, optional
        If one of ('ood_train', 'ood_val', 'ood_test') provided, only sample
        from those. Otherwise, uses data from all splits
    """
    # Get metadata file
    data_dir = constants.DATASET_TO_DIR["clean"]["hp_noise"]
    df_metadata = pd.read_csv(os.path.join(data_dir, "metadata", "metadata.csv"))

    # Prepend data directory
    df_metadata["path"] = df_metadata["path"].apply(
        lambda x: os.path.join(constants.CLEAN_DATA_DIR, x)
    )

    # Filter for the split if specified
    if split:
        assert split in ["ood_train", "ood_val", "ood_test"], f"Invalid `split` ({split})! Must be one of (ood_train, ood_val, ood_test)"
        df_metadata = df_metadata[df_metadata["split"] == split]

    return df_metadata


def prepare_transforms(hparams):
    """
    Prepare image transforms based on hyperparameters.

    Parameters
    ----------
    hparams : dict
        Hyperparameters containing the following (optional) keys:
        - "transform: torchvision.transforms
            Transform to apply to the image
        - "img_size": int or tuple of int
            Size of image to resize to.
        - "scale": bool
            If True, scale the image to [0, 1] range.

    Returns
    -------
    transforms : torchvision.transforms.Compose
        Composition of transforms to apply to the image.
    """
    # Prepare transforms
    transform = hparams.get("transform")
    transforms = [transform] if transform is not None else []
    if hparams.get("img_size") is not None:
        transforms.append(T.Resize(hparams["img_size"]))
    if hparams.get("scale"):
        transforms.append(T.ToDtype(torch.float32, scale=True))
    transforms = T.Compose(transforms)
    return transforms
