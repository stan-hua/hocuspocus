"""
dataset.py

Description: Contains dataset class for loading and preprocessing data.
"""

# Standard libraries
import os

# Non-standard libraries
import pandas as pd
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
class HocusPocusRealDataset(Dataset):
    f"""
    HocusPocusRealDataset class.

    Note
    ----
    Used to load real OOD POCUS data (from the POCUS Atlas).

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
            **metadata_kwargs
        ):
        """
        Instantiate HocusPocusRealDataset instance.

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
        
        **metadata_kwargs : Any
            Additional keyword arguments to pass to `load_real_metadata`, which
            includes split, include_views, exclude_views, and peds_only
        """
        self.load_image_func = load_image_func
        self.load_image_kwargs = load_image_kwargs or {}
        self.img_mode = img_mode
        self.transform = transform

        # If no custom function is provided, use torchvision's read_image
        if self.load_image_func is None:
            self.load_image_func = read_image
            self.load_image_kwargs["mode"] = MAP_IMG_MODE[self.img_mode]
        else:
            assert callable(self.load_image_func), "Invalid `load_image_func`! Must be a callable function."

        self.separate_background = separate_background

        # Load metadata
        self.df_metadata = load_real_metadata(
            separate_background=separate_background,
            **metadata_kwargs,
        )


    def __len__(self):
        return len(self.df_metadata)


    def __getitem__(self, idx):
        row = self.df_metadata.iloc[idx]
        # Package return
        ret = {
            "id": row["id"],
            "video_id": row["video_id"],
            "img": None,
            "background_img": None,
        }

        # Load image
        img_path = os.path.join(constants.CLEAN_DATA_DIR, row["path"])
        ret["img"] = self.load_image_func(img_path, **self.load_image_kwargs)

        # Load background image, if specified and available
        if self.separate_background:
            background_path = row["background_path"]
            if background_path is not None:
                ret["background_img"] = self.load_image_func(background_path, **self.load_image_kwargs)

        # Transform only the foreground image
        if self.transform:
            ret["img"] = self.transform(ret["img"])

        return ret


    def get_labels(self):
        """
        Return the "view" labels for each image in the HocusPocusReal dataset

        Note
        ----
        This may be needed, if you're doing stochastic sampling from the dataset
        """
        return self.df_metadata["view"].tolist()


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
        **metadata_kwargs : Any
            Additional keyword arguments to pass to `load_noise_metadata`, which
            includes split
        """
        self.load_image_func = load_image_func
        self.load_image_kwargs = load_image_kwargs or {}
        self.img_mode = img_mode
        self.transform = transform

        # If no custom function is provided, use torchvision's read_image
        if self.load_image_func is None:
            self.load_image_func = read_image
            self.load_image_kwargs["mode"] = MAP_IMG_MODE[self.img_mode]
        else:
            assert callable(self.load_image_func), "Invalid `load_image_func`! Must be a callable function."

        # Load metadata
        self.df_metadata = load_noise_metadata(
            **metadata_kwargs,
        )


    def __len__(self):
        return len(self.df_metadata)


    def __getitem__(self, idx):
        row = self.df_metadata.iloc[idx]
        # Package return
        ret = {
            "id": row["id"],
            "video_id": row["video_id"],
            "img": None,
        }

        # Load image
        img_path = os.path.join(constants.CLEAN_DATA_DIR, row["path"])
        ret["img"] = self.load_image_func(img_path, **self.load_image_kwargs)

        # Transform only the foreground image
        if self.transform:
            ret["img"] = self.transform(ret["img"])

        return ret


    def get_labels(self):
        """
        Return the "view" labels for each image in the HocusPocusReal dataset

        Note
        ----
        This may be needed, if you're doing stochastic sampling from the dataset
        """
        return self.df_metadata["view"].tolist()


################################################################################
#                               Helper Functions                               #
################################################################################
def load_real_metadata(
        split=None,
        include_views=None,
        exclude_views=None,
        peds_only=False,
        separate_background=False,
    ):
    """
    Load metadata for HocusPocus Real dataset.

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
    key = "pocus_without_bg" if separate_background else "pocus_with_bg"
    data_dir = constants.DATASET_TO_DIR["clean"][key]

    # Get metadata file
    df_metadata = pd.read_csv(os.path.join(data_dir, "metadata", "metadata.csv"))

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
        background_dir = constants.DATASET_TO_DIR["clean"]["background"]
        df_metadata["background_path"] = df_metadata["video_id"].apply(
            lambda video_idx: os.path.join(background_dir, f"{video_idx}-background.png")
        )
        mask = ~df_metadata["background_removed"]
        df_metadata.loc[mask, "background_path"] = None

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
    data_dir = constants.DATASET_TO_DIR["clean"]["pocus_noise"]
    df_metadata = pd.read_csv(os.path.join(data_dir, "metadata", "metadata.csv"))

    # Filter for the split if specified
    if split:
        assert split in ["ood_train", "ood_val", "ood_test"], f"Invalid `split` ({split})! Must be one of (ood_train, ood_val, ood_test)"
        df_metadata = df_metadata[df_metadata["split"] == split]

    return df_metadata
