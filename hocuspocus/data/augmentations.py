"""
augmentations.py

Descriptions: Contains augmentations and transformations

Note
----
SquarePad - transformation to zero pad image to 1:1 aspect ratio
MixBackground - augmentation to shuffle and overlay backgrounds in batch of images
IgnoreEmptyRandomResizedCrop - augmentation to perform random crop in area 50% pixels >= 0
"""

# Standard libraries
import logging

# Non-standard libraries
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T


################################################################################
#                                  Constants                                   #
################################################################################
LOGGER = logging.getLogger(__name__)


################################################################################
#                                   Classes                                    #
################################################################################
class MixBackground(torch.nn.Module):
    """
    MixBackground class.

    Note
    ----
    Class interface much like torchvision.transforms
    """
    def __init__(self, shuffle=True, **mix_background_kwargs):

        """
        Initialize MixBackground instance.

        Parameters
        ----------
        shuffle : bool, optional
            If True, shuffle the background batch before overlaying it. Otherwise,
            use the order in which it was passed.
        **mix_background_kwargs
            Additional keyword arguments to pass to `mix_background`
        """
        super().__init__()
        self.mix_background_kwargs = mix_background_kwargs


    def forward(self, foreground_batch, background_batch):
        return mix_background(foreground_batch, background_batch, **self.mix_background_kwargs)


class SquarePad:
    """
    SquarePad class.

    Note
    ----
    Takes an image and pads it to a square
    """
    def __call__(self, image):
        # Get the dimensions of the image
        w, h = image.size()[:2]
        
        # Calculate the padding needed to make the image square
        max_wh = max(w, h)
        hp = (max_wh - w) // 2
        vp = (max_wh - h) // 2
        padding = (hp, vp, max_wh - w - hp, max_wh - h - vp)
        
        # Apply the padding
        return F.pad(image, padding, value=0)


class IgnoreEmptyRandomResizedCrop(T.RandomResizedCrop):
    """
    IgnoreEmptyRandomResizedCrop class.

    Note
    ----
    Attempts to find indexes in the image where at least half 
    """

    def __init__(self, *args, max_retries=10, dark_threshold=0, max_dark_prop=0.5, **kwargs):
        """
        Instantiate IgnoreEmptyRandomResizedCrop instance.

        Parameters
        ----------
        max_retries : int
            Number of times to try to find indexes before falling to whatever was chosen
        dark_threshold : int/float
            Pixel values below this number are considered dark pixels
        max_dark_prop : float
            Maximum proportion of pixels that can be dark before discarding
        """
        super().__init__(*args, **kwargs)
        self.max_retries = max_retries
        self.dark_threshold = dark_threshold
        self.max_dark_prop = max_dark_prop

    def forward(self, img):
        # Try 10 times before failing
        for _ in range(self.max_retries):
            i, j, h, w = self.get_params(img, self.scale, self.ratio)
            # Check if region is dark
            if not self.is_mostly_dark(img[i:i+h, j:j+w]):
                break

        cropped_img = T.functional.resized_crop(img, i, j, h, w, self.size, self.interpolation)
        if not self.is_mostly_dark(cropped_img):
            return cropped_img
        # If all retries fail, return the original image
        LOGGER.debug("[IgnoreEmptyRandomResizedCrop] Failed to identify sufficiently non-empty region! Using full image...")
        return img

    def is_mostly_dark(self, img):
        # Check if pixel values are below the dark_threshold
        # Calculate the proportion of dark pixels
        return (img <= self.dark_threshold).float().mean() >= self.max_dark_prop


################################################################################
#                                  Functions                                   #
################################################################################
def mix_background(foreground_batch, background_batch, threshold=0.5, shuffle=True):
    """
    Augment a batch of beamform images by shuffling the background batch and overlaying it.

    Parameters
    ----------
    foreground_batch : torch.Tensor
        Batch of foreground extracted beamform images (B, C, H, W).
    background_batch : torch.Tensor
        Batch of background text images (B, C, H, W).
    threshold : float, optional
        Threshold to create the binary mask for the background (default is 0.5).
    shuffle : bool, optional
        Whether to shuffle the background batch (default is True). If False,
        then simply overlaying the original background on top of the original
        image. However, it may be resized at this point

    Returns
    -------
    combined_batch : torch.Tensor
        Batch of combined images with shuffled background.
    """
    # Shuffle backgrounds between images, if specified
    if shuffle:
        indices = torch.randperm(background_batch.size(0))
        background_batch = background_batch[indices]

    # If the shapes don't match, assume it's at the channel level
    if foreground_batch.shape[1] != background_batch.shape[1]:
        # Add channel dimension, to attempt to resolve shape difference
        if len(background_batch.shape) == 3 and len(foreground_batch.shape) == 4:
            background_batch = background_batch.unsqueeze(1)
            LOGGER.debug("[MixBackground] Added channel dimension to background batch")

        # Raise error, if background shapes don't match
        if background_batch.shape != foreground_batch.shape:
            raise NotImplementedError(f"[MixBackground] Background batch shape {background_batch.shape} does not match foreground batch shape {foreground_batch.shape}")

    # Create a binary mask where the background text is present
    mask_batch = (background_batch > threshold).float()

    # Use the mask to combine the images
    combined_batch = foreground_batch * (1 - mask_batch) + background_batch * mask_batch

    return combined_batch
