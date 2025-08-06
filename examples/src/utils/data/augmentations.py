"""
augmentations.py

Description: Contains PyTorch image augmentations
"""

# Standard libraries
import logging

# Non-standard libraries
import numpy as np
import torch.nn.functional as F
import torchvision.transforms.v2 as T


################################################################################
#                                  Constants                                   #
################################################################################
LOGGER = logging.getLogger(__name__)


################################################################################
#                               Transformations                                #
################################################################################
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
        return img

    def is_mostly_dark(self, img):
        # Check if pixel values are below the dark_threshold
        # Calculate the proportion of dark pixels
        return (img <= self.dark_threshold).float().mean() >= self.max_dark_prop


class SpeckleNoise:
    """
    Add multiplicative speckle noise to an image.
    
    This transform simulates speckle noise, which is common in ultrasound
    images, by multiplying the image with a random noise distribution.
    
    Parameters
    ----------
    variance : float
        The variance of the uniform noise distribution. A higher value results
        in more intense noise.
    """

    def __init__(self, variance=0.1):
        if not isinstance(variance, (float, int)):
            raise TypeError("Variance should be a float or int.")
        if variance < 0:
            raise ValueError("Variance should be a non-negative number.")
            
        self.variance = variance


    def __call__(self, img):
        """
        Parameters
        ----------
        img : PIL.Image or torch.Tensor
            Image to be transformed

        Returns
        -------
        PIL.Image or torch.Tensor
            Transformed image
        """
        # Create warning if image pixel value exceeds 1
        if img.max() > 1:
            LOGGER.warning(f"[SpeckleNoise] Assumes images are between [0,1]! Found: {img.max()}. Ignoring...")

        if isinstance(img, torch.Tensor):
            noise = torch.rand_like(img) * self.variance
            noisy_img = img + img * noise
            return torch.clamp(noisy_img, 0, 1)
        elif isinstance(img, np.ndarray):
            noise = np.random.uniform(0, 1, img.shape) * self.variance
            noisy_img = img + img * noise
            return np.clip(noisy_img, 0, 1)
        else:
            img_tensor = F.to_tensor(img)
            noise = torch.rand_like(img_tensor) * self.variance
            noisy_img_tensor = img_tensor + img_tensor * noise
            noisy_img_tensor = torch.clamp(noisy_img_tensor, 0, 1)
            return F.to_pil_image(noisy_img_tensor)


    def __repr__(self):
        return self.__class__.__name__ + '(variance={0})'.format(self.variance)
