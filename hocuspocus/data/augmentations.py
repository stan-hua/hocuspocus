"""
augmentations.py

Descriptions: Contains utility functions to augment images with sampled background
              images
"""

# Standard libraries
import logging

# Non-standard libraries
import torch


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
