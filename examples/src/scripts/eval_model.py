"""
eval_model.py

Description: Used to evaluate a trained model's performance on other view
             labeling datasets.
"""

# Standard libraries
import math
import json
import logging
import os
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field

# Non-standard libraries
import matplotlib.pyplot as plt
import numpy as np
import oodeel
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from fire import Fire
from oodeel.datasets import OODDataset
from sklearn import metrics as skmetrics
from torchvision.io import read_image
from tqdm import tqdm

# Custom libraries
from config import constants
from src.utils.data import load_data, dataset, utils as data_utils, viz_data
from src.utils.model import load_model


################################################################################
#                                Configuration                                 #
################################################################################
# Configure seaborn color palette
sns.set_palette("Paired")

# Add progress_apply to pandas
tqdm.pandas()

# Configure logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    stream=sys.stdout,
)


################################################################################
#                                  Constants                                   #
################################################################################
LOGGER = logging.getLogger(__name__)

# Flag to use GPU or not
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Plot theme (light/dark)
THEME = "dark"

# Flag to overwrite existing results
OVERWRITE_EXISTING = False

# Flag to use CometML logger, by default
# NOTE: Set to False, if you don't want to use Comet ML by default
DEFAULT_USE_COMET_ML = True

# Random seed
SEED = 42

# OOD Methods
OOD_METHODS = {
    # # 2017
    "MSP": oodeel.method.MLS(output_activation="softmax"),
    # # 2018
    # "ODIN": oodeel.method.ODIN(),
    "Mahalanobis": oodeel.method.Mahalanobis(eps=0.002),
    # 2019
    "Entropy": oodeel.method.Entropy(),

    # 2020
    # "Gram": oodeel.method.Gram(),
    "Energy": oodeel.method.Energy(),
    # 2022
    "MLS": oodeel.method.MLS(),
    "DKNN": oodeel.method.DKNN(nearest=50),     # requires features & ID data
    "VIM": oodeel.method.VIM(princ_dims=500),   # requires features & ID data
    # 2023
    "GEN": oodeel.method.GEN(),
    "SHE": oodeel.method.SHE(),                 # requires features & ID data
    "RMDS": oodeel.method.RMDS(),
}


################################################################################
#                                   Classes                                    #
################################################################################
@dataclass(unsafe_hash=True)
class EvalHparams:
    """
    Class for evaluation hyperparameters, and storing intermediate data
    """
    task : str = None                # Task to perform (infer/analyze)

    # Experiment specific
    exp_name : str = ""                 # Name of training run
    ckpt_option : str = "best"          # Checkpoint to use (last or best val)
    model_dir : str = ""

    ############################################################################
    #                              Inference                                   #
    ############################################################################
    exp_hparams : dict = field(default_factory=lambda: {})      # Experiment hyperparameters
    data_hparams : dict = field(default_factory=lambda: {})     # Evaluation hyperparameters
    dset : str = "vindr_pcxr"                           # Datasets to evaluate
    split : str = ""                                # Splits for datasets to evaluate
    use_comet_logger : bool = DEFAULT_USE_COMET_ML      # Log to CometML if True

    # Flags
    overwrite_existing : bool = OVERWRITE_EXISTING  # If True, overwrite existing predictions
    ############################################################################
    #                                  Evaluation                              #
    ############################################################################
    # If inferring/evaluating over multiple datasets/splits
    dsets : list = field(default_factory=lambda: [])
    splits : list = field(default_factory=lambda: [])
    curr_idx : int = 0
    # Number of datasets-splits to infer/evaluate over
    num_iters : int = -1

    # Saved predictions ((dset, split) to preds)
    df_pred : pd.DataFrame = None
    dset_split_to_preds : dict = field(default_factory=lambda: {})

    # Domain adaptation arguments
    # 1. HistogramMatching blend ratio. If > 0, perform histogram matching
    transform_hm_blend_ratio : float = 0.0 


    def incr_dset_and_split(self):
        """
        If multiple datasets and splits provided, initialize or increment
        dataset or split chosen.

        Returns
        -------
        bool
            True if a new dset/split was set, and False, if there are no more
            to iterate over
        """
        # Assert that dsets/dset is specified
        assert ((self.dsets and self.splits) or (self.dset and self.split)), \
            "(`dsets` and `splits`) or (`dset` and `split`) must be specified!"

        # If only dset and split specified, set dsets/splits for next logic
        # NOTE: Only occurs on first call
        if (self.dset and self.split) and not (self.dsets and self.splits):
            self.dsets = [self.dset]
            self.splits = [self.split]
            self.curr_idx += 1
            return True

        # Early return, if no more iterations possible
        self.num_iters = max(len(self.dsets), len(self.splits))
        if self.curr_idx >= self.num_iters:
            return False

        # Broadcast when one of dsets/splits is 1 and the other isn't
        if self.num_iters > len(self.splits) and len(self.splits) == 1:
            self.splits = self.num_iters * self.splits
        elif self.num_iters > len(self.dsets) and len(self.dsets) == 1:
            self.dsets = self.num_iters * self.dsets
        assert len(self.dsets) == len(self.splits), \
            f"Mismatched dsets/splits! dsets: {self.dsets}, splits: {self.splits}"

        # Set new dataset and split
        self.dset = self.dsets[self.curr_idx]
        self.split = self.splits[self.curr_idx]

        # Update hyperparameters
        self.load_hyperparameters()

        # Increment index
        self.curr_idx += 1


    def __post_init__(self):
        """
        Perform task specified in hyperparameters
        """
        # Early return, if task is false-y
        if not self.task:
            return

        # Ensure that task is valid
        task_to_func = {
            "infer": infer_dset,
            "check_adult_vs_child": eval_are_children_over_predicted_single,
        }
        assert self.task in task_to_func, f"Invalid task: {self.task}! Valid tasks: {list(task_to_func.keys())}"

        # Iterate over `dset` and `split` pairs
        while self.incr_dset_and_split():
            # Validate hyperparameters for task
            task_to_validate = {
                "infer": self.validate_for_inference,
                "analyze": self.validate_for_evaluation,
                "check_adult_vs_child": self.validate_for_evaluation,
            }
            LOGGER.info(f"[Task `{self.task}`] Validating input...")
            task_to_validate[self.task]()
            LOGGER.info(f"[Task `{self.task}`] Validating input...DONE")

            # Perform task
            LOGGER.info(f"[Task `{self.task}`] Performing task...")
            task_to_func[self.task](self)
            LOGGER.info(f"[Task `{self.task}`] Performing task...DONE")


    ############################################################################
    #                       Dictionary-Like Methods                            #
    ############################################################################
    def __getitem__(self, key):
        return getattr(self, key)


    def __setitem__(self, key, value):
        return setattr(self, key, value)


    ############################################################################
    #                          Validation Methods                              #
    ############################################################################
    def validate_for_inference(self):
        """
        Validate hyperparameters are valid to perform inference
        """
        attr_list = ["exp_name", "ckpt_option", "dset", "split"]
        invalid_attrs = [attr for attr in attr_list if not getattr(self, attr)]
        if invalid_attrs:
            invalid_attr_vals = {attr: getattr(self, attr) for attr in invalid_attrs}
            raise ValueError(f"Insufficient parameters for inference! See: {invalid_attr_vals}")


    def validate_for_evaluation(self):
        """
        Validate hyperparameters are valid to perform evaluation
        """
        attr_list = ["exp_name", "ckpt_option", "dset", "split"]
        invalid_attrs = [attr for attr in attr_list if not getattr(self, attr)]
        if invalid_attrs:
            invalid_attr_vals = {attr: getattr(self, attr) for attr in invalid_attrs}
            raise ValueError(f"Insufficient parameters for evaluation! See: {invalid_attr_vals}")

        # Load hyperparameters
        self.load_hyperparameters()

        # Load predictions
        self.preload_inference()


    ############################################################################
    #                           Helper Functions                               #
    ############################################################################
    def preload_inference(self, dset=None, split=None):
        """
        Load predictions from inference.

        Parameters
        ----------
        dset : str
            Dataset to load predictions for. If not provided, uses `self.dset`
        split : str
            Split to load predictions for. If not provided, uses `self.split`
        """
        dset = dset or self.dset
        split = split or self.split
        assert dset and split, "`dset` and `split` must be specified in the class or provided to the function!"

        # Early return, if predictions are already in cache
        key = (dset, split)
        if key in self.dset_split_to_preds:
            self.df_pred = self.dset_split_to_preds[key]

        # Temporarily set dset/split
        orig_dset, orig_split = self.dset, self.split
        self.dset, self.split = dset, split

        # Load predictions for dset/split
        save_path = create_save_path_inference(self)
        assert os.path.exists(save_path), f"Inference doesn't exist for dset ({dset}) and split ({split}). Expected path: {save_path}"
        self.df_pred = pd.read_csv(save_path)
        self.df_pred = self.process_inference(dset, self.df_pred)
        self.dset_split_to_preds[key] = self.df_pred

        # Reset dset/split
        self.dset, self.split = orig_dset, orig_split


    def process_inference(self, dset, df_pred):
        """
        Processes the predictions for a given dataset and split.

        Parameters
        ----------
        dset : str
            Dataset to process predictions for
        df_pred : pd.DataFrame
            DataFrame of predictions

        Returns
        -------
        pd.DataFrame
            Processed DataFrame of predictions
        """
        df_pred = data_utils.filter_metadata(dset, df_pred)
        return df_pred


    def load_hyperparameters(self):
        """
        Load hyperparameters from training run, and update hyperparameters
        for specific dataset and split.
        """
        # Get experiment hyperparameters
        self.model_dir = load_model.get_exp_dir(self.exp_name)
        self.exp_hparams = load_model.get_hyperparameters(self.model_dir)

        # Overwrite hyperparameters (changes `dset` used in training)
        # NOTE: Used only so that DataModule loads new dset/split instead of
        #       one used during training
        overwrite_hparams = load_data.create_eval_hparams(self.dset)
        self.data_hparams = deepcopy(self.exp_hparams)
        self.data_hparams.update(overwrite_hparams)

        # If Histogram Matching specified, modify experiment hyperparameters
        if self.transform_hm_blend_ratio > 0:
            LOGGER.info("[Hyperparameter Loading] Adding HistogramMatching parameters!")
            self.exp_hparams.update({
                "transform_hm": True,
                "transform_hm_src_dset": self.exp_hparams["dset"],
                "transform_hm_blend_ratio": self.transform_hm_blend_ratio,
            })


################################################################################
#                             Inference - Related                              #
################################################################################
@torch.no_grad()
def predict_on_images(model, img_paths, hparams=None, labels=None, idx_to_label=None):
    """
    Perform inference on a list of images using a pre-trained model.

    Parameters
    ----------
    model : torch.nn.Module
        Pre-trained model to use for inference
    img_paths : list
        List of paths to images to perform inference on
    hparams : dict, optional
        Hyperparameters used to train model, by default {}
    labels : list, optional
        List of labels corresponding to images in `img_paths`, by default None
    idx_to_label : dict, optional
        Optional dictionary to map label indices to label names, by default {}

    Returns
    -------
    pd.DataFrame
        Table containing predictions, probabilities, and losses for each image
    """
    hparams = hparams or {}
    idx_to_label = idx_to_label or {}

    # Set to evaluation mode
    model.eval()
    model = model.to(DEVICE)

    # Prepare dictionary to accumulate results
    accum_ret = {
        "pred": [],
        "prob": [],
        "out": [],
        "loss": [],
        "class_probs": []
    }

    # Predict on each images one-by-one
    for idx, img_path in tqdm(enumerate(img_paths)):
        # Load image
        img = load_image(img_path, hparams.get("img_mode", 3)).to(DEVICE)
        img = img.unsqueeze(0)

        # Perform inference
        out = model(img)

        # Compute loss, if label provided
        # NOTE: Encoded label must be >= 0
        loss = None
        if labels and labels[idx] >= 0:
            label = torch.tensor([labels[idx]], dtype=int, device=out.device)
            loss = round(float(F.cross_entropy(out, label).detach().cpu().item()), 4)
        accum_ret["loss"].append(loss)

        # Store logits / probabilities / prediction
        for key, val in extract_predictions_from_logits(out, idx_to_label).items():
            accum_ret[key].append(val)

    # Pack into dataframe
    df_preds = pd.DataFrame(accum_ret)

    # Remove columns with all NA
    df_preds = df_preds.dropna(axis=1, how="all")

    return df_preds


@torch.no_grad()
def predict_with_dataset(model, dataset, idx_to_label=None):
    """
    Perform inference on a list of images using a pre-trained model.

    Parameters
    ----------
    model : torch.nn.Module
        Pre-trained model to use for inference
    dataset : dataset.ViewDatasetDataFrame
        Chest x-ray dataset used to load data
    idx_to_label : dict, optional
        Dictionary mapping label indices to label names, by default {}

    Returns
    -------
    pd.DataFrame
        Table containing predictions, probabilities, and losses for each image
    """
    idx_to_label = idx_to_label or {}

    # Set to evaluation mode
    model.eval()
    model = model.to(DEVICE)

    # Prepare dictionary to accumulate results
    accum_ret = {
        "pred": [],
        "prob": [],
        "out": [],
        "loss": [],
        "class_probs": []
    }

    # Predict on each images one-by-one
    num_images = len(dataset)
    for idx in tqdm(range(num_images)):
        data_batch = dataset[idx]
        img = data_batch["img"]
        label = data_batch["label"]

        # Perform inference
        img = img.unsqueeze(0).to(DEVICE)
        out = model(img)

        # Compute loss
        # NOTE: A label of <0 indicates missing label
        loss = None
        if label >= 0:
            label = torch.tensor([label], dtype=int, device=out.device)
            loss = round(float(F.cross_entropy(out, label).detach().cpu().item()), 4)
        accum_ret["loss"].append(loss)

        # Store logits / probabilities / prediction
        for key, val in extract_predictions_from_logits(out, idx_to_label).items():
            accum_ret[key].append(val)

    # Pack into dataframe
    df_preds = pd.DataFrame(accum_ret)

    # Remove columns with all NA
    df_preds = df_preds.dropna(axis=1, how="all")

    return df_preds


def compute_ood_scores(model, test_dataset, train_dataset=None, batch_size=128):
    """
    Evaluate OOD detection performance of a pre-trained model on a test dataset.

    Parameters
    ----------
    model : torch.nn.Module
        Pre-trained model to evaluate
    test_dataset : dataset.ViewDatasetDataFrame
        Test dataset to evaluate on
    train_dataset : dataset.ViewDatasetDataFrame, optional
        Training dataset to fit OOD methods with, by default None
    batch_size : int, optional
        Batch size to use for evaluation, by default 128

    Returns
    -------
    dict
        Mapping of OOD method name to OOD scores on the test dataset
    """
    #  Prepare datasets
    ds_train = None
    ood_dset_kwargs = {"backend": "torch", "input_key": "img"}
    if train_dataset is not None:
        ds_train = OODDataset(train_dataset, **ood_dset_kwargs).prepare(batch_size=batch_size, shuffle=True)
    ds_test = OODDataset(test_dataset, **ood_dset_kwargs).prepare(batch_size=batch_size)

    # Store OOD scores for each OOD method
    method_to_scores = {}
    for ood_name, ood_method_obj in OOD_METHODS.items():
        ood_kwargs = {}
        if ood_name in ["Mahalanobis", "DKNN", "VIM"]:
            ood_kwargs["feature_layers_id"] = [-2]
            ood_kwargs["fit_dataset"] = ds_train
        elif ood_name == "SHE":
            assert "ConvNeXt" in model.__class__.__name__, "[OOD Eval] SHE only support ConvNeXT for now"
            # NOTE: Can extend to specify for different model types
            ood_kwargs["feature_layers_id"] = [
                "stages.0.blocks.2.conv_dw",
                "stages.1.blocks.2.conv_dw",
                "stages.2.blocks.26.conv_dw",
                "stages.3.blocks.2.conv_dw",
            ]
            ood_kwargs["fit_dataset"] = ds_train

        # Fit OOD method (i.e., pre-compute ID features if needed for OOD detection)
        ood_method_obj.fit(model, **ood_kwargs)

        # Compute OOD scores
        scores, _ = ood_method_obj.score(ds_test)
        method_to_scores["ood-" + ood_name.lower()] = scores

    return method_to_scores


################################################################################
#                              Specific Questions                              #
################################################################################
def eval_are_children_over_predicted_single(eval_hparams: EvalHparams):
    """
    Evaluates if children are over-predicted on model calibrated on test set.

    Parameters
    ----------
    eval_hparams : EvalHparams
        Stores evaluation hyperparameters and predictions
    """
    # Ensure all datasets and splits are loaded
    dsets = ["vindr_cxr", "nih_cxr18", "padchest", "chexbert"]
    dset_to_fpr = defaultdict(dict)
    for curr_dset in dsets:
        curr_split = "test_healthy_adult"
        fpr, df_calib_counts = load_fpr_after_calibration(curr_dset, curr_split, eval_hparams=eval_hparams)
        dset_to_fpr[curr_dset][curr_split] = fpr
        # Plot FPR by age bins
        plot_fpr_after_calibration(eval_hparams, df_calib_counts, curr_dset, curr_split)
        # Plot age histogram
        plot_age_histograms(eval_hparams, curr_dset, curr_split)

    # Plot FPR for the following datasets
    peds_dset_splits = [("vindr_pcxr", "test")] # ("nih_cxr18", "test_peds"), ("padchest", "test_peds")
    for curr_dset, curr_split in peds_dset_splits:
        # Compute FPR
        fpr, df_calib_counts = load_fpr_after_calibration(curr_dset, curr_split, eval_hparams=eval_hparams)
        dset_to_fpr[curr_dset][curr_split] = fpr
        # Plot FPR by age bins
        plot_fpr_after_calibration(eval_hparams, df_calib_counts, curr_dset, curr_split)
        # Plot age histogram
        plot_age_histograms(eval_hparams, curr_dset, curr_split)

    # Store FPRs for all datasets and splits
    save_fpr = os.path.join(constants.DIR_FINDINGS, eval_hparams["exp_name"], "fpr.json")
    with open(save_fpr, "w") as handler:
        json.dump(dict(dset_to_fpr), handler, indent=4)

    return dset_to_fpr


################################################################################
#                               Helper Functions                               #
################################################################################
def load_image(img_path, img_mode=3):
    """
    Load image as tensor or numpy

    Parameters
    ----------
    img_path : str
        Path to image
    img_mode : int, optional
        Image mode, by default 3

    Returns
    -------
    torch.Tensor
        Image
    """
    # Load image
    img_mode = "RGB" if img_mode == 3 else "GRAY"
    img = read_image(img_path, mode=img_mode)
    img = img.to(torch.float32)
    return img


def create_save_dir_inference(eval_hparams: EvalHparams):
    """
    Create directory to save dset predictions, based on experiment name and
    keyword arguments

    Parameters
    ----------
    eval_hparams : EvalHparams
        Experiment evaluation hyperparameters

    Returns
    -------
    str
        Expected directory to save dset predictions
    """
    for param in ["exp_name", "dset", "split"]:
        assert eval_hparams[param], f"`{param}` must be specified in the EvalHparams class! Found: {eval_hparams[param]}"

    # Change base directory if using test-time adaptations
    dir_inference = create_base_save_dir(constants.DIR_INFERENCE, eval_hparams)

    # Create inference directory path
    base_save_dir = os.path.join(
        dir_inference,
        eval_hparams["exp_name"],
        eval_hparams["dset"],
        eval_hparams["split"],
    )

    # Add subdirectory based on additional params
    additional_params = ["ckpt_option"]
    subdir_name = "_".join([
        eval_hparams[param] for param in additional_params if eval_hparams[param]
    ])

    # Create save directory
    save_dir = os.path.join(base_save_dir, subdir_name)
    os.makedirs(save_dir, exist_ok=True)

    return save_dir


def create_save_path_inference(eval_hparams: EvalHparams):
    """
    Create file path to dset predictions, based on experiment name and keyword
    arguments

    Parameters
    ----------
    eval_hparams : EvalHparams
        Experiment evaluation hyperparameters

    Returns
    -------
    str
        Expected path to dset predictions
    """
    # Create inference directory path
    save_dir = create_save_dir_inference(eval_hparams)

    # Create path to predictions
    save_path = os.path.join(save_dir, "predictions.csv")
    return save_path


def create_save_dir_findings(eval_hparams: EvalHparams, **overwrite_kwargs):
    """
    Creates a directory path for saving findings based on experiment parameters.

    Parameters
    ----------
    eval_hparams : EvalHparams
        Evaluation hyperparameters containing experiment details.
    **overwrite_kwargs : dict, optional
        Keyword arguments to overwrite default hyperparameters such as
        experiment name, dataset, and split.

    Returns
    -------
    str
        Path to the directory where findings should be saved.
    """
    # Specify base directory
    dir_base = create_base_save_dir(constants.DIR_FINDINGS, eval_hparams, **overwrite_kwargs)

    # Get parameters provided through keyword arguments then EvalHparams
    exp_name = overwrite_kwargs.get("exp_name", eval_hparams["exp_name"])
    dset = overwrite_kwargs.get("dset", eval_hparams["dset"])
    split = overwrite_kwargs.get("split", eval_hparams["split"])

    # Create save directory
    save_dir = os.path.join(dir_base, exp_name, dset, split)
    os.makedirs(save_dir, exist_ok=True)

    return save_dir


def create_save_dir_findings_peds_vs_adult(**kwargs):
    """
    Creates a directory path specifically for saving findings related to
    pediatric versus adult CXR evaluations.

    Parameters
    ----------
    **kwargs : dict, optional
        Keyword arguments to pass into `create_base_save_dir`

    Returns
    -------
    str
        Path to the `PedsVsAdult_CXR` findings directory
    """
    base_dir = create_base_save_dir(constants.DIR_FINDINGS, **kwargs)
    save_dir = os.path.join(base_dir, "PedsVsAdult_CXR")
    os.makedirs(save_dir, exist_ok=True)
    return save_dir


def create_base_save_dir(dir_base=constants.DIR_FINDINGS, eval_hparams: EvalHparams = None, **overwrite_kwargs):
    """
    Creates base directory path for saving findings.

    Note
    ----
    This is to allow for saving of test-time adaptation in different directories

    Parameters
    ----------
    dir_base : str, optional
        Base directory path, by default constants.DIR_FINDINGS
    eval_hparams : EvalHparams, optional
        Evaluation hyperparameters containing experiment details.
    **overwrite_kwargs : dict, optional
        Keyword arguments to overwrite default hyperparameters such as
        experiment name, dataset, and split.

    Returns
    -------
    str
        Path to the directory where findings should be saved.
    """
    # CASE 1: Using a domain adaptation transform
    # 1. Get HistogramMatching parameters
    blend_ratio = overwrite_kwargs.get("transform_hm_blend_ratio")
    if blend_ratio is None and eval_hparams is not None:
        blend_ratio = eval_hparams["transform_hm_blend_ratio"]
    # 2. If using HistogramMatching, then create subdirectory
    if blend_ratio:
        dir_base = os.path.join(dir_base, f"hm-{blend_ratio}")

    return dir_base


def scale_and_round(x, factor=100, num_places=2):
    """
    Scale and round if value is an integer or float.

    Parameters
    ----------
    x : Any
        Any object
    factor : int
        Factor to multiply by
    num_places : int
        Number of decimals to round
    """
    if not isinstance(x, (int, float)):
        return x
    x = round(factor * x, num_places)
    return x


def bootstrap_metric(df_pred,
                     metric_func=skmetrics.accuracy_score,
                     label_col="label", pred_col="pred",
                     alpha=0.05,
                     n_bootstrap=12000,
                     seed=SEED):
    """
    Perform BCa bootstrap on table of predictions to calculate metric with a
    bootstrapped confidence interval.

    Parameters
    ----------
    df_pred : pandas.DataFrame
        Model predictions. Each row contains a label,
        prediction, and other patient and sequence-related metadata.
    metric_func : function, optional
        Reference to function that can be used to calculate a metric given the
        (label, predictions), by default sklearn.metrics.accuracy_score
    label_col : str, optional
        Name of label column, by default "label"
    pred_col : str, optional
        Name of label column, by default "pred"
    alpha : float, optional
        Desired significance level, by default 0.05
    n_bootstrap : int, optional
        Sample size for each bootstrap iteration
    seed : int, optional
        Random seed

    Returns
    -------
    tuple of (exact, (lower_bound, upper_bound))
        Output of `func` with 95% confidence interval ends
    """
    # Late import to prevent unnecessary
    try:
        from arch.bootstrap import IIDBootstrap
    except ImportError:
        raise ImportError("Missing `arch` dependency! Please install via `pip install arch`")

    # Calculate exact point metric
    # NOTE: Assumes function takes in (label, pred)
    exact_metric = round(metric_func(df_pred[label_col], df_pred[pred_col]), 4)

    # Initialize bootstrap
    bootstrap = IIDBootstrap(
        df_pred[label_col], df_pred[pred_col],
        seed=seed)

    try:
        # Calculate empirical CI bounds
        ci_bounds = bootstrap.conf_int(
            func=metric_func,
            reps=n_bootstrap,
            method="bca",
            size=1-alpha,
            tail="two").flatten()
        # Round to 4 decimal places
        ci_bounds = np.round(ci_bounds, 4)
    except RuntimeError: # NOTE: May occur if all labels are predicted correctly
        print("Failed to compute confidence interval! Returning exact metric.")
        ci_bounds = (exact_metric, exact_metric)

    return exact_metric, tuple(ci_bounds)


def compute_thresholds(class_probs, encoded_labels, metric="f1"):
    """
    Compute probability threshold that maximizes the F1 score

    Note
    ----
    This is typically run on a validation set 

    Parameters
    ----------
    class_probs : np.array
        Array of (num_samples, num_classes) with predicted probabilities
    encoded_labels : np.array
        Array of integer encoded label (num_samples,)
    metric : str, optional
        Metric to maximize, by default "f1"

    Returns
    -------
    list
        List of probability thresholds for each class
    """
    # Assert on supported metrics
    # NOTE: In the future, support more metrics
    supported_metrics = ["f1", "youden", "sensitivity/tpr/recall", "specificity/tnr", "precision/ppv"]
    if metric not in supported_metrics:
        raise RuntimeError(f"Metric `{metric}` not supported! Valid: {supported_metrics}")

    # Ensure class probabilities sum up to 1
    class_probs = class_probs / class_probs.sum(axis=1).reshape(-1, 1)
    num_classes = class_probs.shape[1]

    # Loop through each class
    best_thresholds = {}
    for i in range(num_classes):
        # Find the best threshold (example: maximizing F1 score)
        if metric in ["f1", "precision/ppv"]:
            precision, recall, pr_thresholds = skmetrics.precision_recall_curve(encoded_labels == i, class_probs[:, i])
            f1_scores = 2 * (precision * recall) / (precision + recall)
            metric_to_score = {"f1": f1_scores, "precision/ppv": precision}
        elif metric in ["youden", "sensitivity", "specificity"]:
            fpr, fnr, pr_thresholds = skmetrics.det_curve(encoded_labels == i, class_probs[:, i])
            tpr = 1 - fnr
            tnr = 1 - fpr
            metric_to_score = {"youden": tpr + tnr - 1, "sensitivity": tpr, "specificity": tnr}
        else:
            raise RuntimeError(f"Metric `{metric}` not supported! Valid: {supported_metrics}")

        # Get best probability threshold
        chosen_metric = metric_to_score[metric]
        best_threshold = pr_thresholds[chosen_metric.argmax()]
        best_thresholds[i] = round(best_threshold, 4)

    return [best_thresholds[i] for i in range(num_classes)]


def extract_predictions_from_logits(out, idx_to_label=None):
    """
    Extract predictions and probabilities from model logits.

    Parameters
    ----------
    out : torch.Tensor
        Logits output from a model for a batch of samples.
    idx_to_label : dict, optional
        Optional dictionary mapping label indices to label names

    Returns
    -------
    dict
        Dictionary containing:
        - "class_probs": JSON string of per-class probabilities for each sample.
        - "prob": Probability of the predicted class for each sample.
        - "out": Maximum activation value from the logits for each sample.
        - "pred": Name of the predicted class for each sample.
    """
    idx_to_label = idx_to_label or {}
    accum_ret = {}

    # Get index of predicted label
    pred = torch.argmax(out, dim=1)
    pred = int(pred.detach().cpu())

    # Convert to probabilities
    prob = F.softmax(out, dim=1)
    prob_numpy = prob.detach().cpu().numpy().flatten()
    # Store per-class probabilities
    accum_ret["class_probs"] = json.dumps([round(i, 4) for i in prob_numpy.tolist()])
    # Get probability of largest class
    accum_ret["prob"] = round(prob_numpy.max(), 4)

    # Get maximum activation
    out = round(float(out.max().detach().cpu()), 4)
    accum_ret["out"] = out

    # Convert from encoded label to label name
    pred_label = idx_to_label.get(pred, pred)
    accum_ret["pred"] = pred_label

    return accum_ret


################################################################################
#                                  Main Flows                                  #
################################################################################
def infer_dset(eval_hparams: EvalHparams):
    """
    Perform inference on dset, and saves results

    Parameters
    ----------
    eval_hparams : EvalHparams
        Experiment evaluation hyperparameters
    """
    # Validate hyperparameters
    eval_hparams.validate_for_inference()

    # Load hyperparameters
    eval_hparams.load_hyperparameters()

    # 0. Create path to save predictions
    pred_save_path = create_save_path_inference(eval_hparams)
    # Early return, if prediction already made
    if os.path.isfile(pred_save_path) and not eval_hparams["overwrite_existing"]:
        return

    ############################################################################
    #                              Load Model                                  #
    ############################################################################
    # Get experiment hyperparameters
    exp_hparams = eval_hparams["exp_hparams"]

    # Load existing model
    model = load_model.load_pretrained_model(
        model_dir=eval_hparams["model_dir"],
        hparams=exp_hparams,
        ckpt_option=eval_hparams["ckpt_option"],
    )

    ############################################################################
    #                              Load Data                                   #
    ############################################################################
    # Load metadata
    # 1. Get training metadata
    # NOTE: Need to perform split in data module
    dm = dataset.CXRDataModule(eval_hparams["data_hparams"])
    dm.setup()
    df_train = dm.df_train

    # 2. Get evaluation split
    # CASE 1: Dataset is the same as in training
    if exp_hparams["dset"] == eval_hparams["dset"]:
        df_split = dm.filter_metadata(dset=eval_hparams["dset"], split=eval_hparams["split"])
        if len(df_split) == 0:
            assert False, "Unexpected error! Filtered metadata is empty..."
    # CASE 2: Dataset is different from the one in training
    else:
        # Load metadata
        # NOTE: When doing inference, do not filter negatives by default
        df_split = dataset.load_metadata(
            dset=eval_hparams["dset"],
            label_col=exp_hparams["label_col"],
            filter_negative=False,
        )
        # Filter on split
        df_split = df_split[df_split["split"] == eval_hparams["split"]]

    # Reset index
    df_split = df_split.reset_index(drop=True)
    # Add temporary label column
    label_col = exp_hparams["label_col"]
    if label_col not in df_split.columns:
        LOGGER.info(
            f"[Infer] Dset `{eval_hparams['dset']}` is missing label columns "
            f"`{label_col}`! Inserting placeholder..."
        )
        df_split[label_col] = -1.

    # Define CXR dataset to load data
    train_dataset = dataset.ViewDatasetDataFrame(df_train, exp_hparams)
    infer_dataset = dataset.ViewDatasetDataFrame(df_split, exp_hparams)

    # Store model predictions
    df_preds = predict_with_dataset(model, dataset)
    df_split = pd.concat([df_split, df_preds], axis=1)

    # Compute OOD scores
    df_ood_scores = pd.DataFrame(compute_ood_scores(model, infer_dataset, train_dataset))
    df_split = pd.concat([df_split, df_ood_scores], axis=1)

    # Save predictions
    df_split.to_csv(pred_save_path, index=False)


################################################################################
#                                User Interface                                #
################################################################################
if __name__ == "__main__":
    Fire({
        "main": EvalHparams,
        "check_adult_fpr_same": eval_are_adults_over_predicted_same_source,
        "check_adult_fpr_diff": eval_are_adults_over_predicted_different_source,
        "check_child_fpr": eval_are_children_over_predicted_vindr_pcxr,
        "impact_of_hm": eval_impact_of_histogram_matching_on_vindr_pcxr,
    })
