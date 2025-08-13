"""
eval_model.py

Description: Used to evaluate a trained model's performance on other view
             labeling datasets.
"""

# Standard libraries
import ast
import gc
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
import pandas as pd
import seaborn as sns
import torch
import torchvision.transforms.v2 as T
import torch.nn.functional as F
from fire import Fire
from oodeel.methods import *
from oodeel.datasets import load_data_handler
from oodeel.eval.metrics import bench_metrics
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import bootstrap
from sklearn import metrics as skmetrics
from torchvision.io import read_image
from tqdm import tqdm

# Custom libraries
from config import constants
from src.utils.data import load_data, dataset, utils as data_utils, viz_utils
from src.utils.data.augmentations import SpeckleNoise
from src.utils.model import load_model

# Load HocusPOCUS library
sys.path.append(os.path.dirname(constants.DIR_PROJECT))
from hocuspocus_ood import HocusPocusDataset, load_hocuspocus_metadata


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
    # Logit-Based Methods
    "ODIN": ODIN(),
    # "Gram": Gram(),
    "MSP": MLS(output_activation="softmax"),
    "Entropy": Entropy(),
    "Energy": Energy(),
    "MLS": MLS(),
    "GEN": GEN(),

    # Feature-Based Methods
    "Mahalanobis": Mahalanobis(eps=0.002),  # requires features & ID data
    "DKNN": DKNN(nearest=50),     # requires features & ID data
    "VIM": VIM(princ_dims=500),   # requires features & ID data
    "SHE": SHE(),                   # requires features & ID data
    "RMDS": RMDS(),                 # requires features & ID data
}

OOD_LOGIT_COLS = ["ood-msp", "ood-entropy", "ood-energy", "ood-mls", "ood-gen"]
OOD_FEATURE_COLS = ["ood-mahalanobis", "ood-dknn", "ood-vim", "ood-rmds"]
OOD_COLS = OOD_LOGIT_COLS + OOD_FEATURE_COLS

# Findings subdirectory for OOD method specific results
DIR_FINDINGS_OOD = os.path.join(constants.DIR_FINDINGS, "by_ood_method")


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
    dset : str = "hocuspocus_atlas_without_bg"                  # Datasets to evaluate
    split : str = ""                                # Splits for datasets to evaluate
    use_comet_logger : bool = DEFAULT_USE_COMET_ML      # Log to CometML if True

    # Flags
    overwrite_existing : bool = OVERWRITE_EXISTING  # If True, overwrite existing predictions
    noise : float = 0                   # Variance when simulating noise (low=0.1, medium=0.3, high=0.5)
    blur : float = 0                    # Sigma parameter for Gaussian blur (low=1, medium=3, high=5)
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
        }
        assert self.task in task_to_func, f"Invalid task: {self.task}! Valid tasks: {list(task_to_func.keys())}"

        # Iterate over `dset` and `split` pairs
        while self.incr_dset_and_split():
            # Validate hyperparameters for task
            task_to_validate = {
                "infer": self.validate_for_inference,
                "analyze": self.validate_for_evaluation,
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
    def get_predictions(self, dset=None, split=None):
        """
        Load predictions for dset and split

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

        self.preload_inference(dset=dset, split=split)
        return self.df_pred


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
        # NOTE: Perform dataset-specific filtering, if implemented
        df_pred = data_utils.filter_metadata(dset, df_pred)

        # If knee dataset, remove side from view label
        if dset == "adult_knee" and df_pred["view"].str.startswith("left ").any():
            df_pred["view"] = df_pred["view"].map(
                lambda x: " ".join(x.split(" ")[1:])
                if x.startswith("left ") or x.startswith("right ")
                else x
            )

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
        self.data_hparams = deepcopy(self.exp_hparams)
        if self.dset and self.dset != self.exp_hparams["dset"]:
            overwrite_hparams = load_data.create_eval_hparams(self.dset)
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
        "class_probs": []
    }

    # Predict on each images one-by-one
    for idx, img_path in tqdm(enumerate(img_paths)):
        # Load image
        img = load_image(img_path, hparams.get("img_mode", 3)).to(DEVICE)
        img = img.unsqueeze(0)

        # Perform inference
        out = model(img)

        # Store logits / probabilities / prediction
        for key, val in extract_predictions_from_logits(out, idx_to_label).items():
            accum_ret[key].append(val)

    # Pack into dataframe
    df_preds = pd.DataFrame(accum_ret)

    # Remove columns with all NA
    df_preds = df_preds.dropna(axis=1, how="all")

    return df_preds


@torch.no_grad()
def predict_with_dataset(model, view_dataset, idx_to_label=None):
    """
    Perform inference on a list of images using a pre-trained model.

    Parameters
    ----------
    model : torch.nn.Module
        Pre-trained model to use for inference
    view_dataset : dataset.ViewDatasetDataframe
        Dataset used to load data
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
        "class_probs": []
    }

    # Convert into DataLoader
    view_dataloader = torch.utils.data.DataLoader(view_dataset, batch_size=16, shuffle=False)

    # Predict on each images one-by-one
    num_images = len(view_dataset)
    for data_batch in tqdm(view_dataloader):
        img = data_batch["img"].to(DEVICE)
        out = model(img)
        for key, val in extract_predictions_from_logits(out, idx_to_label).items():
            accum_ret[key].extend(val)

    # Pack into dataframe
    df_preds = pd.DataFrame(accum_ret)

    # Remove columns with all NA
    df_preds = df_preds.dropna(axis=1, how="all")

    return df_preds


def compute_scores_out(model, test_dataset, train_dataset=None, batch_size=16):
    """
    Evaluate OOD detection performance of a pre-trained model on a test dataset.

    Parameters
    ----------
    model : torch.nn.Module
        Pre-trained model to evaluate
    test_dataset : dataset.ViewDatasetDataframe
        Test dataset to evaluate on
    train_dataset : dataset.ViewDatasetDataframe, optional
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
    data_handler = load_data_handler("torch")
    cols = ["img", "label", constants.ID_COL, "dset", "split"]

    # 1. Train Dataset
    if train_dataset is not None:
        ds_train = data_handler.prepare(
            train_dataset,
            columns=cols,
            batch_size=batch_size,
            shuffle=True,
            num_workers=min(8, os.cpu_count()),
        )

    # Test Dataset
    ds_test = data_handler.prepare(
        test_dataset,
        columns=cols,
        batch_size=batch_size,
        shuffle=True,
        num_workers=min(8, os.cpu_count()),
    )

    # Store OOD scores for each OOD method
    method_to_scores = {}
    for ood_name, ood_method_obj in OOD_METHODS.items():
        print("Starting to evaluate OOD method: " + ood_name)
        ood_method_obj = deepcopy(ood_method_obj)
        ood_kwargs = {}
        if ood_name in ["Mahalanobis", "DKNN", "VIM", "RMDS"]:
            ood_kwargs["feature_layers_id"] = [-2]
            ood_kwargs["fit_dataset"] = ds_train
        elif ood_name == "SHE":
            assert "ConvNeXt" in model.__class__.__name__, "[OOD Eval] SHE only support ConvNeXT for now"
            # NOTE: Can extend to specify for different model types
            ood_kwargs["feature_layers_id"] = [
                "features.5.26",
                "features.6.1",
                "features.7.2.block.5",
            ]
            ood_kwargs["fit_dataset"] = ds_train
        # Fit OOD method (i.e., pre-compute ID features if needed for OOD detection)
        try:
            print("Fitting...")
            ood_method_obj.fit(model, **ood_kwargs)
            print("Fitting...DONE")
        except Exception as error_msg:
            LOGGER.error(f"[OOD Eval] Failed to fit OOD method: {ood_name}\n\t{error_msg}")
        # Compute OOD scores
        print("Computing OOD scores...")
        scores, _ = ood_method_obj.score(ds_test)
        print("Computing OOD scores...DONE")
        method_to_scores["ood-" + ood_name.lower()] = scores
        # Delete OOD method to save space
        del ood_method_obj
        gc.collect()

    return method_to_scores


################################################################################
#                  Establishing a Baseline for OMS Detection                   #
################################################################################
def create_table_1():
    # exp_name = "exp_adult_knee-aug-exclude_label"
    exp_name = "exp_fetal-baseline-aug-exclude_label"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()
    exp_hparams = eval_hparams["exp_hparams"]
    id_dset = exp_hparams["dset"]
    label_col = exp_hparams["label_col"]
    split = "test"

    # Set random state for bootstrap
    seed = 42
    rng = np.random.default_rng(seed)
    n_bootstrap = 1000
    alpha = 0.05

    # Load inference for ID dataset
    df_preds_in = eval_hparams.get_predictions(dset=id_dset, split=split)

    # Fix labels
    if df_preds_in[label_col].nunique() == 1 and -1 in df_preds_in[label_col].unique():
        df_metadata = dataset.load_metadata(dset=id_dset)
        dataset.encode_labels(df_metadata, exp_hparams)
        df_preds_in = pd.merge(
            df_preds_in.drop(columns=[label_col]), df_metadata[["id", label_col]],
            on="id", how="left",
        )

    # Accumulate metric values
    accum_metrics = []

    ############################################################################
    #                     1. Held-Out Dataset (HP-Atlas)                       #
    ############################################################################
    print("Bootstrapping Scenario 1: Held-Out Dataset...")
    # Remove held-out label
    df_preds_in_curr = df_preds_in.dropna(subset=label_col)
    # Load inference for OOD dataset
    ood_dset = "hocuspocus_atlas_without_bg"
    df_preds_out = eval_hparams.get_predictions(dset=ood_dset, split=split)

    # NOTE: Computing average OOD score across video first
    for ood_col in OOD_COLS:
        curr_row = {"ood_col": ood_col, "ood_dset": "Held-Out Dataset"}
        curr_row.update(bootstrap_auroc(
            id_scores=df_preds_in_curr[ood_col].to_numpy(),
            ood_scores=df_preds_out.groupby("video_id")[ood_col].mean().to_numpy(),
        ))
        accum_metrics.append(curr_row)

    ############################################################################
    #          2. Held-Out Class (Knee Dataset w/ Patient Overlap)             #
    ############################################################################
    print("Bootstrapping Scenario 2: Held-Out Class w/ Overlap...")
    # Designate held-out label as OOD
    missing_mask = df_preds_in[label_col].isna()
    df_preds_in_curr = df_preds_in[~missing_mask]
    df_preds_out = df_preds_in[missing_mask]

    for ood_col in OOD_COLS:
        curr_row = {"ood_col": ood_col, "ood_dset": "Held-Out Class w/ Overlap"}
        curr_row.update(bootstrap_auroc(
            id_scores=df_preds_in_curr[ood_col].to_numpy(),
            ood_scores=df_preds_out[ood_col].to_numpy(),
        ))
        accum_metrics.append(curr_row)

    ############################################################################
    #         3. Held-Out Class (Knee Dataset w/o Patient Overlap)             #
    ############################################################################
    print("Bootstrapping Scenario 3: Held-Out Class w/o Patient Overlap...")
    # Designate held-out label as OOD
    missing_mask = df_preds_in[label_col].isna()
    df_preds_in_curr = df_preds_in[~missing_mask].copy()
    df_preds_out = df_preds_in[missing_mask].copy()

    # Identify patients that overlap between ID and OOD
    in_patients = set(df_preds_in_curr["patient_id"])
    out_patients = set(df_preds_out["patient_id"])
    all_patients = in_patients.union(out_patients)
    overlap_patients = set(in_patients).intersection(out_patients)

    # Randomly split in half for those to keep in ID and OOD
    keep_patients = rng.choice(
        list(overlap_patients),
        replace=False,
        size=len(overlap_patients)//2,
    )
    keep_in_mask = df_preds_in_curr["patient_id"].isin(in_patients - (overlap_patients - set(keep_patients)))
    df_preds_in_curr = df_preds_in_curr[keep_in_mask]
    remove_out_mask = df_preds_out["patient_id"].isin(keep_patients)
    df_preds_out = df_preds_out[~remove_out_mask]

    # Re-compute metric for each column, removing a sample of overlapping patients
    for ood_col in OOD_COLS:
        curr_row = {"ood_col": ood_col, "ood_dset": "Held-Out Class w/o Overlap"}
        curr_row.update(bootstrap_auroc(
            id_scores=df_preds_in_curr[ood_col].to_numpy(),
            ood_scores=df_preds_out[ood_col].to_numpy(),
        ))
        accum_metrics.append(curr_row)

    ############################################################################
    #                           4. Misclassified                               #
    ############################################################################
    print("Bootstrapping Scenario 4: Misclassified...")
    # Remove held-out label
    df_preds_in_curr = df_preds_in.dropna(subset=label_col)
    # Designate misclassified as OOD
    misclassified_mask = (df_preds_in_curr["pred"] != df_preds_in_curr["label"])
    df_preds_out = df_preds_in_curr[misclassified_mask]
    df_preds_in_curr = df_preds_in_curr[~misclassified_mask]

    # Compute scores
    for ood_col in OOD_COLS:
        curr_row = {"ood_col": ood_col, "ood_dset": "Misclassified"}
        curr_row.update(bootstrap_auroc(
            id_scores=df_preds_in_curr[ood_col].to_numpy(),
            ood_scores=df_preds_out[ood_col].to_numpy(),
        ))
        accum_metrics.append(curr_row)

    ############################################################################
    #                                 Save                                     #
    ############################################################################
    # Print the table
    df_metrics = pd.DataFrame(accum_metrics)
    save_path = os.path.join(constants.DIR_FINDINGS, f"table_1-{id_dset}-sep.csv")
    df_metrics.to_csv(save_path, index=False)

    # TODO: Remove this
    df_metrics = pd.read_csv(os.path.join(constants.DIR_FINDINGS, f"table_1-{id_dset}-sep.csv"))

    # Pivot table
    df_metrics["auroc_w_ci"] = df_metrics.apply(
        lambda row: f'{row["auroc"]:.2f} ({row["ci_low"]:.2f}, {row["ci_high"]:.2f})',
        axis=1
    )
    df_metrics_by_ood_dset = pd.pivot(
        df_metrics,
        columns="ood_dset",
        index="ood_col",
        values="auroc_w_ci",
    )

    # Save table
    save_path = os.path.join(constants.DIR_FINDINGS, f"table_1-{id_dset}.csv")
    col_order = ["Held-Out Dataset", "Held-Out Class w/ Overlap", "Held-Out Class w/o Overlap", "Misclassified"]
    df_metrics_by_ood_dset.loc[OOD_COLS, col_order].to_csv(save_path)

    # TODO: Plot bar plot
    df_metrics["ood_col_cleaned"] = df_metrics["ood_col"].str.split("-").str[1]
    df_metrics["ood_col_cleaned"] = df_metrics["ood_col_cleaned"].map(
        lambda x: x.upper() if len(x) <= 5 else x.capitalize()
    )
    viz_utils.set_theme(tick_scale=3, figsize=(30, 10))
    viz_utils.catplot(
        df=df_metrics,
        plot_type="grouped_bar_with_ci",
        x="ood_col_cleaned", y="auroc", yerr_low="ci_low", yerr_high="ci_high",
        hue="ood_dset", capsize=8,
        xlabel="", ylabel="AUROC",
        horizontal_lines=[0.5],
        y_lim=[0, 1],
        legend=True,
        horizontal_legend=True,
        save_dir=constants.DIR_FINDINGS,
        save_fname=f"figure_1-{id_dset}.svg",
    )


def bootstrap_auroc(
        id_scores, ood_scores,
        paired=False,
        n_bootstrap=1000,
        alpha=0.05,
        method="BCa",
        rng=None,
    ):
    """
    Bootstrap AUROC computation

    Parameters
    ----------
    id_scores : np.ndarray
        ID scores
    ood_scores : np.ndarray
        OOD scores
    paired : bool, optional
        If True, sample ID and OOD scores in pairs, by default False
    n_bootstrap : int, optional
        Number of bootstrap samples, by default 1000
    alpha : float, optional
        Significance level, by default 0.05
    method : str, optional
        Bootstrap method, by default "BCa"
    rng : np.random.Generator, optional
        Random Generator, by default None

    Returns
    -------
    dict
        Contains bootstrapped AUROC
    """
    curr_row = {
        "auroc": np.nan,
        "ci_low": np.nan,
        "ci_high": np.nan,
    }
    try:
        res = bootstrap(
            (id_scores, ood_scores),
            compute_auroc,
            n_resamples=n_bootstrap,
            confidence_level=1-alpha,
            method=method,
            random_state=rng,
            paired=paired,
        )
        curr_row["auroc"] = compute_auroc(id_scores, ood_scores)
        curr_row["ci_low"] = res.confidence_interval.low
        curr_row["ci_high"] = res.confidence_interval.high
    except Exception as e:
        print(f"Bootstrapping AUROC Failed: {e}")
    finally:
        return curr_row


################################################################################
#                               Specific Figures                               #
################################################################################
# python -m scripts.eval_model create_paper_results --ood_col="ood-mahalanobis"
def create_paper_results_by_method(exp_names=None, ood_col="ood-mls"):
    exp_names = exp_names or [
        "exp_adult_knee-baseline-aug",
        "exp_fetal-baseline-aug",
        "exp_peds_renal_sickkids-baseline-aug",
    ]
    save_dir = os.path.join(DIR_FINDINGS_OOD, ood_col)

    # Table 1
    create_table_1(exp_names=exp_names, save_dir=save_dir, ood_col=ood_col)
    # Table 3
    create_table_3(save_dir=save_dir, ood_col=ood_col)
    # Table 4
    create_table_4(exp_names=exp_names, save_dir=save_dir, ood_col=ood_col)

    # Figure 2
    create_figure_2(save_dir=save_dir, ood_col=ood_col)
    # Figure 3
    create_figure_3(save_dir=save_dir, ood_col=ood_col)


def DEPRECATED_create_table_1(exp_names=None, save_dir=constants.DIR_FINDINGS, **kwargs):
    # Default arguments
    exp_names = exp_names or [
        "exp_adult_knee-baseline-aug",
        "exp_fetal-baseline-aug",
        "exp_peds_renal_sickkids-baseline-aug",
    ]

    # For each experiment, compute stratified metrics over HP-Atlas, HP-Quality and HP-Noise
    hp_to_accum_tables = defaultdict(list)
    for exp_name in exp_names:
        # Load experiment hyperparameters
        eval_hparams = EvalHparams(exp_name=exp_name)
        eval_hparams.load_hyperparameters()
        hp_to_accum_tables["HP-A"].append(stratify_hp_atlas_metrics(eval_hparams, **kwargs).T)
        hp_to_accum_tables["HP-Q"].append(stratify_hp_quality_metrics(eval_hparams, **kwargs).T)
        hp_to_accum_tables["HP-N"].append(stratify_hp_noise_metrics(eval_hparams, **kwargs).T)

    # 1. HP-Atlas
    hp_name_to_save_name = {
        "HP-A": "table_1-atlas.csv",
        "HP-Q": "table_1-quality.csv",
        "HP-N": "table_1-noise.csv",
    }
    for hp_name, save_name in hp_name_to_save_name.items():
        df_metrics = pd.concat(hp_to_accum_tables[hp_name]).dropna(axis=0)
        # Save to directory, if specified
        if save_dir:
            save_path = os.path.join(save_dir, save_name)
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df_metrics.to_csv(save_path)


def DEPRECATED_create_table_3(save_dir=constants.DIR_FINDINGS, **kwargs):
    """
    Stratify OOD detection by condition severity.

    Parameters
    ----------
    save_dir : str, optional
        Directory to save table to, by default constants.DIR_FINDINGS
    **kwargs : Any
        Additional keyword arguments to pass to the child functions

    Returns
    -------
    pd.DataFrame
        Dataframe containing the stratified metrics for each dataset / condition
    """
    accum_tables = []
    # 1. Knee Dataset
    df_knee = create_table_3_knee(**kwargs)
    df_knee["dset"] = "K-JoCo"
    accum_tables.append(df_knee)

    # # 2. Maternal-Fetal Dataset
    # df_fetal = create_table_3_maternal_fetal(**kwargs)
    # df_fetal["dset"] = "MF-Spain"
    # accum_tables.append(df_fetal)

    # 3. Pediatric Renal Dataset (SickKids)
    df_renal_sickkids = create_table_3_peds_renal(dset=None, **kwargs)
    df_renal_sickkids["dset"] = "PR-Private-1"
    accum_tables.append(df_renal_sickkids)

    # 4. Pediatric Renal Dataset (Stanford)
    df_renal_stanford = create_table_3_peds_renal(dset="peds_renal_stanford", **kwargs)
    df_renal_stanford["dset"] = "PR-Private-2"
    accum_tables.append(df_renal_stanford)

    # Save to directory, if specified
    df_accum = pd.concat(accum_tables)
    if save_dir:
        save_path = os.path.join(save_dir, "table_2.csv")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df_accum.to_csv(save_path)

    return df_accum


def DEPRECATED_create_table_4(exp_names=None, save_dir=constants.DIR_FINDINGS, **kwargs):
    """
    Check impact of OOD detection on inlier distribution.

    Parameters
    ----------
    save_dir : str, optional
        Directory to save table to, by default constants.DIR_FINDINGS
    **kwargs : Any
        Additional keyword arguments to pass to the child functions

    Returns
    -------
    pd.DataFrame
        Dataframe containing the stratified metrics for each dataset / condition
    """
    # Default arguments
    exp_names = exp_names or [
        "exp_adult_knee-baseline-aug",
        "exp_fetal-baseline-aug",
        "exp_peds_renal_sickkids-baseline-aug",
    ]

    # Get label imbalance for each dataset
    accum_tables = []
    for exp_name in exp_names:
        df_metrics = create_table_4_generic(exp_name, **kwargs)
        accum_tables.append(df_metrics)
        # Save to directory, if specified
        if save_dir:
            save_path = os.path.join(save_dir, exp_name, "table_3.csv")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df_metrics.to_csv(save_path)

    df_accum = pd.concat(accum_tables)
    return df_accum


def DEPRECATED_create_figure_2(save_dir=constants.DIR_FINDINGS, **kwargs):
    # Prepare figure
    viz_utils.set_theme(tick_scale=2.3, figsize=(35, 10), style="white")
    fig, axs = plt.subplots(1, 3)

    # Create 3 subplots
    create_figure_2_knee_plot(ax=axs[0], **kwargs)
    create_figure_2_maternal_fetal_plot(ax=axs[1], **kwargs)
    create_figure_2_peds_renal_plot(ax=axs[2], **kwargs)

    # Save figure
    plt.subplots_adjust(wspace=0.8)
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, "fig2.svg"), bbox_inches="tight")
    plt.close()


def DEPRECATED_create_figure_3(save_dir=constants.DIR_FINDINGS, **kwargs):
    # Prepare figure
    viz_utils.set_theme(tick_scale=2.3, figsize=(35, 10), style="whitegrid")
    fig, axs = plt.subplots(1, 3)

    # Axis 1. OOD detection <- off-target diseases
    create_figure_3_diseases(ax=axs[0], **kwargs)

    # Axis 2. OOD detection -> class imbalance in inliers
    create_figure_3_label_imbalance(ax1=axs[1], ax2=axs[2], legend=True, **kwargs)

    # Save figure
    plt.subplots_adjust(wspace=0.4)
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, "fig3.svg"), bbox_inches="tight")
    plt.close()


def get_hocuspocus_validation_thresholds(eval_hparams, split="val", ood_col="ood-mls"):
    """
    Compute the optimal threshold on the validation set of the ID dataset using
    HocusPocus as the OOD dataset.

    Parameters
    ----------
    eval_hparams : EvalHparams
        Experiment evaluation hyperparameters
    split : str
        Data split to use, by default "val"
    ood_col : str
        Name of OOD score column to use, by default "ood-mls"

    Returns
    -------
    float
        Optimal threshold
    """
    id_dset = eval_hparams.exp_hparams["dset"]
    ood_dset = "hocuspocus_atlas_without_bg"

    # Load inference for ID and OOD dataset
    df_preds_in = eval_hparams.get_predictions(dset=id_dset, split=split)
    df_preds_out = eval_hparams.get_predictions(dset=ood_dset, split=split)

    # If dataset is renal, remove renal ultrasound from OOD set
    if "renal" in id_dset:
        print("Removing renal labels...")
        df_preds_out = df_preds_out[~df_preds_out["view"].str.contains("renal")] 

    # Concatenate scores
    values = df_preds_in[ood_col].tolist() + df_preds_out[ood_col].tolist()
    labels = ([0] * len(df_preds_in)) + ([1] * len(df_preds_out))

    # Compute FPR/TPR at different thresholds
    fpr, tpr, thresholds = skmetrics.roc_curve(labels, values)

    # Compute optimal threshold from Youden's index
    youden_index = tpr - fpr
    idx = np.argmax(youden_index)
    optimal_threshold = thresholds[idx]

    # Print metrics
    opt_tpr = tpr[idx]
    opt_tnr = 1 - fpr[idx]
    print(f"Optimal threshold: {optimal_threshold} (TPR: {opt_tpr}, TNR: {opt_tnr})")
    return optimal_threshold


################################################################################
#                           Table 1 Helper Functions                           #
################################################################################
def stratify_hp_atlas_metrics(eval_hparams, split="test", ood_col="ood-mls"):
    """
    Stratify metrics for HocusPOCUS Atlas for Table 1.

    Parameters
    ----------
    eval_hparams : EvalHparams
        EvalHparams instance with specific experiment loaded
    split : str, optional
        Name of split for ID and OOD data, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"

    Returns
    -------
    pd.DataFrame
        Metrics table
    """
    id_dset = eval_hparams.exp_hparams["dset"]
    ood_dset = "hocuspocus_atlas_without_bg"
    shared_kwargs = {"ood_col": ood_col, "agg_col": "video_id"}

    # Load inference for ID and OOD dataset
    df_preds_in = eval_hparams.get_predictions(dset=id_dset, split=split)
    df_preds_out = eval_hparams.get_predictions(dset=ood_dset, split=split)

    # 1. Worst/Best View
    df_ood_curr = df_preds_out.copy()
    df_ood_curr["Category"] = df_ood_curr["view"]
    df_metric_views = compute_grouped_ood_metrics(
        df_preds_in, df_ood_curr,
        groupby="Category",
        **shared_kwargs,
    )
    # Choose the best and worst performing views, based on avg. aggregated scores
    metric_col = "auroc_avg"
    min_auroc, max_auroc = df_metric_views[metric_col].min(), df_metric_views[metric_col].max()
    df_metric_views = pd.concat([
        df_metric_views[df_metric_views[metric_col] == min_auroc],
        df_metric_views[df_metric_views[metric_col] == max_auroc],
    ])
    df_metric_views["view"] = df_metric_views.index 
    df_metric_views.index = ["Worst View", "Best View"]

    # 2. Adult/Peds Images
    df_ood_curr = df_preds_out.copy()
    df_ood_curr["Category"] = df_preds_out["view"].map(lambda x: "Peds" if x.startswith("ped") else "Adult")
    df_metric_adult_peds = compute_grouped_ood_metrics(
        df_preds_in, df_ood_curr,
        groupby="Category",
        **shared_kwargs,
    ).loc[["Adult", "Peds"]]

    # 3. All Images w/o Background
    df_metrics_all_wo_background = pd.DataFrame([compute_agg_ood_metrics_table(
        df_preds_in, df_preds_out,
        **shared_kwargs,
    )[1]])
    df_metrics_all_wo_background["Category"] = "All"
    df_metrics_all_wo_background = df_metrics_all_wo_background.set_index("Category")

    # 4. All Images w/ Background Text
    ood_dset = "hocuspocus_atlas_with_bg"
    df_preds_out_with_bg = eval_hparams.get_predictions(dset=ood_dset, split=split)
    df_metrics_all_w_background = pd.DataFrame([compute_agg_ood_metrics_table(
        df_preds_in, df_preds_out_with_bg,
        **shared_kwargs,
    )[1]])
    df_metrics_all_w_background["Category"] = "All w/ Background"
    df_metrics_all_w_background = df_metrics_all_w_background.set_index("Category")

    # Accumulate all
    df_metrics = pd.concat([
        df_metric_views,
        df_metric_adult_peds,
        df_metrics_all_wo_background,
        df_metrics_all_w_background,
    ])

    # Drop OOD method column
    if "ood_method" in df_metrics.columns:
        df_metrics = df_metrics.drop(columns=["ood_method"])

    return df_metrics


def stratify_hp_quality_metrics(eval_hparams, split="test", ood_col="ood-mls"):
    """
    Stratify metrics for HocusPOCUS Quality for Table 1.

    Parameters
    ----------
    eval_hparams : EvalHparams
        EvalHparams instance with specific experiment loaded
    split : str, optional
        Name of split for ID and OOD data, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"

    Returns
    -------
    pd.DataFrame
        Metrics table
    """
    id_dset = eval_hparams.exp_hparams["dset"]
    ood_dset = "hocuspocus_quality"
    shared_kwargs = {"ood_col": ood_col}

    # Load inference for ID and OOD dataset
    df_preds_in = eval_hparams.get_predictions(dset=id_dset, split=split)
    df_preds_out = eval_hparams.get_predictions(dset=ood_dset, split=split)

    # 1. Low vs. High Quality
    df_ood_curr = df_preds_out.copy()
    df_ood_curr["Category"] = df_ood_curr["quality"]
    df_metric_views = compute_grouped_ood_metrics(
        df_preds_in, df_ood_curr,
        groupby="Category",
        **shared_kwargs,
    ).loc[["low_quality", "high_quality"]]

    # 2. All Images
    df_metrics_all = pd.DataFrame([compute_all_ood_metrics(
        df_preds_in[ood_col], df_preds_out[ood_col],
    )])
    df_metrics_all["Category"] = "All"
    df_metrics_all = df_metrics_all.set_index("Category")

    # Accumulate all
    df_metrics = pd.concat([
        df_metric_views,
        df_metrics_all,
    ])

    # Drop OOD method column
    if "ood_method" in df_metrics.columns:
        df_metrics = df_metrics.drop(columns=["ood_method"])

    return df_metrics


def stratify_hp_noise_metrics(eval_hparams, split="test", ood_col="ood-mls"):
    """
    Stratify metrics for HocusPOCUS Noise for Table 1.

    Parameters
    ----------
    eval_hparams : EvalHparams
        EvalHparams instance with specific experiment loaded
    split : str, optional
        Name of split for ID and OOD data, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"

    Returns
    -------
    pd.DataFrame
        Metrics table
    """
    id_dset = eval_hparams.exp_hparams["dset"]
    ood_dset = "hocuspocus_noise"
    shared_kwargs = {"ood_col": ood_col}

    # Load inference for ID and OOD dataset
    df_preds_in = eval_hparams.get_predictions(dset=id_dset, split=split)
    df_preds_out = eval_hparams.get_predictions(dset=ood_dset, split=split)

    # 1. Ultrasound Foreground Shape
    df_ood_curr = df_preds_out.copy()
    df_ood_curr["Category"] = df_ood_curr["cone_angle"].map(lambda x: "Rectangle" if x == 0 else "Cone")
    df_metric_shape = compute_grouped_ood_metrics(
        df_preds_in, df_ood_curr,
        groupby="Category",
        **shared_kwargs,
    ).loc[["Rectangle", "Cone"]]

    # 2. Simulated Noise Intensity
    map_score = {
        0.1: "Low",
        0.5: "Low",
        1.: "High",
        2.: "High",
        4.: "High",
    }
    df_ood_curr = df_preds_out.copy()
    df_ood_curr["Category"] = df_ood_curr["noise_scale"].map(lambda x: map_score[x])
    df_metric_noise = compute_grouped_ood_metrics(
        df_preds_in, df_ood_curr,
        groupby="Category",
        **shared_kwargs,
    ).loc[["Low", "High"]]

    # 3. All Images
    df_metrics_all = pd.DataFrame([compute_all_ood_metrics(
        df_preds_in[ood_col], df_preds_out[ood_col],
    )])
    df_metrics_all["Category"] = "All"
    df_metrics_all = df_metrics_all.set_index("Category")

    # Accumulate all
    df_metrics = pd.concat([
        df_metric_shape,
        df_metric_noise,
        df_metrics_all,
    ])

    # Drop OOD method column
    if "ood_method" in df_metrics.columns:
        df_metrics = df_metrics.drop(columns=["ood_method"])

    return df_metrics


################################################################################
#                           Table 3 Helper Functions                           #
################################################################################
def create_table_3_knee(exp_name=None, split="test", ood_col="ood-mls"):
    """
    Create table 2 metrics for the Adult Knee dataset. Specifically, compares
    at different levels of osteoarthritis.

    Note
    ----
    At different disease condition levels, computes FPR for seen class and
    accuracy difference for those identified as ID vs. OOD.

    Parameters
    ----------
    exp_name : str, optional
        Experiment name
    split : str, optional
        Data split to use, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"

    Returns
    -------
    pd.DataFrame
        Table contianins FPR and accuracy diff for each condition level
    """
    # Load experiment
    exp_name = exp_name or "exp_adult_knee-baseline-aug"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()

    # Get OOD threshold, set by validation set
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, ood_col=ood_col)
    filter_str = f"`{ood_col}` <= {score_threshold}"

    # Get ID test predictions
    id_dset = eval_hparams.exp_hparams["dset"]
    df_preds = eval_hparams.get_predictions(dset=id_dset, split=split)

    # Assign OOD prediction
    df_preds["is_ood_pred"] = (df_preds[ood_col] > score_threshold)

    # Remove images with invalid OA grades
    remove_mask = ~df_preds["oa_severity"].isin(["No image to read", "Total joint replacement"])
    df_preds = df_preds[remove_mask].copy()

    # Get ID labels and mapping from encoded prediction to label
    id_labels = get_id_labels(eval_hparams.exp_hparams)
    idx_to_label = {idx: label for idx, label in enumerate(id_labels)}

    # Filter on seen classes
    df_preds = df_preds[df_preds["view"].isin(id_labels)].copy()

    # Map predictions to view labels
    df_preds["pred_view"] = df_preds["pred"].map(lambda x: idx_to_label[int(x)])
    df_preds["is_correct"] = df_preds["view"] == df_preds["pred_view"]

    ############################################################################
    #                         False Positive Rate                              #
    ############################################################################
    # Compute FPR for subsets of the data by condition
    prop_to_perc = lambda x: round(x * 100, 2)
    cond_order = ['No OA', 'Questionable OA', 'Mild OA', 'Moderate OA', 'Severe OA']
    fpr_by_cond = df_preds.groupby("oa_severity")["is_ood_pred"].mean()
    fpr_by_cond = prop_to_perc(fpr_by_cond)[cond_order]
    fpr_by_cond.name = "id_fpr"

    ############################################################################
    #                               Accuracy                                   #
    ############################################################################
    # Compute difference in accuracy between ID and OOD for subsets
    acc_diff_by_cond = df_preds.groupby("oa_severity").apply(
        lambda df: df[~df["is_ood_pred"]]["is_correct"].mean() - df[df["is_ood_pred"]]["is_correct"].mean()
    )
    acc_diff_by_cond = prop_to_perc(acc_diff_by_cond)[cond_order]
    acc_diff_by_cond.name = "id_ood-acc_diff"

    # Concatenate
    df_table = pd.concat([fpr_by_cond, acc_diff_by_cond], axis=1)

    return df_table


def create_table_3_maternal_fetal(exp_name=None, split="test", ood_col="ood-mls"):
    """
    Create table 2 metrics for the Maternal-Fetal (Sinai) dataset. Specifically
    compares healthy vs. anencephaly fetal head images

    Note
    ----
    At different disease condition levels, computes FPR for seen class and
    accuracy difference for those identified as ID vs. OOD.

    Parameters
    ----------
    exp_name : str, optional
        Experiment name
    split : str, optional
        Data split to use, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"

    Returns
    -------
    pd.DataFrame
        Table contianins FPR and accuracy diff for each condition level
    """
    # Load experiment
    exp_name = exp_name or "exp_fetal-baseline-aug"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()

    # Get OOD threshold, set by validation set
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, ood_col=ood_col)
    filter_str = f"`{ood_col}` <= {score_threshold}"

    # Get Sinai predictions
    ood_dset = "fetal_sinai"
    df_preds = eval_hparams.get_predictions(dset=ood_dset, split=split)

    # TODO: Average over OOD scores for multiple images per patient

    # Assign OOD prediction
    df_preds["is_ood_pred"] = (df_preds[ood_col] > score_threshold)

    # Get ID labels and mapping from encoded prediction to label
    id_labels = get_id_labels(eval_hparams.exp_hparams)
    idx_to_label = {idx: label for idx, label in enumerate(id_labels)}

    # Filter on seen classes
    # df_preds = df_preds[df_preds["view"].isin(id_labels)].copy()
    # Filter only on fetal brain images
    df_preds = df_preds[df_preds["view"] == "fetal_brain"].copy()

    # Map predictions to view labels
    df_preds["pred_view"] = df_preds["pred"].map(lambda x: idx_to_label[int(x)])
    df_preds["is_correct"] = df_preds["view"] == df_preds["pred_view"]

    ############################################################################
    #                         False Positive Rate                              #
    ############################################################################
    # Compute FPR for subsets of the data by condition
    prop_to_perc = lambda x: round(x * 100, 2)
    cond_order = [False, True]
    fpr_by_cond = df_preds.groupby("has_anencephaly")["is_ood_pred"].mean()
    fpr_by_cond = prop_to_perc(fpr_by_cond)[cond_order]
    fpr_by_cond.name = "id_fpr"

    ############################################################################
    #                               Accuracy                                   #
    ############################################################################
    # Compute difference in accuracy between ID and OOD for subsets
    acc_diff_by_cond = df_preds.groupby("has_anencephaly").apply(
        lambda df: df[~df["is_ood_pred"]]["is_correct"].mean() - df[df["is_ood_pred"]]["is_correct"].mean()
    )
    acc_diff_by_cond = prop_to_perc(acc_diff_by_cond)[cond_order]
    acc_diff_by_cond.name = "id_ood-acc_diff"

    # Concatenate
    df_table = pd.concat([fpr_by_cond, acc_diff_by_cond], axis=1)

    return df_table


def create_table_3_peds_renal(exp_name=None, dset=None, split="test", ood_col="ood-mls"):
    """
    Create table 2 metrics for the Peds Renal (SickKids/Stanford) dataset.
    Specifically compares no vs. mild vs. severe hydronephrosis

    Note
    ----
    At different disease condition levels, computes FPR for seen class and
    accuracy difference for those identified as ID vs. OOD.

    Parameters
    ----------
    exp_name : str, optional
        Experiment name
    dset : str, optional
        Dataset whose predictions to load instead of ID dataset
    split : str, optional
        Data split to use, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"

    Returns
    -------
    pd.DataFrame
        Table contianins FPR and accuracy diff for each condition level
    """
    # Load experiment
    exp_name = exp_name or "exp_peds_renal_sickkids-baseline-aug"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()

    # Get OOD threshold, set by validation set
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, ood_col=ood_col)
    filter_str = f"`{ood_col}` <= {score_threshold}"

    # Get predictions
    dset = dset or eval_hparams.exp_hparams["dset"]
    df_preds = eval_hparams.get_predictions(dset=dset, split=split)

    # Keep only kidney images
    valid_labels = ["Sagittal", "Transverse"]
    df_preds = df_preds[df_preds["view"].isin(valid_labels)].copy()

    # Drop samples without HN labels
    df_preds = df_preds.dropna(subset=["hn", "surgery"])

    # Get ID labels and mapping from encoded prediction to label
    id_labels = get_id_labels(eval_hparams.exp_hparams)
    idx_to_label = {idx: label for idx, label in enumerate(id_labels)}

    # Filter on seen classes
    df_preds = df_preds[df_preds["view"].isin(id_labels)].copy()

    # Map predictions to view labels
    df_preds["pred_view"] = df_preds["pred"].map(lambda x: idx_to_label[int(x)])
    df_preds["is_correct"] = df_preds["view"] == df_preds["pred_view"]

    # Assign condition
    df_preds["condition"] = None
    hn_mask = df_preds["hn"].astype(bool)
    surgery_mask = df_preds["surgery"].astype(bool)
    df_preds.loc[~hn_mask, "condition"] = "No HN"
    df_preds.loc[hn_mask&~surgery_mask, "condition"] = "Mild HN"
    df_preds.loc[hn_mask&surgery_mask, "condition"] = "Severe HN"

    cond_order = ["No HN", "Mild HN", "Severe HN"]

    # Assign OOD prediction
    df_preds["is_ood_pred"] = (df_preds[ood_col] > score_threshold)

    ############################################################################
    #                         False Positive Rate                              #
    ############################################################################
    # Compute FPR for subsets of the data by condition
    prop_to_perc = lambda x: round(x * 100, 2)
    fpr_by_cond = df_preds.groupby("condition")["is_ood_pred"].mean()
    fpr_by_cond = prop_to_perc(fpr_by_cond)[cond_order]
    fpr_by_cond.name = "id_fpr"

    ############################################################################
    #                               Accuracy                                   #
    ############################################################################
    # Compute difference in accuracy between ID and OOD for subsets
    acc_diff_by_cond = df_preds.groupby("condition").apply(
        lambda df: df[~df["is_ood_pred"]]["is_correct"].mean() - df[df["is_ood_pred"]]["is_correct"].mean()
    )
    acc_diff_by_cond = prop_to_perc(acc_diff_by_cond)[cond_order]
    acc_diff_by_cond.name = "id_ood-acc_diff"

    # Concatenate
    df_table = pd.concat([fpr_by_cond, acc_diff_by_cond], axis=1)

    return df_table


################################################################################
#                           Table 4 Helper Functions                           #
################################################################################
def create_table_4_generic(exp_name, split="test", ood_col="ood-mls"):
    # Load experiment
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()
    id_labels = get_id_labels(eval_hparams.exp_hparams)

    # Get OOD threshold, set by validation set
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, ood_col=ood_col)
    filter_str = f"`{ood_col}` <= {score_threshold}"

    # Get label distribution in inliers
    id_dset = eval_hparams.exp_hparams["dset"]
    id_metrics = compute_view_metrics(eval_hparams, dset=id_dset, split=split, filter_str=filter_str)

    # Normalize label distributions
    prop_to_perc = lambda x: round(x * 100, 2)
    filtered_perc = id_metrics["label_counts_filtered"] / id_metrics["label_counts_filtered"].sum()
    filtered_perc.name = "% Inliers"
    filtered_perc = prop_to_perc(filtered_perc)
    all_perc = id_metrics["label_counts"] / id_metrics["label_counts"].sum()
    all_perc.name = "% All"
    all_perc = prop_to_perc(all_perc)

    # Concatenate
    df_table = pd.concat([all_perc, filtered_perc], axis=1)
    df_table = df_table.loc[id_labels]
    df_table["Dataset"] = id_dset

    return df_table


################################################################################
#                          Figure 2 Helper Functions                           #
################################################################################
def create_figure_2_knee_plot(exp_name=None, split="test", ood_col="ood-mls", ax=None):
    """
    Create a box plot of OOD scores for Adult Knee model with held-out label.

    Parameters
    ----------
    exp_name : str, optional
        Experiment name
    split : str, optional
        Data split to use, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"
    ax : matplotlib.axes.Axes, optional
        Axes to plot on, by default None

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the box plot
    """
    exp_name = exp_name or "exp_adult_knee-aug-exclude_label"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()
    exp_hparams = eval_hparams.exp_hparams
    id_dset = exp_hparams["dset"]
    ood_label = exp_hparams["exclude_labels"][0]

    # Get ID labels and mapping from encoded prediction to label
    id_dset = exp_hparams["dset"]
    id_labels = get_id_labels(exp_hparams)
    idx_to_label = {idx: label for idx, label in enumerate(id_labels)}

    # Get optimal threshold using ID and HP-A validation sets
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, split="val", ood_col=ood_col)
    filter_str = f"`{ood_col}` <= {score_threshold}"

    # Load inference for ID test dataset
    df_preds = eval_hparams.get_predictions(dset=id_dset, split=split)

    # Split into ID and OOD (unseen class)
    col = "Dist"
    df_preds[col] = "(A1) Inlier"
    ood_mask = df_preds["view"].str.contains(ood_label)
    df_preds.loc[ood_mask, col] = "(A1) Unseen Class"
    metrics = compute_view_metrics(eval_hparams, dset=id_dset, split=split, filter_str=filter_str)
    print("Adult Knee Test Accuracy:")
    print(json.dumps({k:v for k,v in metrics.items() if k.startswith("acc")}, indent=4))

    # Create violin plot
    order = ["(A1) Inlier", "(A1) Unseen Class"]
    viz_utils.numplot(
        df_preds,
        plot_type="violin", split=True, inner="quart",
        hue=True, hue_order=[True, False], legend=False,      # HACK: To fix mirroring
        order=order,
        x=ood_col,
        y=col,
        tick_params={"labelbottom": False},
        xlabel="",
        ylabel="",
        palette=["#C78E72"],
        ax=ax,
    )
    ax = plt.gca() if ax is None else ax
    inlier_indices = [idx for idx, label in enumerate(order) if "Unseen Class" not in label]
    color_violin_error_by_threshold(ax, score_threshold, inlier_indices=inlier_indices)
    return ax


# TODO: Consider averaging OOD score by patient image first
def create_figure_2_maternal_fetal_plot(exp_name=None, split="test", ood_col="ood-mls", ax=None):
    """
    Create a box plot of OOD scores for Fetal datasets.

    Parameters
    ----------
    exp_name : str, optional
        Experiment name, by default
    split : str, optional
        Data split to use, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"
    ax : matplotlib.axes.Axes, optional
        Axes to plot on, by default None

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the box plot
    """
    exp_name = exp_name or "exp_fetal-baseline-aug-exclude_label"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()
    exp_hparams = eval_hparams.exp_hparams

    # Get ID labels and mapping from encoded prediction to label
    id_dset = exp_hparams["dset"]
    id_labels = get_id_labels(exp_hparams)
    idx_to_label = {idx: label for idx, label in enumerate(id_labels)}

    # Get optimal threshold using ID and HP-A validation sets
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, split="val", ood_col=ood_col)
    filter_str = f"`{ood_col}` <= {score_threshold}"

    # Load inference for ID test dataset
    df_preds_in = eval_hparams.get_predictions(dset=id_dset, split=split)

    # Split into ID and OOD (unseen class)
    col = "Dist"
    df_preds_in[col] = "(B1) Inlier"
    ood_mask = ~df_preds_in["view"].isin(id_labels)
    df_preds_in.loc[ood_mask, col] = "(B1) Unseen Class"
    metrics = compute_view_metrics(eval_hparams, dset=id_dset, split=split, filter_str=filter_str)
    print("Fetal Spain Test Accuracy:")
    print(json.dumps({k:v for k,v in metrics.items() if k.startswith("acc")}, indent=4))

    # Add OOD data from different sources
    # 1. Fetal Africa dataset
    ood_dset = "fetal_africa"
    df_preds_africa = eval_hparams.get_predictions(dset=ood_dset, split=split)
    df_preds_africa[col] = "(B2) Low-Resource"
    ood_mask = ~df_preds_africa["view"].isin(id_labels)
    df_preds_africa.loc[ood_mask, col] = "(B2) Low-Resource + Unseen Class"
    metrics = compute_view_metrics(eval_hparams, dset=ood_dset, split=split, filter_str=filter_str)
    print("Fetal Africa Test Accuracy:")
    print(json.dumps({k:v for k,v in metrics.items() if k.startswith("acc")}, indent=4))

    # 2. Fetal Sinai dataset
    ood_dset = "fetal_sinai"
    df_preds_sinai = eval_hparams.get_predictions(dset=ood_dset, split=split)
    id_label_mask = df_preds_sinai["view"].isin(id_labels)
    df_preds_sinai.loc[id_label_mask, col] = "(B3) Age"
    df_preds_sinai.loc[~id_label_mask, col] = "(B3) Age + Unseen Class"
    metrics = compute_view_metrics(eval_hparams, dset=ood_dset, split=split, filter_str=filter_str)
    print("Fetal Sinai Test Accuracy:")
    print(json.dumps({k:v for k,v in metrics.items() if k.startswith("acc")}, indent=4))

    # Concatenate
    df_preds = pd.concat([df_preds_in, df_preds_africa, df_preds_sinai], ignore_index=True)

    # Create violin plot
    order = ["(B1) Inlier", "(B2) Low-Resource", "(B3) Age", "(B1) Unseen Class", "(B2) Low-Resource + Unseen Class", "(B3) Age + Unseen Class"]
    viz_utils.numplot(
        df_preds,
        plot_type="violin", split=True, inner="quart",
        hue=True, hue_order=[True, False], legend=False,      # HACK: To fix mirroring
        order=order,
        x=ood_col,
        y=col,
        tick_params={"labelbottom": False},
        xlabel="",
        ylabel="",
        palette=["#C78E72"],
        ax=ax,
    )
    ax = plt.gca() if ax is None else ax
    inlier_indices = [idx for idx, label in enumerate(order) if "Unseen Class" not in label]
    color_violin_error_by_threshold(ax, score_threshold, inlier_indices=inlier_indices)
    return ax


# TODO: Consider averaging OOD score by video first
def create_figure_2_peds_renal_plot(exp_name=None, split="test", ood_col="ood-mls", ax=None):
    """
    Create a box plot of OOD scores for Pediatric Renal datasets.

    Parameters
    ----------
    exp_name : str, optional
        Experiment name
    split : str, optional
        Data split to use, by default "test"
    ood_col : str, optional
        Name of OOD score column to use, by default "ood-mls"
    ax : matplotlib.axes.Axes, optional
        Axes to plot on, by default None

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the box plot
    """
    exp_name = exp_name or "exp_peds_renal_sickkids-baseline-aug"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()
    exp_hparams = eval_hparams.exp_hparams

    # Get ID labels and mapping from encoded prediction to label
    id_dset = exp_hparams["dset"]
    id_labels = get_id_labels(exp_hparams)
    idx_to_label = {idx: label for idx, label in enumerate(id_labels)}

    # Get optimal threshold using ID and HP-A validation sets
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, split="val", ood_col=ood_col)
    filter_str = f"`{ood_col}` <= {score_threshold}"

    # Load inference for ID test dataset
    df_preds_in = eval_hparams.get_predictions(dset=id_dset, split=split)
    
    # Split into ID and OOD (unseen class)
    col = "Dist"
    df_preds_in[col] = "(C1) Inlier"
    ood_mask = ~df_preds_in["view"].isin(id_labels)
    df_preds_in.loc[ood_mask, col] = "(C1) Unseen Class"
    metrics = compute_view_metrics(eval_hparams, dset=id_dset, split=split, filter_str=filter_str)
    print("Peds SickKids Test Accuracy:")
    print(json.dumps({k:v for k,v in metrics.items() if k.startswith("acc")}, indent=4))

    # Add OOD data from Stanford
    ood_dset = "peds_renal_stanford"
    df_preds_stanford = eval_hparams.get_predictions(dset=ood_dset, split=split)
    metrics = compute_view_metrics(eval_hparams, dset=ood_dset, split=split, filter_str=filter_str)
    print("Peds Stanford Test Accuracy:")
    print(json.dumps({k:v for k,v in metrics.items() if k.startswith("acc")}, indent=4))

    # Split into seen and unseen classes
    ood_mask = ~df_preds_stanford["view"].isin(id_labels)
    df_preds_stanford.loc[~ood_mask, col] = "(C2) Age"
    df_preds_stanford.loc[ood_mask, col] = "(C2) Age + Unseen Class"

    #  Concatenate
    df_preds = pd.concat([df_preds_in, df_preds_stanford], ignore_index=True)

    # Create violin plot
    order = ["(C1) Inlier", "(C2) Age", "(C1) Unseen Class", "(C2) Age + Unseen Class"]
    viz_utils.numplot(
        df_preds,
        plot_type="violin", split=True, inner="quart",
        hue=True, hue_order=[True, False], legend=False,      # HACK: To fix mirroring
        order=order,
        x=ood_col,
        y=col,
        tick_params={"labelbottom": False},
        xlabel="",
        ylabel="",
        palette=["#C78E72"],
        ax=ax,
    )
    ax = plt.gca() if ax is None else ax
    inlier_indices = [idx for idx, label in enumerate(order) if "Unseen Class" not in label]
    color_violin_error_by_threshold(ax, score_threshold, inlier_indices=inlier_indices)
    return ax


################################################################################
#                          Figure 3 Helper Functions                           #
################################################################################
def create_figure_3_diseases(ax=None, legend=False, **kwargs):
    # Set color palette
    palette = [
        "#6E82B5",  # Dusty Blue
        "#C78E72",  # Muted Clay
        "#F6D07F",  # Warm Yellow
    ]

    # Get data for figure 3
    # NOTE: Assumes it's sorted by disease severity
    df_diseases = create_table_3(save_dir=None, **kwargs)
    df_diseases = df_diseases.reset_index()

    # Create a bar plot for % Out (id_fpr)
    ax = sns.barplot(
        data=df_diseases,
        x=df_diseases.index,
        y="id_fpr",
        hue="dset",
        palette=palette,
        ax=ax
    )

    # Create a line plot for Δ Accuracy (id_ood-acc_diff)
    ax2 = ax.twinx()
    for dset in df_diseases["dset"].unique():
        df_curr = df_diseases[df_diseases["dset"] == dset]
        sns.lineplot(
            data=df_curr,
            x=df_curr.index,
            y="id_ood-acc_diff",
            color="black",
            marker="o",
            linewidth=7,
            markersize=20,
            ax=ax2,
        )

    # Customize the plot
    ax.set_ylabel("% Outliers")
    ax2.set_ylabel("Δ Accuracy (Inliers vs. Outliers)")
    ax.set_xlabel("Disease Severity")
    ax.set_xticks([])
    ax.set_xticks(range(len(df_diseases)))

    # Set y-axis limits
    ax.set_ylim(0, 100)
    ax2.set_ylim(0, 100)

    # Remove tick labels for x-axis and ticker for y-axis
    ax.tick_params(axis="x", labelbottom=False)
    ax2.tick_params(axis="y", right=False)

    # Combine legends
    if legend:
        lines, labels = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines + lines2, labels + labels2, loc="upper left", bbox_to_anchor=(1.1, 1))
    else:
        ax.get_legend().remove()

    return plt.gca()


def create_figure_3_label_imbalance(ax1=None, ax2=None, legend=False, **kwargs):
    palette = [
        "#7D85A7",  # Slate Blue
        "#F4A2A2",  # Light Coral Red
    ]

    # Get imbalanced data
    df_label_imb = create_table_4(save_dir=None, **kwargs).reset_index()
    df_label_imb = df_label_imb.rename(columns={
        "% All": "All",
        "% Inliers": "Inlier",
    })

    # Split into two cases: imbalanced vs. balanced
    balanced_mask = df_label_imb["Dataset"] == "adult_knee"
    df_balanced = df_label_imb[balanced_mask]
    df_imbalanced = df_label_imb[~balanced_mask]

    # For imbalanced, sample largest and smallest classes
    df_imbalanced = df_imbalanced.groupby("Dataset").apply(
        lambda df: pd.concat([
            df[df["All"] == df["All"].min()],
            df[df["All"] == df["All"].max()],
        ]),
        include_groups=True
    ).reset_index(drop=True)

    # For balanced, simply sort by All and Inliers
    df_balanced = df_balanced.sort_values(by=["All", "Inlier"])

    # 1. Imbalanced Datasets
    df_label_imb_melted = df_imbalanced.melt(
        id_vars=["view", "Dataset"],
        value_vars=["All", "Inlier"], 
        var_name="Category",
        value_name="Percentage",
    )
    ax1 = viz_utils.catplot(
        df_label_imb_melted,
        plot_type="bar",
        x="view", y="Percentage",
        hue="Category",
        xlabel="",
        ylabel="Percentage",
        y_lim=(0, 100),
        tick_params={"labelbottom": False},
        legend=legend,
        palette=palette,
        ax=ax1,
    )

    # 2. Balanced Datasets
    df_balanced = df_balanced.melt(
        id_vars=["view", "Dataset"],
        value_vars=["All", "Inlier"], 
        var_name="Category",
        value_name="Percentage",
    )
    ax2 = viz_utils.catplot(
        df_balanced,
        plot_type="bar",
        x="view", y="Percentage",
        hue="Category",
        xlabel="",
        ylabel="Percentage",
        y_lim=(0, 50),
        tick_params={"labelbottom": False},
        legend=legend,
        palette=palette,
        ax=ax2,
    )

    return ax1, ax2


################################################################################
#                             Supplementary Figure                             #
################################################################################
def create_supplemental_video(exp_name=None, save_dir=constants.DIR_FINDINGS, ood_col="ood-mls", **kwargs):
    # Load experiment
    exp_name = exp_name or "exp_peds_renal_sickkids-baseline-aug"
    eval_hparams = EvalHparams(exp_name=exp_name)
    eval_hparams.load_hyperparameters()
    exp_hparams = eval_hparams.exp_hparams

    # Get optimal threshold using ID and HP-A validation sets
    score_threshold = get_hocuspocus_validation_thresholds(eval_hparams, split="val", ood_col=ood_col)

    # Load inference for HP-A test dataset
    df_preds = eval_hparams.get_predictions(dset="hocuspocus_atlas_without_bg", split="test")

    # Identify video with the most amount of flipping
    df_preds["is_ood"] = df_preds[ood_col] > score_threshold
    num_flips = df_preds.groupby("video_id")["is_ood"].apply(count_flips)
    video_id = num_flips.index[num_flips.argmax()]
    df_video = df_preds[df_preds["video_id"] == video_id]

    # Create GIF
    create_ood_gif(
        img_paths=df_video["path"].tolist(),
        ood_scores=df_video[ood_col].tolist(),
        threshold=score_threshold,
        font_size=40,
        save_path=os.path.join(save_dir, f"supplemental_video.gif"),
        frame_duration=200,
        **kwargs,
    )


def create_ood_gif(
        img_paths, ood_scores, threshold,
        save_path="ood_animation.gif", 
        font_size=40,
        frame_duration=200,
        text_offset=30,
        target_size=(512, 512),
        border_width=5,
    ):
    """
    Create a GIF showing OOD/ID classification for each frame.

    Parameters
    ----------
    img_paths : list
        List of paths to input images
    ood_scores : list
        List of OOD scores corresponding to images
    threshold : float
        OOD threshold (scores > threshold = OOD)
    save_path : str, optional
        Output GIF filename, by default "ood_animation.gif"
    font_size : int, optional
        Font size for annotations, by default 40
    frame_duration : int, optional
        Duration per frame in milliseconds, by default 500
    text_offset : int, optional
        Vertical offset from bottom of image, by default 30
    target_size : tuple, optional
        Target size for resizing images, by default (512, 512)
    border_width : int, optional
        Width of border around image, by default 5
    """
    # Validate inputs
    if len(img_paths) != len(ood_scores):
        raise ValueError("img_paths and ood_scores must be same length")
    # Load font (use default if not found)
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default(size=font_size)
    frames = []
    # Create annotated frames
    for img_path, score in zip(img_paths, ood_scores):
        # Open image
        with Image.open(img_path) as img:
            # Convert to RGB if needed
            if img.mode != "RGB":
                img = img.convert("RGB")
            # Pad image to 1:1 aspect ratio
            max_dim = max(img.size)
            pad_width = (max_dim - img.width) // 2
            pad_height = (max_dim - img.height) // 2
            padded_img = Image.new("RGB", (max_dim, max_dim), (0, 0, 0))  # Black padding
            padded_img.paste(img, (pad_width, pad_height))
            # Resize to target size
            resized_img = padded_img.resize(target_size, Image.Resampling.LANCZOS)
            # Determine classification and color
            classification = "OOD" if score > threshold else "ID"
            color = "red" if classification == "OOD" else "green"
            # Create a new image with border
            bordered_img = Image.new("RGB", (target_size[0] + 2 * border_width, target_size[1] + 2 * border_width), color)
            bordered_img.paste(resized_img, (border_width, border_width))
            # Create draw object
            draw = ImageDraw.Draw(bordered_img)
            # Create annotation text
            text = f"Score: {score:.2f} | {classification}"
            # Calculate text position (centered at bottom)
            text_bbox = draw.textbbox((0, 0), text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            x = (bordered_img.width - text_width) // 2
            y = bordered_img.height - text_height - text_offset
            # Add text with outline for better visibility
            draw.text(
                (x, y), 
                text, 
                font=font, 
                fill=color,
                stroke_width=2,
                stroke_fill="black"
            )
            frames.append(bordered_img.copy())
    # Save as GIF
    frames[0].save(
        save_path,
        save_all=True,
        append_images=frames[1:],
        duration=frame_duration,
        loop=0  # Infinite loop
    )
    return save_path


################################################################################
#                               Compute Metrics                                #
################################################################################
def compute_view_metrics(eval_hparams, dset=None, split="test", filter_str=None):
    eval_hparams.load_hyperparameters()
    exp_hparams = eval_hparams.exp_hparams
    dset = dset or exp_hparams["dset"]

    # Get ID labels and mapping from encoded prediction to label
    id_labels = get_id_labels(exp_hparams)
    idx_to_label = {idx: label for idx, label in enumerate(id_labels)}
    label_to_idx = {label: idx for idx, label in idx_to_label.items()}

    # Load inference
    df_preds = eval_hparams.get_predictions(dset=dset, split=split)

    # Get labels
    df_preds["label"] = df_preds["view"].map(label_to_idx.get)

    # Filter for samples with in-distribution labels
    df_preds = df_preds[df_preds["view"].isin(id_labels)].copy()

    # Map predictions to view labels
    df_preds["pred_view"] = df_preds["pred"].map(lambda x: idx_to_label[int(x)])
    df_preds["is_correct"] = df_preds["view"] == df_preds["pred_view"]

    # Prepare return
    prop_to_perc = lambda x: round(x * 100, 2)
    ret = {
        "acc": prop_to_perc(df_preds["is_correct"].mean()),
        "label_counts": df_preds["view"].value_counts()
    }

    # Apply filters using query string
    if filter_str:
        df_preds_filtered = df_preds.query(filter_str)
        ret["acc-filtered"] = prop_to_perc(df_preds_filtered["is_correct"].mean())
        df_preds_filtered_opp = df_preds.query(f"~({filter_str})")
        ret["acc-filtered_opposite"] = prop_to_perc(df_preds_filtered_opp["is_correct"].mean())
        ret["label_counts_filtered"] = df_preds_filtered["view"].value_counts()

    return ret


################################################################################
#                            Plot Helper Functions                             #
################################################################################
def color_violin_error_by_threshold(ax, score_threshold, inlier_indices=None):
    """
    Color violin plots by error type.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes containing violin plot
    score_threshold : float
        Threshold value to split errors
    inlier_indices : list of int
        List of violin indices that are inliers (so green should be on the left)
    """
    # Color by error (green=correct, false=misclassified)
    for idx, violin in enumerate(ax.collections):
        vertices = violin.get_paths()[0].vertices
        colors = ["#FF7F4C", "#A9D9B2"]
        # If violin is for inlier, color green on the left
        if inlier_indices and idx in inlier_indices:
            colors = colors[::-1]

        # Fill left side
        left_side = vertices[vertices[:, 0] <= score_threshold]
        ax.fill(left_side[:, 0], left_side[:, 1], color=colors[0], alpha=0.8)

        # Fill right side
        right_side = vertices[vertices[:, 0] > score_threshold]
        ax.fill(right_side[:, 0], right_side[:, 1], color=colors[1], alpha=0.8)

    # Add threshold line
    ax.axvline(score_threshold, color="black", linestyle="--", linewidth=2)


################################################################################
#                           Metric Helper Functions                            #
################################################################################
def compute_grouped_ood_metrics(
        df_preds_in, df_preds_out,
        groupby="view",
        ood_col="ood-mls",
        agg_col=None,
    ):
    """
    Compute OOD metrics for each group in `groupyby` and optional

    Parameters
    ----------
    df_preds_in : pd.DataFrame
        Predictions for in-distribution data
    df_preds_out : pd.DataFrame
        Predictions for OOD data
    groupby : str
        Name of column to group rows and compute metrics for each group
    ood_col : str
        Name of column with OOD score
    agg_col : str
        Name of sub-group column that requires aggregating OOD scores over, such
        as video ID

    Returns
    -------
    pd.DataFrame
        Metric table, where each row corresponds to a group in `groupby` col
    """
    scores_in = df_preds_in[ood_col]
    unique_vals = df_preds_out[groupby].unique().tolist()
    accum_metrics = []
    for val in unique_vals:
        df_curr = df_preds_out[df_preds_out[groupby] == val]
        scores_out = df_curr[ood_col]

        # Compute metrics on subset
        curr_metrics = {
            groupby: val,
            "ood_method": ood_col.split("ood-")[-1],
        }
        
        # CASE 1: Not aggregating
        if agg_col is None:
            curr_metrics.update(compute_all_ood_metrics(scores_in, scores_out))
        # CASE 2: Aggregating over column
        # NOTE: Use avg, min and max OOD score per group
        else:
            ret = compute_agg_ood_metrics_table(
                df_preds_in, df_curr,
                ood_col=ood_col,
                agg_col=agg_col,
            )
            curr_metrics.update(ret[1])
        accum_metrics.append(curr_metrics)
    df_accum = pd.DataFrame(accum_metrics).set_index(groupby)
    return df_accum


def compute_agg_ood_metrics_table(
        df_preds_in, df_preds_out,
        ood_col="ood-mls",
        agg_col=None,
        **metric_kwargs,
    ):
    """
    For OOD data with defined groupings (e.g., videos), compute metrics using
    average, worst and best case OOD scores in each groupings.

    Parameters
    ----------
    df_preds_in : pd.DataFrame
        Predictions for in-distribution data
    df_preds_out : pd.DataFrame
        Predictions for OOD data
    ood_col : str
        Name of column with OOD score
    agg_col : str
        Name of column with groupings to aggregate over (e.g., video_id)

    Returns
    -------
    tuple of (dict, str)
        (i) Contains metric for each of average, min and max OOD score aggregation
        (ii) Formatted string to display "avg (min, max)"
    """
    assert agg_col in df_preds_out.columns.tolist(), \
        f"Aggregation column `{agg_col}` doesn't exist in OOD predictions!"

    # Get ID scores
    scores_in = df_preds_in[ood_col]

    # Get OOD scores, aggregating by average, worst and best
    ood_scores_avg = df_preds_out.groupby(agg_col)[ood_col].mean()
    ood_scores_min = df_preds_out.groupby(agg_col)[ood_col].min()
    ood_scores_max = df_preds_out.groupby(agg_col)[ood_col].max()

    # Compute metrics in average, worst-case and best-case
    metrics_avg = compute_all_ood_metrics(scores_in, ood_scores_avg, **metric_kwargs)
    metrics_min = compute_all_ood_metrics(scores_in, ood_scores_min, **metric_kwargs)
    metrics_max = compute_all_ood_metrics(scores_in, ood_scores_max, **metric_kwargs)

    # Format
    metrics = metrics_avg.keys()
    presented_metrics = {}
    for m in metrics_avg.keys():
        if m in ["auroc", "fpr95tpr"]:
            presented_metrics[f"{m}_min"] = metrics_min[m]
            presented_metrics[f"{m}_max"] = metrics_max[m]
            presented_metrics[f"{m}_avg"] = metrics_avg[m]
        else:
            presented_metrics[f"{m}_avg"] = metrics_avg[m]

    # Prepare return
    agg_to_scores = {
        "avg": metrics_avg,
        "min": metrics_min,
        "max": metrics_max,
    }

    return agg_to_scores, presented_metrics


def compute_all_ood_metrics(
        scores_in, scores_out,
        metrics=("auroc", "fpr95tpr", "fnr100tnr"),
        key_suffix=None,
    ):
    """
    Compute OOD metrics for the given scores

    Parameters
    ----------
    scores_in : array-like
        ID scores
    scores_out : array-like
        OOD scores
    base_metrics : list of str
        List of metrics to compute in addition to fnr100
    key_suffix : str, optional
        Suffix to append to each metric name in dictionary

    Returns
    -------
    dict
        Dictionary containing the following metrics:
            auroc: Area under the ROC curve
            fpr95tpr: False positive rate at 95% true positive rate
            fnr100tnr: False negative rate at 100% true negative rate
    """
    oodeel_metrics = [m for m in metrics if m != "fnr100tnr"]
    curr_metrics = {}
    # 1. AUROC or FPR/FNR at 1-99% TPR/TNR
    if oodeel_metrics:
        curr_metrics.update(bench_metrics((scores_in, scores_out), metrics=oodeel_metrics))

    # 2. FNR @ 100% TNR
    if "fnr100tnr" in metrics:
        curr_metrics["fnr100tnr"] = compute_fnr100tnr(scores_in, scores_out)

    # Append suffix if provided
    if key_suffix:
        curr_metrics = {f"{k}{key_suffix}": v for k, v in curr_metrics.items()}

    # Convert each metric to a percentage
    for name, metric_val in curr_metrics.items():
        curr_metrics[name] = round(100 * float(metric_val), 1)

    return curr_metrics


def compute_fnr100tnr(scores_in, scores_out):
    """
    Compute False Negative Rate at 100% True Negative Rate

    Parameters
    ----------
    scores_in : array-like
        ID scores
    scores_out : array-like
        OOD scores

    Returns
    -------
    float
        Contains FNR at 100 TPR
    """
    max_id_score = max(scores_in)
    scores_out = np.array(scores_out)
    return float((scores_out <= max_id_score).mean())


def compute_auroc(scores_in, scores_out):
    """
    Computes AUROC given ID and OOD scores

    Parameters
    ----------
    scores_in : array-like
        ID scores
    scores_out : array-like
        OOD scores

    Returns
    -------
    float
        AUROC
    """
    scores = np.concatenate([scores_in, scores_out])
    labels = np.concatenate([[0] * len(scores_in), [1] * len(scores_out)])
    return skmetrics.roc_auc_score(labels, scores)


################################################################################
#                               Helper Functions                               #
################################################################################
def get_id_labels(exp_hparams):
    """
    Retrieve ID labels for the given experiment hyperparameters

    Parameters
    ----------
    exp_hparams : dict
        Experiment hyperparameters

    Returns
    -------
    list of str
        List of ID labels
    """
    dset = exp_hparams["dset"]
    label_col = exp_hparams["label_col"]

    # Get OOD labels
    ood_labels = exp_hparams.get("exclude_labels")
    # CASE 1: Renal dataset (Bladder is OOD)
    if not ood_labels and "renal" in dset:
        ood_labels = ["Bladder"]

    # Get ID labels
    id_labels = constants.DSET_TO_COL_TO_CLASSES[dset][label_col]
    id_labels = [l for l in id_labels if not ood_labels or l not in ood_labels]
    return id_labels


def convert_to_dict_dataset(dataset, columns=None):
    """
    Convert torch Dataset to oodeel.DictDataset

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        PyTorch Dataset, where each item is a dictionary
    columns : list, optional
        List of keys to specify for each item (if tuple). If each item is a
        dictionary, then the keys will be inferred from the first item

    Returns
    -------
    oodeel.datasets.torch_data_handler.DictDataset
        Dataset format used by oodeel for post-hoc evaluation
    """
    # Infer columns
    if not columns:
        first_item = dataset[0]
        if not isinstance(first_item, dict):
            raise RuntimeError(
                "[convert_to_dict_dataset] Please provide `keys` explicitly, "
                "if each dataset item is not a dict!"
            )
        columns = list(first_item.keys())

    # Convert to DictDataset
    dict_dataset = DictDataset(dataset, columns)
    return dict_dataset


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

    # Final portion of path will be the split + simulated noise/blur
    split_w_suffix = eval_hparams["split"] 
    for key in ["blur", "noise"]:
        val = eval_hparams[key]
        if val:
            split_w_suffix += f"_{key}={val}"

    # Create inference directory path
    base_save_dir = os.path.join(
        dir_inference,
        eval_hparams["exp_name"],
        eval_hparams["dset"],
        split_w_suffix,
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
    pred = torch.argmax(out, dim=1).detach().cpu().numpy()
    # Convert to probabilities
    prob = F.softmax(out, dim=1).detach().cpu().numpy()

    # Save class probabilities, probability, and predicted label
    accum_ret["class_probs"] = [json.dumps([round(float(i), 4) for i in prob[i]]) for i in range(prob.shape[0])]
    accum_ret["prob"] = [round(prob[i].max(), 4) for i in range(prob.shape[0])]
    accum_ret["out"] = [round(float(out[i].max().detach().cpu()), 4) for i in range(out.shape[0])]
    accum_ret["pred"] = [idx_to_label.get(pred[i], pred[i]) for i in range(pred.shape[0])]

    return accum_ret


def count_flips(arr):
    """
    Count number of element flips in a list

    Parameters
    ----------
    arr : list
        List of items

    Returns
    -------
    int
        Number of flips
    """
    last = None
    num_flips = 0
    for i in arr:
        if i != last:
            num_flips += 1
        last = i
    return num_flips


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
    # Don't discard null, if the evaluation dataset is the same as training
    # NOTE: This will prevent discarding
    if eval_hparams["dset"] == exp_hparams["dset"] and eval_hparams["split"] != "train":
        exp_hparams["keep_null"] = True

    # Load metadata
    # 1. Get training metadata
    # NOTE: Need to perform split in data module
    dm = dataset.ViewDataModule(exp_hparams)
    dm.setup()
    df_train = dm.filter_metadata(split="train")

    # 2. Get evaluation split
    # CASE 1: Dataset is the same as in training
    if exp_hparams["dset"] == eval_hparams["dset"]:
        df_split = dm.filter_metadata(dset=eval_hparams["dset"], split=eval_hparams["split"])
        if len(df_split) == 0:
            assert False, "Unexpected error! Filtered metadata is empty..."
    # CASE 2: HocusPOCUS dataset
    elif eval_hparams["dset"].startswith("hocuspocus_"):
        hp_dset = "_".join(eval_hparams["dset"].split("_")[1:])
        hp_split = f"ood_{eval_hparams['split']}" if eval_hparams['split'] else None
        load_metadata_kwargs = {"dataset_name": hp_dset, "split": hp_split}
        if hp_dset.startswith("atlas"):
            background = "_".join(hp_dset.split("_")[1:])
            assert background in ["with_bg", "without_bg"]
            load_metadata_kwargs["separate_background"] = (background == "without_bg")
            load_metadata_kwargs["dataset_name"] = hp_dset.split("_")[0]
        assert load_metadata_kwargs["dataset_name"] in ["atlas", "quality", "noise"]
        df_split = load_hocuspocus_metadata(**load_metadata_kwargs)
        df_split["dset"] = hp_dset
    # CASE 3: Dataset is different from the one in training
    else:
        # Load metadata
        # NOTE: When doing inference, do not filter negatives by default
        df_split = dataset.load_metadata(
            dset=eval_hparams["dset"],
            label_col=exp_hparams["label_col"],
        )
        # Filter on split
        df_split = df_split[df_split["split"] == eval_hparams["split"]]

    # Reset index
    df_split = df_split.reset_index(drop=True)
    # Add temporary label column
    label_col = exp_hparams["label_col"]
    unique_labels, unique_enc_labels = dm.get_unique_labels()
    if label_col not in df_split.columns:
        LOGGER.info(
            f"[Infer] Dset `{eval_hparams['dset']}` is missing label columns "
            f"`{label_col}`! Inserting placeholder..."
        )
        df_split[label_col] = -1.
    elif not set(df_split[label_col].unique().tolist()).issubset(set(unique_labels)) \
            and not set(df_split[label_col].unique().tolist()).issubset(set(unique_enc_labels)):
        LOGGER.info(
            f"[Infer] Dset `{eval_hparams['dset']}` has invalid labels in "
            f"`{label_col}`! Inserting placeholder..."
        )
        label_map = dict(zip(unique_labels, unique_enc_labels))
        df_split[label_col] = df_split[label_col].map(lambda x: label_map.get(x, -1))

    # Add image transforms for GaussianBlur and SpeckleNoise
    transforms = {}
    blur_sigma = eval_hparams["blur"]
    noise_var = eval_hparams["noise"]
    if blur_sigma:
        LOGGER.info(f"[Inference] Adding Gaussian Blur Transform: {blur_sigma}")
        key = "post-processing"
        transforms[key] = [transforms[key]] if key in transforms else []
        transforms[key].append(T.GaussianBlur(kernel_size=5, sigma=blur_sigma))
        transforms[key] = T.Compose(transforms[key])
    if noise_var:
        LOGGER.info(f"[Inference] Adding SpeckleNoise Transform: {noise_var}")
        key = "post-processing"
        transforms[key] = [transforms[key]] if key in transforms else []
        transforms[key].append(SpeckleNoise(noise_var))
        transforms[key] = T.Compose(transforms[key])
    transforms = transforms if transforms else None

    # Define dataset to load data
    train_dataset = dataset.ViewDatasetDataframe(df_train, exp_hparams, transforms=transforms)
    infer_dataset = dataset.ViewDatasetDataframe(df_split, exp_hparams)

    # Skip, if already exists and is complete
    if os.path.exists(pred_save_path):
        df_curr = pd.read_csv(pred_save_path)
        # If all columns already exist, then skip
        cols = ["ood-" + k.lower() for k in list(OOD_METHODS.keys())]
        if set(cols).issubset(set(df_curr.columns)):
            LOGGER.info(f"[Infer] Inference already exists! Skipping...")
            return

    # Store model predictions
    df_preds = predict_with_dataset(model, infer_dataset)
    df_split = pd.concat([df_split, df_preds], axis=1)

    # Compute OOD scores
    df_scores_out = pd.DataFrame(compute_scores_out(model.network, infer_dataset, train_dataset))
    df_scores_out = df_scores_out.round(decimals=5)
    df_split = pd.concat([df_split, df_scores_out], axis=1)

    # Save predictions
    df_split.to_csv(pred_save_path, index=False)


################################################################################
#                                User Interface                                #
################################################################################
if __name__ == "__main__":
    Fire({
        "main": EvalHparams,
        # "create_paper_results": create_paper_results_by_method,
        "create_table_1": create_table_1,
        # "create_table_3": create_table_3,
        # "create_table_4": create_table_4,
        # "create_figure_2": create_figure_2,
        # "create_figure_3": create_figure_3,
    })
