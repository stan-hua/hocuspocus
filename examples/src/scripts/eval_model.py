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
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from fire import Fire
from oodeel.methods import *
from oodeel.datasets import OODDataset
from oodeel.datasets.torch_data_handler import DictDataset
from oodeel.eval.metrics import bench_metrics
from sklearn import metrics as skmetrics
from torchvision.io import read_image
from tqdm import tqdm

# Custom libraries
from config import constants
from src.utils.data import load_data, dataset, utils as data_utils, viz_data
from src.utils.model import load_model


# Load hocuspocus library
# TODO: Remove after packaging
sys.path.append(os.path.dirname(constants.DIR_PROJECT))
from hocuspocus import HocusPocusDataset, load_hocuspocus_metadata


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
    # "ODIN": ODIN(),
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
    ood_dset_kwargs = {"backend": "torch", "input_key": "img"}
    if train_dataset is not None:
        train_dict_dataset = convert_to_dict_dataset(train_dataset)
        ds_train = OODDataset(train_dict_dataset, **ood_dset_kwargs).prepare(
            batch_size=batch_size, shuffle=True, num_workers=min(8, os.cpu_count()),
        )
    test_dict_dataset = convert_to_dict_dataset(test_dataset)
    ds_test = OODDataset(test_dict_dataset, **ood_dset_kwargs).prepare(
            batch_size=batch_size, num_workers=min(8, os.cpu_count()))

    # Store OOD scores for each OOD method
    method_to_scores = {}
    for ood_name, ood_method_obj in OOD_METHODS.items():
        print("Starting to evaluate OOD method: " + ood_name)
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

    return method_to_scores


################################################################################
#                              Specific Questions                              #
################################################################################
def create_table_1(exp_names=None, save_dir=constants.DIR_FINDINGS, **kwargs):
    # Default arguments
    exp_names = exp_names or [
        "exp_adult_knee-baseline-aug",
        "exp_fetal-baseline-aug",
        "exp_peds_renal_sickkids-baseline-aug",
    ]

    # For each experiment, compute stratified metrics over HP-Atlas, HP-Quality and HP-Noise
    exp_name_to_metrics = {}
    for exp_name in exp_names:
        # Load experiment hyperparameters
        eval_hparams = EvalHparams(exp_name=exp_name)
        eval_hparams.load_hyperparameters()
        df_atlas = stratify_hp_atlas_metrics(eval_hparams, **kwargs)
        df_quality = stratify_hp_quality_metrics(eval_hparams, **kwargs)
        df_noise = stratify_hp_noise_metrics(eval_hparams, **kwargs)
        df_atlas["OOD Dataset"] = "Atlas"
        df_quality["OOD Dataset"] = "Quality"
        df_noise["OOD Dataset"] = "Noise"
        df_metrics = pd.concat([df_atlas, df_quality, df_noise]).dropna(axis=1)
        df_metrics = df_metrics.reset_index().set_index(["OOD Dataset", "Category"])
        df_metrics = df_metrics[["auroc", "fpr95tpr", "fnr100tnr"]]
        exp_name_to_metrics[exp_name] = df_metrics
        # Save to directory, if specified
        if save_dir:
            save_path = os.path.join(save_dir, exp_name, "table_1.csv")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df_metrics.to_csv(save_path)

    return exp_name_to_metrics


################################################################################
#                           Metric Helper Functions                            #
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
    df_metric_views["Category"] = ["Worst View", "Best View"]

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
    df_ood_curr["Category"] = df_ood_curr["cone_angle"].map(lambda x: "Rectangle-Shape" if x == 0 else "Cone-Shape")
    df_metric_shape = compute_grouped_ood_metrics(
        df_preds_in, df_ood_curr,
        groupby="Category",
        **shared_kwargs,
    ).loc[["Rectangle-Shape", "Cone-Shape"]]

    # 2. Simulated Noise Intensity
    map_score = {
        0.1: "Low",
        0.5: "Low",
        1.: "Medium",
        2.: "Medium",
        4.: "High",
    }
    df_ood_curr = df_preds_out.copy()
    df_ood_curr["Category"] = df_ood_curr["noise_scale"].map(lambda x: map_score[x])
    df_metric_noise = compute_grouped_ood_metrics(
        df_preds_in, df_ood_curr,
        groupby="Category",
        **shared_kwargs,
    ).loc[["Low", "Medium", "High"]]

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
            # Store formatted string for avg (min, max) metrics
            curr_metrics.update(ret[1])

            # Also store just the average
            metrics_avg_agg = {k+"_avg": v for k,v in ret[0]["avg"].items()}
            curr_metrics.update(metrics_avg_agg)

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
    metric_to_str = {}
    for m in metrics_avg.keys():
        if m == "auroc":
            metric_to_str[m] = "{:.1f} ({:.1f}, {:.1f})".format(metrics_avg[m], metrics_min[m], metrics_max[m])
        elif m == "fpr95tpr":
            metric_to_str[m] = "{:.1f} ({:.1f})".format(metrics_avg[m], metrics_min[m])
        else:
            metric_to_str[m] = "{:.1f}".format(metrics_avg[m])

    # Prepare return
    agg_to_scores = {
        "avg": metrics_avg,
        "min": metrics_min,
        "max": metrics_max,
    }

    return agg_to_scores, metric_to_str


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
        curr_metrics.update(compute_fnr100tnr(scores_in, scores_out))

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
    dict
        Mapping of "fnr100tnr" to value
    """
    max_id_score = max(scores_in)
    scores_out = np.array(scores_out)
    ret = {"fnr100tnr": float((scores_out <= max_id_score).mean())}
    return ret


################################################################################
#                               Helper Functions                               #
################################################################################
def convert_to_dict_dataset(dataset, keys=None):
    """
    Convert torch Dataset to oodeel.DictDataset

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        PyTorch Dataset, where each item is a dictionary
    keys : list, optional
        List of keys to specify for each item (if tuple). If each item is a
        dictionary, then the keys will be inferred from the first item

    Returns
    -------
    oodeel.datasets.torch_data_handler.DictDataset
        Dataset format used by oodeel for post-hoc evaluation
    """
    # Infer keys
    if not keys:
        first_item = dataset[0]
        if not isinstance(first_item, dict):
            raise RuntimeError(
                "[convert_to_dict_dataset] Please provide `keys` explicitly, "
                "if each dataset item is not a dict!"
            )
        keys = list(first_item.keys())

    # Convert to DictDataset
    dict_dataset = DictDataset(dataset, output_keys=keys)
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
        df_split[label_col] = -1.

    # Define dataset to load data
    train_dataset = dataset.ViewDatasetDataframe(df_train, exp_hparams)
    infer_dataset = dataset.ViewDatasetDataframe(df_split, exp_hparams)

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
        "create_table_1": create_table_1,
    })
