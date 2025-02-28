"""
download_utils.py

Description: Contains helper functions for downloading files from the internet.
"""

# Standard libraries
import os
import urllib.request
import zipfile
from joblib import Parallel, delayed

# Custom libraries
import constants


################################################################################
#                          Download Helper Functions                           #
################################################################################
def download_from_url_parallel(urls, save_paths, save_dir=constants.RAW_DATA_DIR, n_jobs=4, **kwargs):
    """
    Download multiple files from specified URLs in parallel.

    Parameters
    ----------
    urls : list of str
        List of URLs of files to download
    save_paths : list of str
        List of filenames / subpath to download file to
    save_dir : str, optional
        Directory to save files in, by default RAW_DATA_DIR
    unzip : bool, optional
        If True, unzip files after saving, by default False
    **kwargs : dict, optional
        Keyword arguments to pass to `download_from_url`
    """
    n_jobs = min(n_jobs, os.cpu_count())

    # Download files in parallel
    Parallel(n_jobs=n_jobs)(
        delayed(download_from_url)(url, save_path, save_dir, **kwargs)
        for url, save_path in zip(urls, save_paths)
    )


def download_from_url(url, save_name, save_dir=constants.RAW_DATA_DIR, unzip=False):
    """
    Download file from specified URL and save to disk.

    Parameters
    ----------
    url : str
        URL of file to download
    save_name : str
        Name to save file as
    save_dir : str, optional
        Directory to save file in, by default RAW_DATA_DIR
    unzip : bool, optional
        If True, unzip file after saving, by default False

    Returns
    -------
    str
        Path to saved file
    """
    # Download file from the internet
    save_path = os.path.join(save_dir, save_name)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    try:
        urllib.request.urlretrieve(url, save_path)
    except Exception as error_msg:
        print(f"Failed to download file from URL: `{url}`")
        print(f"\tError Message: {error_msg}")
        return None

    # If specified, unzip file
    if unzip:
        assert save_name.endswith(".zip"), "If unzipping, initial save name must end with `.zip`"
        with zipfile.ZipFile(save_path, "r") as zip_handler:
            new_save_path = os.path.join(save_dir, save_name.replace(".zip", ""))
            print(f"Unzipping file: `{save_path}` to `{new_save_path}`")
            zip_handler.extractall(new_save_path)
            print("Unzipping file...DONE")
        save_path = new_save_path

    return save_path
