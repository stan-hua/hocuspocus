<h1 align="center"> HocusPOCUS Benchmark </h1>


<!-- OPTIONAL: Badges with Hyperlinks
<p align="center">
  <a href="[OPT FILL: Path/link to paper]"><img src="https://img.shields.io/badge/arXiv-2405.01535-b31b1b.svg" alt="arXiv"></a>
  <a href="[OPT FILL: Path/link to HuggingFace]"><img src="https://img.shields.io/badge/Hugging%20Face-Organization-ff9d00" alt="Hugging Face Organization"></a>
  <a href="[OPT FILL: Path/link to LICENSE]"><img src="https://img.shields.io/license-MIT-blue/license-MIT-blue.svg" alt="License"></a>
  <a href="[OPT FILL: Path/link to PyPI project]"><img src="https://img.shields.io/pypi/v/[OPT FILL: Name of PyPI package].svg" alt="PyPI version"></a>
</p>
-->

<p align="center">
  ⚡ OOD Detection in 2D Ultrasound View Classification 🚀 ⚡ <br>
</p>

---

## 🌲 About the Repo

<!-- OPTIONAL: Create Repository Structure Automatically
pip install rptree
rptree -d .
[OPT FILL: Copy structure to this README]
-->

```shell
my_project/
├── config/                 # Config directory
│   ├── configspecs/            # Defines parameters for train_model.py
│   └── train_model/            # Contains experiment parameters for train_model.py
├── data/                   # Data directory
│   ├── datasets/               # Contains raw/processed datasets
│   │   ├── metadata/               # Metadata files 
│   │   ├── dataset_A               # Files for dataset A
│   │   └── dataset_B               # Files for dataset B
│   └── save_data/              # Saved artifacts from training/inference
│       ├── train_runs/             # Contains training runs (model checkpoints)
│       ├── predictions/            # Contains model predictions masks
│       ├── findings/               # Contains artifacts related to findings (e.g., tables)
│       └── figures/                # Contains figures
├── slurm/                  # Contains sbatch scripts for running on SLURM server
│   └── logs/                   # Stores logs from SLURM jobs
├── src/
│   └── utils/              # Contains utility funcitons
│       ├── data/               # Dataset utilities
│       ├── model/              # Model definition
│       └── misc/               # Configuration and logging
└── scripts/                # Contains scripts to run
```



## 💴 About the Data

**Data Description**:

1. [K-JoCo] **Adult Knee** ([Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/SKP9IB)) - knee images captured at one of 6 planes
2. [MF-Spain] **Spain Maternal-Fetal** ([Zenodo](https://zenodo.org/records/3904280)) - maternal-fetal images at one of 4 planes
3. [MF-Africa] **Africa Maternal-Fetal** ([Zenodo](https://zenodo.org/records/7540448)) - fetal images at one of 3 planes


## 🏃 Quickstart

**Get Repository:**
```shell
# Download repository 
git clone https://github.com/stan-hua/hocuspocus
cd hocuspocus/examples
```

**Download Requirements:**
```shell
# Option 1. Pip
pip install -r envs/requirements.txt
# Option 2. Conda
conda env create -f envs/conda_env.yml
```

**Setup Data Directory:**
```shell
# Option 1. Simply create a data directory
mkdir data
# Option 2. Link to an existing data directory
ln -s /path/to/separate/data data

export EXAMPLES_DATA_DIR="${PWD}/data"
```


## 🦵 Adult Knee Data
**Make directory:**
```shell
mkdir `${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes`
cd `${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes`
```
**Download zip file from:** https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/SKP9IB#

**Unzip files:**
```shell
unzip -n dataverse_files.zip
mv dataverse_files/data/* ${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes/
unzip -n '${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes/image/ultrasound/*.zip'
```

**Prepare data:**
```shell
python -m scripts.prep_data process_knee_dataset
```

## 🤰 Maternal-Fetal (Spain) Data
**Make directory:**
```shell
mkdir `${EXAMPLES_DATA_DIR}/datasets/fetal_planes`
cd `${EXAMPLES_DATA_DIR}/datasets/fetal_planes`
```
**Download zip file from:** https://zenodo.org/records/3904280/files/FETAL_PLANES_ZENODO.zip?download=1

**Unzip files:**
```shell
unzip -n FETAL_PLANES_ZENODO.zip
mv FETAL_PLANES_ZENODO/* ${EXAMPLES_DATA_DIR}/datasets/fetal_planes/
```
**Prepare data:**
```shell
python -m scripts.prep_data process_fetal_dataset
```

---
## 🤰 Maternal-Fetal (Africa) Data
**Make directory:**
```shell
mkdir `${EXAMPLES_DATA_DIR}/datasets/fetal_planes_africa`
cd `${EXAMPLES_DATA_DIR}/datasets/fetal_planes_africa`
```
**Download tar file from:** https://zenodo.org/records/7540448/files/Zenodo_dataset.tar.xz?download=1

**Extract:**
```shell
tar -xJvf Zenodo_dataset.tar.xz
mv Zenodo_dataset_ZENODO/ ${EXAMPLES_DATA_DIR}/datasets/fetal_planes_africa/images
```
**Prepare data:**
```shell
python -m scripts.prep_data process_fetal_africa_dataset
```



## 👏 Acknowledgements

**Team Members**:
1. [Stanley Hua](mailto:stanley.z.hua@gmail.com)
2. Lauren Erdman

**Collaborators**:
1. SickKids, Urology Clinic
2. Stanford Health Lucille Packard Children's, Urology Clinic
3. Sinai Health, Maternal-Fetal Clinic
4. Ontario Fetal Centre


## Citation

If you find our work useful, please consider citing our paper!

```bibtex
@article{YourName,
  title={Your Title},
  author={Your team},
  journal={Location},
  year={Year}
}
``
