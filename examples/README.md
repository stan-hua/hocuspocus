## Create symbolic link to data directory
```
ln -s $HOME/data/OODUltrasound/examples examples/data
```

---

## Download Datasets

### Set dataset directory
```
export EXAMPLES_DATA_DIR="path/to/data/"
```

### 1. JoCo Knee Planes (from Harvard Dataverse)
1. Make directory
```
mkdir `${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes`
cd `${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes`
```
2. Download zip file from https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/SKP9IB#
3. Unzip files
```
unzip -n dataverse_files.zip
mv dataverse_files/data/* ${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes/
unzip -n '${EXAMPLES_DATA_DIR}/datasets/adult_knee_planes/image/ultrasound/*.zip'
```

### 2. Fetal Planes DB (from Zenodo)
1. Make directory
```
mkdir `${EXAMPLES_DATA_DIR}/datasets/fetal_planes`
cd `${EXAMPLES_DATA_DIR}/datasets/fetal_planes`
```
2. Download zip file from https://zenodo.org/records/3904280/files/FETAL_PLANES_ZENODO.zip?download=1
3. Unzip files
```
unzip -n FETAL_PLANES_ZENODO.zip
mv FETAL_PLANES_ZENODO/* ${EXAMPLES_DATA_DIR}/datasets/fetal_planes/
```

### 3. (Africa) Fetal Planes DB (from Zenodo)
1. Make directory
```
mkdir `${EXAMPLES_DATA_DIR}/datasets/fetal_planes_africa`
cd `${EXAMPLES_DATA_DIR}/datasets/fetal_planes_africa`
```
2. Download zip file from https://zenodo.org/records/7540448/files/Zenodo_dataset.tar.xz?download=1
3. Extract files
```
tar -xJvf Zenodo_dataset.tar.xz
mv Zenodo_dataset_ZENODO/ ${EXAMPLES_DATA_DIR}/datasets/fetal_planes_africa/images
```