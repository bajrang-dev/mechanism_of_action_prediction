# Predicting Compound Mechanism of Action

I wanted to see if looking at both a compound's structure and the changes it causes in cells could help predict how it works. I trained models on Cell Painting images and molecular fingerprints to classify **230 compounds across 10 mechanisms of action**.

The best model for classifying compounds joined the image and fingerprint features directly. It reached **73.91% accuracy** and **0.7024 macro F1** on the test set.

[Data](#data) · [Model workflow](#model-workflow) · [Results](#results) · [Run the notebooks](#run-the-notebooks)

## Data

![Cell Painting fluorescence image of U2OS cells with bright nuclei and green cytoplasm](docs/images/cell-painting.png)

*U2OS cells treated with blebbistatin. The scale bar is 20 µm. Cropped from [Harrison et al., Figure 1](https://doi.org/10.1371/journal.pcbi.1011323.g001), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

I used five-channel fluorescence images of human U2OS cells. For each compound, I used RDKit to turn its SMILES string into a 2,048-bit Morgan fingerprint, which records features of its chemical structure. I kept all images of a compound in the same split so that the test set contained compounds the models had never seen.

| Training | Validation | Test |
| :---: | :---: | :---: |
| 184 compounds | 23 compounds | 23 compounds |

### Download the image data

Download the [Cell Painting dataset on Kaggle](https://www.kaggle.com/datasets/bajrang7/cellpaintingdataset). The original microscopy TIFFs are also available from [SciLifeLab](https://doi.org/10.17044/SCILIFELAB.21378906).

The metadata, fingerprints, data split, and trained Transformer checkpoint are in this repository. The prepared image database, `images_1080.sqlite`, takes about **60 GB** of local disk space.

## Model workflow

![Cell Painting images and molecular fingerprints are encoded and combined to predict a compound's mechanism of action](docs/images/model-workflow.svg)

EfficientNet-B0 extracts features from each microscopy image, and a small neural network does the same for the compound's fingerprint. I tried joining those features directly (concatenation) and using a Transformer to combine them. For each compound, I averaged the class probabilities across its images to get one prediction.

## Results

### Test results

The test set had 23 compounds and 690 microscopy fields of view.

| Model | Site accuracy | Site macro F1 | Compound accuracy | Compound macro F1 |
| :--- | ---: | ---: | ---: | ---: |
| Image-only EfficientNet-B0 | 54.35% | 0.5278 | 69.57% | 0.6490 |
| Feature concatenation | 71.30% | 0.6784 | **73.91%** | **0.7024** |
| Transformer fusion | **72.03%** | **0.6831** | **73.91%** | 0.6907 |

Both models that combined images and fingerprints got **17 of 23 compounds** right. The image-only model got 16 right. The Transformer did slightly better on individual images, while concatenation had the best compound macro F1, which gives each mechanism class equal weight.

### Fingerprint-only baselines

| Model | Compound accuracy | Compound macro F1 |
| :--- | ---: | ---: |
| Logistic regression | **69.57%** | **0.6413** |
| Feed-forward neural network | 65.22% | 0.5890 |

Logistic regression did better than the neural network on the 23 validation compounds. The image-based results above came from a separate test set.

## Run the notebooks

Start in the repository folder with Python 3.12 and install the notebook dependencies.

```bash
python -m pip install jupyterlab numpy pandas pillow torch torchvision scikit-learn rdkit tqdm joblib
```

Copy `data_tables/` into `data_raw/` and copy the contents of `processed_/` into a new `processed/` folder. Put `images_1080.sqlite` in `processed/` as well. If you have the original TIFFs, the section below shows how to build the database.

```text
<repository root>/
├── code/
├── data_raw/
│   ├── data_tables/                    # Copy the bundled data_tables/
│   └── Plates/                         # Only needed to build the database from TIFFs
└── processed/
    ├── compound_splits.pkl             # Copy the bundled split file
    ├── images_1080.sqlite              # Download or build locally
    └── models/
        └── transformer_fusion.pt       # Copy the bundled checkpoint
```

Open [results.ipynb](code/results.ipynb) to view the recorded scores. To recompute test scores for the checkpoints in `processed/models/`, run `python -m jupyterlab` and execute the notebook's **Evaluate checkpoints** section. It supports CPU and CUDA.

<details>
<summary>Rebuild the data or rerun training</summary>

Before running the training or preprocessing notebooks, replace the Windows paths in them with the paths on your machine.

To build the database, extract each plate's TIFFs directly into its own `data_raw/Plates/<plate>/` folder. In the preprocessing notebook, replace the example call for a single plate with this loop.

```python
for plate in sorted(plates.iterdir()):
    if plate.is_dir():
        preprocess_folder(plate, database)
```

| Notebook | Purpose |
| :--- | :--- |
| [preprocessing.ipynb](code/preprocessing.ipynb) | Prepare fluorescence TIFFs and store compressed image planes in SQLite. |
| [main.ipynb](code/main.ipynb) | Generate Morgan fingerprints and stratified compound splits. |
| [baselines.ipynb](code/baselines.ipynb) | Train the image-only CNN and fingerprint-only logistic regression and neural network. |
| [model.ipynb](code/model.ipynb) | Train the feature-concatenation model. |
| [transformer_fusion.ipynb](code/transformer_fusion.ipynb) | Train the Transformer fusion model. |

</details>

## Sources

- The images and metadata come from the dataset published by Harrison et al. [Data release](https://doi.org/10.17044/SCILIFELAB.21378906) · [Paper](https://doi.org/10.1371/journal.pcbi.1011323)
- Tian et al. also studied how to combine Cell Painting images with molecular fingerprints. [Paper](https://doi.org/10.1016/j.ailsci.2023.100060) · [Code and metadata](https://github.com/pharmbio/CP-Chem-MoA)
