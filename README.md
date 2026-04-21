# ML_Project

Unified structure for KNN, logistic regression, linear regression, and SVM experiments.

## Directory Layout

- data/
  - titanic/ (train.csv, test.csv)
  - house/ (house_data.csv)
  - mnist/ (copied from current workspace; currently 0 and 1 folders are available)
  - cifar10/ (placeholder)
- src/
  - data_preprocess.py
  - KNN.py
  - logistic_regression.py
  - linear_regression.py
  - SVM.py
- models/
  - save trained model parameters (*.pkl)
- results/
  - save accuracy logs and figures
- requirements.txt
- main.py

## Quick Start

1. Install dependencies

```bash
pip install -r requirements.txt
```

2. Run a specific algorithm

```bash
python main.py --algo=logistic --data=titanic --process=train
python main.py --algo=knn --data=titanic --process=train
python main.py --algo=linear --data=house --process=train
python main.py --algo=svm --data=titanic --process=train
```

## Notes

- Files were organized by copying from the original homework folders to keep the original directories unchanged.
- `src/KNN.py`, `src/logistic_regression.py`, and `src/linear_regression.py` were updated to read data from `data/` and write outputs to `results/`.
- `data/cifar10/` is reserved and currently does not include the full CIFAR-10 dataset.
