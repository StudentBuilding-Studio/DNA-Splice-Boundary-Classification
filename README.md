# DNA Splice Boundary Classification

Group16's course project on using basic machine learning to classify 60-base DNA windows as an exon-to-intron boundary (EI) or a non-boundary example (N).

The data comes from the [UCI Molecular Biology (Splice-junction Gene Sequences) dataset](https://archive.ics.uci.edu/dataset/69/molecular+biology+splice+junction+gene+sequences). The scripts clean the data, train logistic regression models, compare them with simple baselines, and evaluate both stratified and gene-grouped cross-validation.

## Run

Install the Python packages:

```bash
pip install numpy pandas scikit-learn matplotlib joblib
```

From this folder, run:

```bash
python train.py
python test.py
```

`train.py` saves the fold models and final model under `models/`. `test.py` reports the evaluation metrics and saves figures under `results/`.
