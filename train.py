from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "splice.data"
MODEL_DIR = BASE_DIR / "models"
FOLD_DIR = MODEL_DIR / "test_folds"
GENE_MODEL_DIR = MODEL_DIR / "by_gene"
GENE_FOLD_DIR = GENE_MODEL_DIR / "test_folds"
FOLD_COUNT = 5
C_VALUES = [0.01, 0.1, 1, 10, 100]


def load_data():
    data = pd.read_csv(
        DATA_FILE,
        header=None,
        names=["label", "name", "seq"],
        skipinitialspace=True,
    )
    data["label"] = data["label"].str.strip().str.upper()
    data["name"] = data["name"].str.strip().str.upper()
    data["seq"] = data["seq"].str.strip().str.upper()
    data = data[data["label"].isin(["EI", "N"])].copy()
    data = data[data["seq"].str.fullmatch("[ACGT]{60}")].copy()
    data = data.drop_duplicates(subset="seq").reset_index(drop=True)
    data["gene"] = data["name"].str.split("-").str[0]
    return data


def encode(seqs):
    base_id = {"A": 0, "C": 1, "G": 2, "T": 3}
    x = np.zeros((len(seqs), 60, 4), dtype=np.float32)

    for row, seq in enumerate(seqs):
        for col, base in enumerate(seq):
            x[row, col, base_id[base]] = 1

    return x.reshape(len(seqs), 240)


def tune_model(x, labels, fold_count, seed, groups=None):
    if groups is None:
        inner_cv = StratifiedKFold(
            n_splits=fold_count,
            shuffle=True,
            random_state=seed,
        )
    else:
        inner_cv = StratifiedGroupKFold(
            n_splits=fold_count,
            shuffle=True,
            random_state=seed,
        )
    search = GridSearchCV(
        LogisticRegression(max_iter=1000),
        param_grid={"C": C_VALUES},
        scoring=make_scorer(f1_score, pos_label="EI"),
        cv=inner_cv,
        refit=True,
    )
    search.fit(x, labels, groups=groups)
    return search.best_estimator_, search.best_params_["C"], search.best_score_


def train_folds(data, model_dir, fold_dir, by_gene=False):
    model_dir.mkdir(exist_ok=True)
    fold_dir.mkdir(exist_ok=True)
    seqs = data["seq"].to_numpy()
    labels = data["label"].to_numpy()
    groups = data["gene"].to_numpy() if by_gene else None

    if by_gene:
        splitter = StratifiedGroupKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=42)
        split_iter = splitter.split(seqs, labels, groups)
    else:
        splitter = StratifiedKFold(n_splits=FOLD_COUNT, shuffle=True, random_state=42)
        split_iter = splitter.split(seqs, labels)

    for fold, (train_idx, test_idx) in enumerate(split_iter, start=1):
        train_groups = groups[train_idx] if by_gene else None
        model, best_c, inner_f1 = tune_model(
            encode(seqs[train_idx]),
            labels[train_idx],
            fold_count=3,
            seed=100 + fold,
            groups=train_groups,
        )

        joblib.dump(
            {"model": model, "best_c": best_c},
            model_dir / f"fold_{fold}.joblib",
        )
        columns = ["label", "seq", "gene"] if by_gene else ["label", "seq"]
        data.iloc[test_idx][columns].to_csv(fold_dir / f"fold_{fold}.csv", index=False)

        extra = ""
        if by_gene:
            test_groups = groups[test_idx]
            overlap = len(set(train_groups) & set(test_groups))
            extra = (
                f", {len(set(train_groups))} train genes, "
                f"{len(set(test_groups))} test genes, {overlap} shared"
            )
        print(
            f"{'Gene-grouped ' if by_gene else ''}fold {fold}: C={best_c:g}, "
            f"inner EI F1={inner_f1:.3f}, {len(train_idx)} training, "
            f"{len(test_idx)} test sequences{extra}"
        )


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    FOLD_DIR.mkdir(exist_ok=True)

    data = load_data()
    seqs = data["seq"].to_numpy()
    labels = data["label"].to_numpy()
    train_folds(data, MODEL_DIR, FOLD_DIR)
    train_folds(data, GENE_MODEL_DIR, GENE_FOLD_DIR, by_gene=True)

    final_model, final_c, final_f1 = tune_model(
        encode(seqs),
        labels,
        fold_count=FOLD_COUNT,
        seed=42,
    )
    joblib.dump(
        {"model": final_model, "best_c": final_c},
        MODEL_DIR / "final_model.joblib",
    )

    print(f"\nClean, unique sequences: {len(data)}")
    print(f"EI: {(labels == 'EI').sum()} | N: {(labels == 'N').sum()}")
    print(f"Final model C: {final_c:g} | inner EI F1: {final_f1:.3f}")
    print(f"Saved final model: {MODEL_DIR / 'final_model.joblib'}")
    print("Run test.py to evaluate both five-fold split methods.")


if __name__ == "__main__":
    main()
