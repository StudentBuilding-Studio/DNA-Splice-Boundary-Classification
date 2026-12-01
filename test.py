from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
FOLD_DIR = MODEL_DIR / "test_folds"
GENE_MODEL_DIR = MODEL_DIR / "by_gene"
GENE_FOLD_DIR = GENE_MODEL_DIR / "test_folds"
RESULT_DIR = BASE_DIR / "results"
FOLD_COUNT = 5


def encode(seqs):
    base_id = {"A": 0, "C": 1, "G": 2, "T": 3}
    x = np.zeros((len(seqs), 60, 4), dtype=np.float32)

    for row, seq in enumerate(seqs):
        for col, base in enumerate(seq):
            x[row, col, base_id[base]] = 1

    return x.reshape(len(seqs), 240)


def get_scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "EI precision": precision_score(y_true, y_pred, pos_label="EI", zero_division=0),
        "EI recall": recall_score(y_true, y_pred, pos_label="EI", zero_division=0),
        "EI F1": f1_score(y_true, y_pred, pos_label="EI", zero_division=0),
    }


def save_confusion_matrix(y_true, y_pred, title, file_name):
    matrix = confusion_matrix(y_true, y_pred, labels=["EI", "N"])
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks([0, 1], labels=["EI", "N"])
    ax.set_yticks([0, 1], labels=["EI", "N"])
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row, col]), ha="center", va="center")

    fig.colorbar(image, ax=ax, label="Number of sequences")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / file_name, dpi=200)
    plt.close(fig)


def save_base_frequencies(seqs, labels):
    positions = list(range(-30, 0)) + list(range(1, 31))
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)

    for ax, base in zip(axes.flat, "ACGT"):
        for label, color in [("EI", "tab:blue"), ("N", "tab:orange")]:
            class_seqs = [seq for seq, answer in zip(seqs, labels) if answer == label]
            rates = [
                sum(seq[i] == base for seq in class_seqs) / len(class_seqs)
                for i in range(60)
            ]
            ax.plot(positions, rates, label=label, color=color)

        ax.axvline(0, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"Base {base}")
        ax.set_xlabel("Position relative to boundary")
        ax.set_ylabel("Frequency")
        ax.legend()

    fig.suptitle("Base frequencies across cross-validation folds")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "cv_base_frequencies.png", dpi=200)
    plt.close(fig)


def evaluate_folds(model_dir, fold_dir, title, chart_name):
    fold_scores = []
    best_cs = []
    all_labels = []
    all_model_pred = []
    all_seqs = []

    for fold in range(1, FOLD_COUNT + 1):
        model_path = model_dir / f"fold_{fold}.joblib"
        fold_path = fold_dir / f"fold_{fold}.csv"
        model_data = joblib.load(model_path)
        model = model_data["model"]
        best_cs.append(model_data["best_c"])
        data = pd.read_csv(fold_path)
        seqs = data["seq"].str.upper().tolist()
        labels = data["label"].str.upper().to_numpy()

        model_pred = model.predict(encode(seqs))
        gt_pred = np.array(["EI" if seq[30:32] == "GT" else "N" for seq in seqs])
        n_pred = np.array(["N"] * len(labels))

        fold_scores.extend(
            [
                {"fold": fold, "model": "Logistic regression", **get_scores(labels, model_pred)},
                {"fold": fold, "model": "GT rule", **get_scores(labels, gt_pred)},
                {"fold": fold, "model": "Always predict N", **get_scores(labels, n_pred)},
            ]
        )
        all_labels.extend(labels)
        all_model_pred.extend(model_pred)
        all_seqs.extend(seqs)

    scores = pd.DataFrame(fold_scores)
    metric_cols = ["accuracy", "EI precision", "EI recall", "EI F1"]
    summary = scores.groupby("model")[metric_cols].agg(["mean", "std"])

    print(f"{title} scores (mean and standard deviation):")
    print(summary.round(3).to_string())
    print("\nSelected C in each outer fold:")
    print(best_cs)
    print("\nOut-of-fold confusion matrix for logistic regression:")
    print(confusion_matrix(all_labels, all_model_pred, labels=["EI", "N"]))

    save_confusion_matrix(
        all_labels,
        all_model_pred,
        f"{title} confusion matrix",
        chart_name,
    )
    return all_labels, all_model_pred, all_seqs


def main():
    RESULT_DIR.mkdir(exist_ok=True)

    random_labels, random_pred, random_seqs = evaluate_folds(
        MODEL_DIR,
        FOLD_DIR,
        "Random stratified 5-fold cross-validation",
        "cv_confusion_matrix.png",
    )
    evaluate_folds(
        GENE_MODEL_DIR,
        GENE_FOLD_DIR,
        "Gene-grouped stratified 5-fold cross-validation",
        "by_gene_confusion_matrix.png",
    )
    save_base_frequencies(random_seqs, random_labels)
    print(f"\nCharts saved in: {RESULT_DIR}")


if __name__ == "__main__":
    main()
