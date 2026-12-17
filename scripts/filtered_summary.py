"""Gefilterte Summary aus einer <stem>_scores.csv (Ausgabe von evaluation.py).

Kopie des Skripts aus dem Hauptprojekt. Änderungen: Metrik "velocity" (FlowPure, höher =
anomaler) in METRICS; Spalten aus der ungefilterten Summary, die hier selbst berechnet werden
(n_clean_correct), werden nicht erneut eingefügt (sonst ValueError). Die Metriken sind unverändert.

Filter (pro Bild, paarweise für clean + adv):
    clean korrekt klassifiziert   (clean y_pred == label)
    UND Angriff erfolgreich       (adv   y_pred != label)

Die Classifier-Vorhersagen hängen nicht von der Grid-Konfiguration ab (ein Angriff pro Bild).
Daher ist die gefilterte Bildmenge für alle Konfigurationen identisch, und die Konfigurationen
bleiben untereinander vergleichbar.

Aufruf:
    python filtered_summary.py evaluation/<stem>_scores.csv [weitere_scores.csv ...]
        [--summary <stem>_summary.csv]   # Default: wird automatisch daneben gesucht
        [--with-unfiltered]              # zusätzlich ungefilterte Zeilen (subset=all) zum Vergleich

Ausgabe: <stem>_summary_filtered.csv neben der Scores-Datei.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

GRID_KEYS = ("t_star", "guidance_scale", "solver", "n_steps")
# name -> higher_is_similar (Ähnlichkeitsmaße werden negiert, damit höher = anomaler)
METRICS = {"l2": False, "ssim": True, "clip": True, "velocity": False}

SUMMARY_DIR = "summaries"                    # relativ zum Ordner der Scores-Datei
FILTERED_DIR = "filtered_summaries"          # Default-Ausgabeordner, ebenfalls relativ dazu


# Identisch zu evaluation.detection_metrics (hier kopiert, um torch/lightning nicht zu importieren)
def detection_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(y_true, scores)
    return {
        "auroc": float(roc_auc_score(y_true, scores)),
        "tpr_at_5fpr": float(tpr[np.searchsorted(fpr, 0.05, side="right") - 1]),
        "fpr_at_95tpr": float(fpr[np.searchsorted(tpr, 0.95, side="left")]),
    }


# --------------------------------------------------------------------------- #
# Filter
# --------------------------------------------------------------------------- #
def per_image_outcome(scores: pd.DataFrame) -> pd.DataFrame:
    """Eine Zeile pro Bild: label, clean_pred, adv_pred, correct, fooled."""
    # Sanity-Check: Vorhersagen müssen über alle Grid-Konfigurationen identisch sein
    n_unique = scores.groupby(["dataset_idx", "condition"])["y_pred"].nunique()
    if (n_unique > 1).any():
        raise ValueError("y_pred unterscheidet sich zwischen Grid-Konfigurationen – Filter wäre nicht konsistent.")

    first = scores.drop_duplicates(["dataset_idx", "condition"])
    img = first.pivot(index="dataset_idx", columns="condition", values="y_pred").rename(
        columns={"clean": "clean_pred", "adv": "adv_pred"})
    img["label"] = first.drop_duplicates("dataset_idx").set_index("dataset_idx")["label"]
    img["attack_success"] = first.drop_duplicates("dataset_idx").set_index("dataset_idx")["attack_success"]

    img["correct"] = img["clean_pred"] == img["label"]
    img["fooled"] = img["adv_pred"] != img["label"]

    # Hinweis, falls attack_success anders definiert ist als "adv_pred != label"
    mismatch = (img["attack_success"].astype(bool) != img["fooled"]) & img["correct"]
    if mismatch.any():
        print(f"[WARN] attack_success weicht bei {mismatch.sum()} korrekt klassifizierten Bildern "
              f"von (adv_pred != label) ab – verwendet wird adv_pred != label.")
    return img


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def summarize(scores: pd.DataFrame, metrics: list[str], subset: str, stats: dict) -> pd.DataFrame:
    rows = []
    for keys, df in scores.groupby(list(GRID_KEYS), sort=True):
        clean, adv = df[df["is_adv"] == 0], df[df["is_adv"] == 1]
        row = {
            "experiment": df["experiment"].iloc[0],
            "subset": subset,
            "n_samples": len(clean),
            **stats,
            **dict(zip(GRID_KEYS, keys)),
            "nfe": int(df["nfe"].iloc[0]),
            "rec_ms_median": float(df["rec_ms"].median()),
            # Im gefilterten Subset per Konstruktion 1.0 bzw. 1.0 – nur als Sanity-Check
            "clean_acc": float((clean["y_pred"] == clean["label"]).mean()),
            "asr": float((adv["y_pred"] != adv["label"]).mean()),
        }
        y = df["is_adv"].to_numpy()
        for m in metrics:
            s = df[m].to_numpy()
            for k, v in detection_metrics(y, -s if METRICS[m] else s).items():
                row[f"{k}_{m}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def attack_params_from_summary(path: Path) -> dict:
    """Übernimmt die Angriffsparameter (attack, epsilon, alpha, steps, seed, …) aus der ungefilterten Summary."""
    summ = pd.read_csv(path)
    known = {"experiment", "n_samples", *GRID_KEYS, "nfe", "rec_ms_median", "clean_acc", "asr"}
    cols = [c for c in summ.columns
            if c not in known and not c.startswith(("auroc_", "tpr_at_", "fpr_at_"))]
    return summ[cols].iloc[0].to_dict()


def process(scores_path: Path, summary_path: Path | None, with_unfiltered: bool) -> pd.DataFrame:
    scores = pd.read_csv(scores_path)
    metrics = [m for m in METRICS if m in scores.columns]

    img = per_image_outcome(scores)
    keep = img.index[img["correct"] & img["fooled"]]
    stats = {
        "n_total": len(img),
        "n_clean_correct": int(img["correct"].sum()),
        "n_filtered": len(keep),
        "clean_acc_all": float(img["correct"].mean()),
        # ASR bezogen auf korrekt klassifizierte Bilder (übliche Definition)
        "asr_on_correct": float(img.loc[img["correct"], "fooled"].mean()),
    }
    print(f"[FILTER] {scores_path.name}: {stats['n_filtered']}/{stats['n_total']} Bildpaare behalten "
          f"(clean korrekt: {stats['n_clean_correct']}, ASR auf korrekten: {stats['asr_on_correct']:.4f})")

    parts = [summarize(scores[scores["dataset_idx"].isin(keep)], metrics, "filtered", stats)]
    if with_unfiltered:
        parts.append(summarize(scores, metrics, "all", stats))
    out = pd.concat(parts, ignore_index=True)

    if summary_path is None:
        name = scores_path.name.replace("_scores.csv", "_summary.csv")
        # Zuerst evaluation/summaries/, dann direkt neben der Scores-Datei
        cands = [scores_path.parent / SUMMARY_DIR / name, scores_path.parent / name]
        summary_path = next((c for c in cands if c.exists()), None)
    if summary_path is not None:
        params = attack_params_from_summary(summary_path)
        # Spalten, die hier selbst berechnet werden (z. B. n_clean_correct), nicht überschreiben
        params = {k: v for k, v in params.items() if k not in out.columns}
        for i, (k, v) in enumerate(params.items()):
            out.insert(3 + i, k, v)
    else:
        print("[WARN] Keine Summary gefunden – Angriffsparameter fehlen in der Ausgabe.")

    return out.sort_values(["subset", "solver", "nfe", "t_star"], ascending=[False, True, True, True],
                           ignore_index=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Gefilterte Detection-Summary aus scores.csv")
    p.add_argument("scores", nargs="+", type=Path, help="<stem>_scores.csv (eine oder mehrere)")
    p.add_argument("--summary", type=Path, default=None, help="Ungefilterte Summary (nur bei einer Scores-Datei)")
    p.add_argument("--with-unfiltered", action="store_true", help="Zusätzlich ungefilterte Zeilen ausgeben")
    p.add_argument("--out-dir", type=Path, default=None,
                   help=f"Ausgabeordner (Default: <ordner der scores>/{FILTERED_DIR})")
    args = p.parse_args()
    if args.summary is not None and len(args.scores) > 1:
        p.error("--summary nur zusammen mit genau einer Scores-Datei verwenden")

    for path in args.scores:
        out = process(path, args.summary, args.with_unfiltered)
        show = ["subset", *GRID_KEYS, "nfe", *(c for c in out.columns if c.startswith("auroc_"))]
        print("\n" + out[show].round(4).to_string(index=False) + "\n")
        out_dir = args.out_dir or path.parent / FILTERED_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        dst = out_dir / path.name.replace("_scores.csv", "_summary_filtered.csv")
        out.to_csv(dst, index=False)
        print(f"[INFO] Saved {dst}")


if __name__ == "__main__":
    main()
