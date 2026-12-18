"""FlowPure-Zeilen für die Tabelle tab:baselineperformance aus evaluation/flowpure/ erzeugen.

ASR / AUROC / TPR@5%FPR: Standard-Angriff (fgsm, pgd, apgd), gefiltert wie in filtered_summary.py
(clean korrekt UND Angriff erfolgreich, gepaart). Joint-ASR: joint_asr_clean_correct aus der
Summary des zugehörigen Joint-Angriffs. Alle Werte in Prozent.

Aufruf:
    python scripts/latex_rows.py [--root evaluation/flowpure] [--out evaluation/flowpure/table]

Zusätzlich: Prüfung der FGSM-ASR gegen die Tabelle und der empirischen Clean-FPR.
Fehlende Ergebnisse erscheinen als "--". Ausgabe: <out>.csv und <out>.tex.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from filtered_summary import detection_metrics, per_image_outcome

DATASETS = {"cifar10": "CIFAR-10", "tiny_imagenet": "Tiny-ImageNet", "gtsrb": "GTSRB"}
ARCHS = {"resnet": "ResNet-18", "densenet": "DenseNet-121"}
ATTACKS = ("fgsm", "pgd", "apgd")
COLUMNS = ("asr", "auroc", "tpr", "joint_asr")
# FGSM-ASR der Zeilen "Ours" in der Tabelle: gleicher Classifier und Subset => gleicher Wert
FGSM_ASR_TABLE = {
    ("cifar10", "resnet"): 56.0, ("cifar10", "densenet"): 67.4,
    ("tiny_imagenet", "resnet"): 96.9, ("tiny_imagenet", "densenet"): 96.0,
    ("gtsrb", "resnet"): 45.4, ("gtsrb", "densenet"): 31.8,
}
ASR_TOLERANCE = 0.3  # Prozentpunkte, d. h. höchstens etwa drei Bilder


def newest(folder: Path, suffix: str) -> Path | None:
    files = sorted(folder.glob(f"*_{suffix}.csv"), key=lambda p: p.name)
    if len(files) > 1:
        print(f"[WARN] {folder}: {len(files)} Läufe gefunden, verwende {files[-1].name}")
    return files[-1] if files else None


def standard_metrics(path: Path) -> dict[str, float]:
    scores = pd.read_csv(path)
    img = per_image_outcome(scores)
    out = {"n": len(img), "n_correct": int(img["correct"].sum()),
           "asr": 100 * float(img.loc[img["correct"], "fooled"].mean())}
    kept = scores[scores["dataset_idx"].isin(img.index[img["correct"] & img["fooled"]])]
    out["n_filtered"] = len(kept) // 2
    if len(kept):
        m = detection_metrics(kept["is_adv"].to_numpy(), kept["velocity"].to_numpy())
        out.update(auroc=100 * m["auroc"], tpr=100 * m["tpr_at_5fpr"])
    return out


def collect(root: Path) -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for arch in ARCHS:
            for attack in ATTACKS:
                row = {"dataset": ds, "arch": arch, "attack": attack}
                base = root / f"{ds}_{arch}"
                if (path := newest(base / attack, "scores")) is not None:
                    row.update(standard_metrics(path))
                if (path := newest(base / f"joint_{attack}", "summary")) is not None:
                    joint = pd.read_csv(path).iloc[0]
                    row.update(joint_asr=100 * joint["joint_asr_clean_correct"],
                               joint_classifier_asr=100 * joint["asr_clean_correct"],
                               clean_fpr=100 * joint["empirical_clean_fpr"], n_joint=joint["n_samples"])
                if len(row) > 3:
                    rows.append(row)
    if not rows:
        raise SystemExit(f"Keine Ergebnisse unter {root}")
    wanted = ["dataset", "arch", "attack", *COLUMNS, "joint_classifier_asr", "clean_fpr",
              "n", "n_correct", "n_filtered", "n_joint"]
    return pd.DataFrame(rows).reindex(columns=wanted)


def check(df: pd.DataFrame) -> None:
    for r in df[(df["attack"] == "fgsm") & df["asr"].notna()].itertuples():
        ref = FGSM_ASR_TABLE[(r.dataset, r.arch)]
        ok = abs(r.asr - ref) <= ASR_TOLERANCE
        print(f"[{'OK' if ok else 'WARN'}] {r.dataset}_{r.arch}: FGSM-ASR {r.asr:.2f} (Tabelle {ref:.1f}), "
              f"Clean-FPR {r.clean_fpr:.1f} (Ziel 5.0)")
    for r in df.itertuples():
        missing = [c for c in COLUMNS if np.isnan(getattr(r, c))]
        if missing:
            print(f"[WARN] {r.dataset}_{r.arch} {r.attack}: keine Werte für {', '.join(missing)}")
        if any(not np.isnan(n) and n != 1000 for n in (r.n, r.n_joint)):
            print(f"[WARN] {r.dataset}_{r.arch} {r.attack}: nicht 1000 Bilder (n={r.n}, n_joint={r.n_joint})")


def latex(df: pd.DataFrame) -> str:
    lines = []
    for (ds, arch), group in df.groupby(["dataset", "arch"], sort=False):
        group = group.set_index("attack")
        cells = [group.at[a, c] if a in group.index else np.nan for a in ATTACKS for c in COLUMNS]
        text = " & ".join("--" if np.isnan(v) else f"{v:.1f}" for v in cells)
        lines += [f"% {DATASETS[ds]}, {ARCHS[arch]}", rf"    & FlowPure & {text} \\"]
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=Path("evaluation/flowpure"))
    p.add_argument("--out", type=Path, default=None, help="Ausgabepfad ohne Endung (Default: <root>/table)")
    args = p.parse_args()
    out = args.out or args.root / "table"

    df = collect(args.root)
    check(df)
    print("\n" + df.round(2).to_string(index=False) + "\n")
    tex = latex(df)
    print(tex)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out.with_suffix(".csv"), index=False)
    out.with_suffix(".tex").write_text(tex, encoding="utf-8")
    print(f"[INFO] Saved {out.with_suffix('.csv')} und {out.with_suffix('.tex')}")


if __name__ == "__main__":
    main()
