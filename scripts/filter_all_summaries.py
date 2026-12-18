"""Filtert alle Läufe eines Ordners und speichert sie in <ordner>/filtered_summaries/.

Gefiltert wird aus den *_scores.csv, nicht aus den *_summary.csv: In der Summary stehen AUROC/TPR
schon fertig über alle Bildpaare, die Filterung braucht aber die Werte pro Bild.
Für jede Scores-Datei ruft das Skript scripts.filtered_summary auf. Die Logik
(paarweiser Filter: clean korrekt UND Angriff erfolgreich, Suche der Summary in summaries/)
bleibt dadurch an einer Stelle.

Erwartete Struktur (Scores direkt im Ordner oder eine Ebene tiefer, mit --recursive beliebig tief):
    <ordner>/
    ├── <lauf>/<stem>_scores.csv        (oder <stem>_scores.csv direkt im Ordner)
    ├── summaries/<stem>_summary.csv
    └── filtered_summaries/<stem>_summary_filtered.csv   <- wird angelegt

Aufruf (von überall, das Skript muss in <projekt>/scripts/ liegen):
    python scripts/filter_all_summaries.py evaluation --recursive --dry-run
    python scripts/filter_all_summaries.py evaluation --recursive --overwrite
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

FILTER_MODULE = "scripts.filtered_summary"            # Filterskript in diesem Repo
FILTERED_DIR = "filtered_summaries"
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # <projekt>/scripts/<diese datei>


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="Ordner mit den *_scores.csv (und summaries/)")
    p.add_argument("--out-dir", type=Path, default=None,
                   help=f"Ausgabeordner (Default: <folder>/{FILTERED_DIR})")
    p.add_argument("--recursive", action="store_true",
                   help="Beliebig tief suchen (Default: Ordner selbst + eine Ebene Unterordner)")
    p.add_argument("--dry-run", action="store_true", help="Nur anzeigen, welche Dateien verarbeitet würden")
    p.add_argument("--overwrite", action="store_true", help="Bereits gefilterte Läufe neu berechnen")
    p.add_argument("--with-unfiltered", action="store_true",
                   help="Zusätzlich ungefilterte Zeilen (subset=all) zum Gegencheck ausgeben")
    args = p.parse_args()

    folder = args.folder.resolve()
    if not folder.is_dir():
        sys.exit(f"[ERROR] Ordner nicht gefunden: {folder}")
    out_dir = (args.out_dir.resolve() if args.out_dir else folder / FILTERED_DIR)

    patterns = ["**/*_scores.csv"] if args.recursive else ["*_scores.csv", "*/*_scores.csv"]
    skip_dirs = {out_dir, folder / "summaries"}
    scores_files = sorted({f for pat in patterns for f in folder.glob(pat)
                           if not any(d == f.parent or d in f.parents for d in skip_dirs)})
    if not scores_files:
        summaries = list(folder.glob("summaries/*_summary.csv"))
        hint = (f" In summaries/ liegen {len(summaries)} *_summary.csv – daraus lässt sich nicht filtern, "
                "dafür werden die *_scores.csv gebraucht.") if summaries else ""
        sys.exit(f"[ERROR] Keine *_scores.csv in {folder} gefunden.{hint}")

    def find_summary(f: Path) -> Path | None:
        name = f.name.replace("_scores.csv", "_summary.csv")
        cands = [folder / "summaries" / name, f.parent / "summaries" / name, f.parent / name]
        return next((c for c in cands if c.exists()), None)

    # Gleiche Ausgabenamen würden sich gegenseitig überschreiben
    names = [f.name for f in scores_files]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        sys.exit(f"[ERROR] Mehrere Scores-Dateien mit gleichem Namen (würden sich überschreiben): {dupes}")

    summary_of = {f: find_summary(f) for f in scores_files}
    for f, s in summary_of.items():
        if s is None:
            print(f"[WARN] Keine Summary für {f.relative_to(folder)} gefunden "
                  f"(Angriffsparameter fehlen dann in der Ausgabe)", flush=True)

    if args.dry_run:
        print(f"{len(scores_files)} Scores-Dateien gefunden, Ausgabe nach {out_dir}:")
        for f, s in summary_of.items():
            print(f"  {f.relative_to(folder)}  <-  {s.relative_to(folder) if s else 'KEINE SUMMARY'}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    # Modul unabhängig vom aktuellen Arbeitsordner auffindbar machen
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_ROOT), env.get("PYTHONPATH")]))

    done, skipped, failed = [], [], []
    for i, f in enumerate(scores_files, 1):
        dst = out_dir / f.name.replace("_scores.csv", "_summary_filtered.csv")
        if dst.exists() and not args.overwrite:
            skipped.append(f)
            print(f"[{i}/{len(scores_files)}] SKIP {f.name} (existiert schon, --overwrite zum Neuberechnen)",
                  flush=True)
            continue
        print(f"[{i}/{len(scores_files)}] {f.relative_to(folder)}", flush=True)
        before = dst.stat().st_mtime_ns if dst.exists() else None
        cmd = [sys.executable, "-m", FILTER_MODULE, str(f), "--out-dir", str(out_dir)]
        if summary_of[f] is not None:
            cmd += ["--summary", str(summary_of[f])]   # liegt in <ordner>/summaries, nicht neben den Scores
        if args.with_unfiltered:
            cmd.append("--with-unfiltered")
        # Jede Datei einzeln, damit ein kaputter Lauf nicht alle anderen abbricht
        res = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
        written = dst.exists() and dst.stat().st_mtime_ns != before   # alte Datei zählt nicht als Erfolg
        (done if res.returncode == 0 and written else failed).append(f)

    print(f"\n[FERTIG] {len(done)} gefiltert, {len(skipped)} übersprungen, {len(failed)} fehlgeschlagen")
    print(f"         Ausgabe: {out_dir}")
    for f in failed:
        print(f"  [FEHLER] {f}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
