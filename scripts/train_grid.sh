#!/usr/bin/env bash
# Trainiert FlowPure_PGD nacheinander auf {resnet, densenet} x {cifar10, tiny_imagenet, gtsrb}.
# Bricht ein Lauf ab, macht das nächste Starten des Skripts dort weiter (Resume über <name>.pth);
# fertige Läufe (<name>_<letzter Snapshot>.pth vorhanden) werden übersprungen.
#
# Aufteilung auf die Rechner (siehe HOST_ARCH unten):
#   tks-leitstand-01 -> resnet, tks-leitstand-05 -> densenet
# Dort wird die Architektur automatisch gewählt; eine andere wird abgelehnt.
# Auf anderen Rechnern: Architektur(en) als Argument, ohne Argument beide.
#
# Aufruf aus dem FlowPure-Root:
#   bash scripts/train_grid.sh
# Im Hintergrund (übersteht Logout):
#   nohup bash scripts/train_grid.sh > logs/grid_$(hostname -s).log 2>&1 &
# Sperre bewusst umgehen: FORCE_ARCH=1 bash scripts/train_grid.sh densenet
set -uo pipefail

declare -A HOST_ARCH=( [tks-leitstand-01]=resnet [tks-leitstand-05]=densenet )
HOST=$(hostname -s)

for a in "$@"; do
    [[ "$a" == resnet || "$a" == densenet ]] || { echo "Unbekannte Architektur: $a (resnet/densenet)"; exit 2; }
done
[[ $# -gt 0 ]] && ARCHS="$*"

if [[ -n "${HOST_ARCH[$HOST]:-}" ]]; then
    ARCHS="${ARCHS:-${HOST_ARCH[$HOST]}}"
    for a in $ARCHS; do
        if [[ "$a" != "${HOST_ARCH[$HOST]}" && "${FORCE_ARCH:-0}" != 1 ]]; then
            echo "[ERROR] $HOST ist für ${HOST_ARCH[$HOST]} vorgesehen, nicht für $a." \
                 "Abbruch (bewusst umgehen mit FORCE_ARCH=1)."
            exit 2
        fi
    done
fi
echo "[HOST] $HOST -> Architektur(en): ${ARCHS:-resnet densenet}"

DATA_DIR="${DATA_DIR:-/home/leonis/project_datasets}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/classifier}"
OUT_DIR="${OUT_DIR:-resources/checkpoints/flowpure_pgd}"
MAX_STEPS="${MAX_STEPS:-300001}"
SNAPSHOT_FREQ="${SNAPSHOT_FREQ:-20000}"
# Micro-Batches pro Optimizer-Step (effektive Batch bleibt 64). TinyImageNet (64x64) passt mit
# Batch 64 nicht in 24 GB (RTX 4090) -> dort 2 x 32. Bei weiterem OOM: GRAD_ACCUM_TINY=4
GRAD_ACCUM="${GRAD_ACCUM:-1}"
GRAD_ACCUM_TINY="${GRAD_ACCUM_TINY:-2}"
ARCHS=(${ARCHS:-resnet densenet})
DATASETS=(${DATASETS:-cifar10 tiny_imagenet gtsrb})

mkdir -p logs "$OUT_DIR"

# Ordnername unter checkpoints/classifier/ je Datensatz
ckpt_subdir() { [[ "$1" == "cifar10" ]] && echo cifar || echo "$1"; }

# Immer last.ckpt aus dem (neuesten) Timestamp-Ordner
find_classifier() {
    local dir run
    dir="$CKPT_ROOT/$(ckpt_subdir "$1")/$2.ckpt"
    run=$(ls -d "$dir"/*/ 2>/dev/null | sort | tail -n 1)
    [[ -n "$run" && -f "${run}last.ckpt" ]] && echo "${run}last.ckpt"
}

last_snapshot=$(( (MAX_STEPS - 1) / SNAPSHOT_FREQ * SNAPSHOT_FREQ ))
failed=()

for ds in "${DATASETS[@]}"; do
    for arch in "${ARCHS[@]}"; do
        name="${ds}_${arch}"
        if [[ -f "$OUT_DIR/${name}_${last_snapshot}.pth" ]]; then
            echo "[SKIP] $name ist fertig"
            continue
        fi

        clf=$(find_classifier "$ds" "$arch")
        if [[ -z "$clf" ]]; then
            echo "[ERROR] keine last.ckpt für $name gefunden"
            failed+=("$name"); continue
        fi

        resume=()
        [[ -f "$OUT_DIR/${name}.pth" ]] && resume=(--resume "$OUT_DIR/${name}.pth")

        accum=$GRAD_ACCUM
        [[ "$ds" == tiny_imagenet ]] && accum=$GRAD_ACCUM_TINY

        echo "[START] $name  $(date '+%F %T')  grad_accum=$accum  classifier=$clf ${resume[*]}"
        python scripts/train_flowpure_custom.py \
            --dataset "$ds" --classifier "$clf" --data_dir "$DATA_DIR" \
            --max_steps "$MAX_STEPS" --snapshot_freq "$SNAPSHOT_FREQ" \
            --grad_accum "$accum" --out_dir "$OUT_DIR" "${resume[@]}" \
            >> "logs/${name}.log" 2>&1
        rc=$?
        if [[ $rc -ne 0 ]]; then
            echo "[ERROR] $name mit Exit-Code $rc abgebrochen (siehe logs/${name}.log)"
            failed+=("$name")
        else
            echo "[DONE] $name  $(date '+%F %T')"
        fi
    done
done

[[ ${#failed[@]} -gt 0 ]] && { echo "Fehlgeschlagen: ${failed[*]}"; exit 1; }
echo "Alle Läufe fertig."
