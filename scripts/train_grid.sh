#!/usr/bin/env bash
# Trainiert FlowPure_PGD nacheinander auf {resnet, densenet} x {cifar10, tiny_imagenet, gtsrb}.
# Bricht ein Lauf ab, macht das nächste Starten des Skripts dort weiter (Resume über <name>.pth);
# fertige Läufe (<name>_<letzter Snapshot>.pth vorhanden) werden übersprungen.
#
# Aufruf aus dem FlowPure-Root, optional mit Architektur(en) als Argument (Default: beide):
#   bash scripts/train_grid.sh                # resnet + densenet
#   bash scripts/train_grid.sh resnet         # z.B. tks-leitstand-01
#   bash scripts/train_grid.sh densenet       # z.B. tks-leitstand-05
# Im Hintergrund (übersteht Logout):
#   nohup bash scripts/train_grid.sh resnet > logs/grid_resnet.log 2>&1 &
set -uo pipefail

for a in "$@"; do
    [[ "$a" == resnet || "$a" == densenet ]] || { echo "Unbekannte Architektur: $a (resnet/densenet)"; exit 2; }
done
[[ $# -gt 0 ]] && ARCHS="$*"

DATA_DIR="${DATA_DIR:-/home/leonis/project_datasets}"
CKPT_ROOT="${CKPT_ROOT:-checkpoints/classifier}"
OUT_DIR="${OUT_DIR:-resources/checkpoints/flowpure_pgd}"
MAX_STEPS="${MAX_STEPS:-300001}"
SNAPSHOT_FREQ="${SNAPSHOT_FREQ:-20000}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"          # bei OOM (z.B. TinyImageNet 64x64): GRAD_ACCUM=2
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

        echo "[START] $name  $(date '+%F %T')  classifier=$clf ${resume[*]}"
        python scripts/train_flowpure_custom.py \
            --dataset "$ds" --classifier "$clf" --data_dir "$DATA_DIR" \
            --max_steps "$MAX_STEPS" --snapshot_freq "$SNAPSHOT_FREQ" \
            --grad_accum "$GRAD_ACCUM" --out_dir "$OUT_DIR" "${resume[@]}" \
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
