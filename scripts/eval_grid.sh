#!/usr/bin/env bash
# FlowPure-Detection-Evaluation über {cifar10, tiny_imagenet, gtsrb} x Architektur(en) dieses Rechners.
# Pro Modell: Schwellwert kalibrieren (5 % FPR, sauberer Val-Split) -> fgsm/pgd/apgd (nur Classifier)
# -> joint_fgsm/joint_pgd/joint_apgd (White-Box auf Classifier + FlowPure).
# Fertige Schritte (Schwellwert-Datei bzw. *_summary.csv vorhanden) werden übersprungen.
#
# Aufteilung wie beim Training: tks-leitstand-01 -> resnet, tks-leitstand-05 -> densenet.
# Stärkere Joint-Angriffe (Sensitivität, getrennt von der Haupttabelle):
#   OUT_ROOT=evaluation/flowpure_strong THRESHOLD_DIR=evaluation/flowpure/thresholds \
#   ATTACKS=joint_pgd  JOINT_STEPS=300  JOINT_RESTARTS=2 JOINT_ALPHA=0.000392156862745098 bash scripts/eval_grid.sh  # 0.1/255
#   (gleiche OUT_ROOT/THRESHOLD_DIR) ATTACKS=joint_apgd JOINT_STEPS=1000 JOINT_RESTARTS=1 bash scripts/eval_grid.sh
# Aufruf aus dem FlowPure-Root:
#   bash scripts/eval_grid.sh
#   ATTACKS="pgd joint_pgd" DATASETS=cifar10 SUBSET_SIZE=16 bash scripts/eval_grid.sh   # Smoke-Test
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
            echo "[ERROR] $HOST ist für ${HOST_ARCH[$HOST]} vorgesehen, nicht für $a (umgehen: FORCE_ARCH=1)."
            exit 2
        fi
    done
fi
echo "[HOST] $HOST -> Architektur(en): ${ARCHS:-resnet densenet}"

ARCHS=(${ARCHS:-resnet densenet})
DATASETS=(${DATASETS:-cifar10 tiny_imagenet gtsrb})
ATTACKS=(${ATTACKS:-fgsm pgd apgd joint_fgsm joint_pgd joint_apgd})
DATA_DIR="${DATA_DIR:-/home/leonis/project_datasets}"
OUT_ROOT="${OUT_ROOT:-evaluation/flowpure}"
SUBSET_SIZE="${SUBSET_SIZE:-1000}"
BATCH_SIZE="${BATCH_SIZE:-8}"
SEED="${SEED:-42}"
# Joint-Angriffe wie in der Joint-Config des Hauptprojekts (eot_samples=1: FlowPure ist deterministisch)
JOINT_STEPS="${JOINT_STEPS:-20}"
JOINT_RESTARTS="${JOINT_RESTARTS:-2}"
JOINT_ALPHA="${JOINT_ALPHA:-0.00784313725490196}"         # 2/255, nur joint_pgd (APGD ist adaptiv)
JOINT_LAMBDA="${JOINT_LAMBDA:-1.0}"                       # oder inv_tau (= 1/Schwellwert)
THRESHOLD_DIR="${THRESHOLD_DIR:-$OUT_ROOT/thresholds}"    # vorhandene Schwellwerte wiederverwenden

mkdir -p logs
failed=()

for ds in "${DATASETS[@]}"; do
    for arch in "${ARCHS[@]}"; do
        name="${ds}_${arch}"
        threshold="$THRESHOLD_DIR/threshold_${name}_velocity_fpr0.05.yaml"
        log="logs/eval_${name}.log"

        if [[ ! -f "$threshold" ]]; then
            echo "[CALIB] $name  $(date '+%F %T')"
            if ! python scripts/calibrate_flowpure.py --dataset "$ds" --arch "$arch" \
                    --data_dir "$DATA_DIR" --output "$threshold" >> "$log" 2>&1; then
                echo "[ERROR] Kalibrierung $name fehlgeschlagen (siehe $log)"
                failed+=("$name/calibration"); continue
            fi
        fi

        for attack in "${ATTACKS[@]}"; do
            out="$OUT_ROOT/${name}/${attack}"
            if compgen -G "$out/*_summary.csv" > /dev/null; then
                echo "[SKIP] $name $attack ist fertig"; continue
            fi
            extra=()
            [[ "$attack" == joint_pgd || "$attack" == joint_apgd ]] && \
                extra=(--steps "$JOINT_STEPS" --restarts "$JOINT_RESTARTS")
            [[ "$attack" == joint_pgd ]] && extra+=(--alpha "$JOINT_ALPHA")
            [[ "$attack" == joint_* ]] && extra+=(--lambda_detector "$JOINT_LAMBDA")

            echo "[START] $name $attack  $(date '+%F %T')"
            if python scripts/eval_flowpure.py --dataset "$ds" --arch "$arch" --attack "$attack" \
                    --data_dir "$DATA_DIR" --threshold_file "$threshold" --output_dir "$out" \
                    --subset_size "$SUBSET_SIZE" --batch_size "$BATCH_SIZE" --seed "$SEED" \
                    "${extra[@]}" >> "$log" 2>&1; then
                echo "[DONE] $name $attack  $(date '+%F %T')"
            else
                echo "[ERROR] $name $attack fehlgeschlagen (siehe $log)"
                failed+=("$name/$attack")
            fi
        done
    done
done

[[ ${#failed[@]} -gt 0 ]] && { echo "Fehlgeschlagen: ${failed[*]}"; exit 1; }
echo "Alle Evaluationen fertig."
