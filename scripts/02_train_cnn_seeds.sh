#!/usr/bin/env bash
set -euo pipefail

cd ~/rlproject/fixed-wing-gym/gym_fixed_wing/examples
mkdir -p project_results/logs

PYTHON_BIN="/opt/conda/envs/fw37_cnn/bin/python"
CONFIG_PATH="models/cnn_controller/fixed_wing_config.json"
NUM_ENVS=6
TRAIN_STEPS=2000000

if [ "$#" -gt 0 ]; then
    SEEDS=("$@")
else
    SEEDS=(0 1 2 3 4)
fi

for SEED in "${SEEDS[@]}"; do
    MODEL_NAME="cnn_seed_${SEED}"
    MODEL_DIR="models/${MODEL_NAME}"
    DONE_MARKER="${MODEL_DIR}/COMPLETED"
    LOG_FILE="project_results/logs/train_${MODEL_NAME}.log"

    if [ -f "${DONE_MARKER}" ]; then
        echo "[SKIP] ${MODEL_NAME} already completed (${DONE_MARKER} exists)."
        continue
    fi

    if [ -f "${MODEL_DIR}/model.pkl" ]; then
        echo "============================================================"
        echo "[RESUME] Resuming ${MODEL_NAME} from checkpoint at $(date)"
        echo "============================================================"
    else
        rm -rf "${MODEL_DIR}"
        echo "============================================================"
        echo "[START] Training ${MODEL_NAME} fresh (seed=${SEED}, steps=${TRAIN_STEPS}) at $(date)"
        echo "============================================================"
    fi

    MPLBACKEND=Agg "${PYTHON_BIN}" train_rl_controller.py "${MODEL_NAME}" "${NUM_ENVS}" \
        --policy CNN \
        --env-config-path "${CONFIG_PATH}" \
        --train-steps "${TRAIN_STEPS}" \
        --seed "${SEED}" 2>&1 | tee -a "${LOG_FILE}"

    date > "${DONE_MARKER}"
    echo "[DONE] Finished ${MODEL_NAME} at $(date)" | tee -a "${LOG_FILE}"
done

echo "All requested seeds finished!"
