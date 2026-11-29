#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${HOME}/rlproject"
mkdir -p "${WORK_DIR}"

source "$(conda info --base)/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^fw37_cnn "; then
    conda create -y -n fw37_cnn python=3.7
fi
conda activate fw37_cnn

cd "${WORK_DIR}"
[ -d pyfly ] || git clone https://github.com/eivindeb/pyfly.git
[ -d fixed-wing-gym ] || git clone https://github.com/eivindeb/fixed-wing-gym.git
[ -d stable-baselines ] || git clone https://github.com/eivindeb/stable-baselines.git

pip install -r "${REPO_ROOT}/environment/requirements_fw37_cnn.txt"
pip install -e "${WORK_DIR}/pyfly" --no-deps
pip install -e "${WORK_DIR}/fixed-wing-gym" --no-deps
pip install -e "${WORK_DIR}/stable-baselines" --no-deps

for pkg in pyfly fixed-wing-gym stable-baselines; do
    if [ -s "${REPO_ROOT}/patches/${pkg}.patch" ]; then
        git -C "${WORK_DIR}/${pkg}" apply --check "${REPO_ROOT}/patches/${pkg}.patch" 2>/dev/null &&             git -C "${WORK_DIR}/${pkg}" apply "${REPO_ROOT}/patches/${pkg}.patch" || true
    fi
done

EX_DIR="${WORK_DIR}/fixed-wing-gym/gym_fixed_wing/examples"
mkdir -p "${EX_DIR}/scripts" "${EX_DIR}/project_results/logs" "${EX_DIR}/project_results/plots"
cp -f "${REPO_ROOT}/patches/train_rl_controller.py" "${EX_DIR}/train_rl_controller.py"
cp -rf "${REPO_ROOT}/scripts/"* "${EX_DIR}/scripts/"
[ -f "${REPO_ROOT}/scripts/robustness_wrappers.py" ] &&     cp -f "${REPO_ROOT}/scripts/robustness_wrappers.py" "${EX_DIR}/robustness_wrappers.py"

echo "[OK] Environment fw37_cnn and patched workspace ready at ${EX_DIR}"
