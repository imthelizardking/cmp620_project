#!/usr/bin/env bash
set -euo pipefail

SRC="$HOME/rlproject/fixed-wing-gym/gym_fixed_wing/examples"
DST="/workspaces/cmp620_project"

mkdir -p "$DST/environment" "$DST/patches" "$DST/scripts" "$DST/models" "$DST/results/logs" "$DST/results/plots"

# 1. Environment lockfiles & upstream repo diffs (zero impact on running jobs)
/opt/conda/envs/fw37_cnn/bin/pip list --format=freeze > "$DST/environment/requirements_fw37_cnn.txt"

> "$DST/environment/upstream_commits.txt"
for repo in pyfly fixed-wing-gym stable-baselines; do
    if [ -d "$HOME/rlproject/$repo/.git" ]; then
        echo "=== $repo ===" >> "$DST/environment/upstream_commits.txt"
        git -C "$HOME/rlproject/$repo" remote -v | head -n 1 >> "$DST/environment/upstream_commits.txt"
        git -C "$HOME/rlproject/$repo" rev-parse HEAD >> "$DST/environment/upstream_commits.txt"
        git -C "$HOME/rlproject/$repo" diff > "$DST/patches/${repo}.patch"
    fi
done

# 2. Patched core script & reference config
cp -f "$SRC/train_rl_controller.py" "$DST/patches/train_rl_controller.py"
[ -f "$SRC/models/cnn_controller/fixed_wing_config.json" ] && \
    cp -f "$SRC/models/cnn_controller/fixed_wing_config.json" "$DST/patches/fixed_wing_config.json"

# 3. Custom reproduction, robustness, and plotting scripts
cp -rf "$SRC/scripts/"* "$DST/scripts/"
[ -f "$SRC/robustness_wrappers.py" ] && cp -f "$SRC/robustness_wrappers.py" "$DST/scripts/"

# 4. Compact seed checkpoints (~80 KB per seed; skips bulky TensorBoard event files)
for seed_dir in "$SRC"/models/cnn_seed_*; do
    [ -d "$seed_dir" ] || continue
    seed_name="$(basename "$seed_dir")"
    mkdir -p "$DST/models/$seed_name"
    for fname in model.pkl obs_rms.pkl ret_rms.pkl fixed_wing_config.json resume_state.json COMPLETED; do
        [ -f "$seed_dir/$fname" ] && cp -f "$seed_dir/$fname" "$DST/models/$seed_name/$fname"
    done
done

# 5. Logs, summary tables, and generated PDF/PNG plots
if [ -d "$SRC/project_results/logs" ]; then
    cp -rf "$SRC/project_results/logs/"* "$DST/results/logs/" 2>/dev/null || true
fi
if [ -d "$SRC/project_results/figures" ]; then
    cp -rf "$SRC/project_results/figures/"* "$DST/results/plots/" 2>/dev/null || true
fi
if [ -d "$SRC/project_results/plots" ]; then
    cp -rf "$SRC/project_results/plots/"* "$DST/results/plots/" 2>/dev/null || true
fi

# 6. Record current progress snapshot
echo "Last synced: $(date -u '+%Y-%m-%d %H:%M:%S UTC')" > "$DST/results/SYNC_STATUS.txt"
echo "Robustness .npy files cached: $(ls -1 "$SRC/project_results/robustness/"*.npy 2>/dev/null | wc -l) / 78 (preview)" >> "$DST/results/SYNC_STATUS.txt"

echo "[SYNC OK] Total repo size (excluding .git): $(du -sh --exclude=.git "$DST" | cut -f1)"
