# Reproduction & Robustness Analysis of Deep RL Attitude Control for Fixed-Wing UAVs

Course project repository reproducing **Bøhn et al. (2019)**, *"Deep Reinforcement Learning Attitude Control of Fixed-Wing UAVs Using Proximal Policy Optimization"* (ICUAS 2019), and extending the benchmark across three out-of-distribution robustness axes.

---

## 1. Project Overview

1. **Table III Reproduction (5 Random Seeds):** Trains five independent PPO2 `CnnMlpPolicy` controllers (`cnn_seed_0` - `cnn_seed_4`) for 2,000,000 timesteps with adaptive curriculum scheduling in the 6-DOF `PyFly` Skywalker X8 simulator, evaluated across 100-scenario test sets under **None**, **Light**, **Moderate**, and **Severe** Dryden wind turbulence.
2. **Checkpoint Audit Finding:** Inspection of the authors' released `cnn_controller/model.pkl` revealed that the reference checkpoint was trained for **3,218,320 timesteps** (+60.9% beyond the 2,000,000 budget reported in the paper), explaining its lower stochastic actuator control variation (0.638 s^-1 vs. 4.214 s^-1 at 2.0M steps).
3. **3-Axis Robustness Extension:** Evaluates PID, the authors' 3.22M-step pretrained CNN, and our 5 trained CNN seeds across:
   - **Measurement Noise:** Zero-mean Gaussian sensor noise scaled across 0.0x, 0.5x, 1.0x, 2.0x, 3.0x.
   - **Actuation / Transport Delay:** Multi-step FIFO action delay across 0, 1, 2, 3, 4 control steps (dt = 0.01 s).
   - **Aerodynamic Plant Mismatch:** Parametric perturbation of mass, inertia, and aerodynamic coefficients across -20%, -10%, 0%, +10%, +20%.

---

## 2. Repository Structure

```text
cmp620_project/
├── environment/
│   ├── setup_env.sh               # Rebuilds Python 3.7 + TF 1.15 + custom forks
│   ├── requirements_fw37_cnn.txt  # Exact pinned package lockfile
│   └── upstream_commits.txt       # Upstream commit hashes for pyfly / gym / sb
├── patches/
│   ├── train_rl_controller.py     # Patched trainer (VecNormalize + curriculum resume)
│   ├── fixed_wing_config.json     # Exact Skywalker X8 environment configuration
│   └── *.patch                    # Upstream compatibility & seeding fixes
├── scripts/
│   ├── 01_eval_baselines.py       # Evaluates PID & pretrained CNN across 4 wind levels
│   ├── 02_train_cnn_seeds.sh      # Resumable 2M-step PPO2 CNN multi-seed trainer
│   ├── 03_eval_reproduction.py    # Computes Table III metrics (mean +/- std across seeds)
│   ├── 04_run_robustness.py       # Runs cached 3-axis robustness sweeps (none & moderate wind)
│   ├── 05_make_plots.py           # Generates learning curves & 95% CI degradation PDFs
│   └── robustness_wrappers.py     # Gym wrappers for sensor noise, delay, and aero shifts
├── models/
│   └── cnn_seed_*/                # Saved PPO2 weights, VecNormalize stats, & curriculum state
├── results/
│   ├── logs/                      # Training logs and Table III evaluation summaries
│   ├── plots/                     # Publication-ready vector PDFs and PNGs
│   └── SYNC_STATUS.txt            # Latest pipeline sync timestamp & cache progress
└── sync_to_repo.sh                # Non-intrusive sync from live workspace to Git repo
```

---

## 3. Preliminary Table III Reproduction (`cnn_seed_0` @ 2.0M Steps)

| Dryden Turbulence | Paper CNN (Best Seed) | Repo Pretrained CNN (3.22M) | Ours (`cnn_seed_0`, 2.0M) | Roll / Pitch Settle Time (Ours vs. Paper) |
| :--- | :---: | :---: | :---: | :---: |
| **None** | 100.0% | 100.0% | **96.0%** | `1.95s / 1.73s` vs. `1.58s / 1.66s` |
| **Light** | 100.0% | 100.0% | **97.0%** | `2.03s / 1.85s` vs. `1.68s / 2.74s` |
| **Moderate** | 98.0% | 100.0% | **91.0%** | `2.15s / 2.25s` vs. `2.17s / 2.44s` |
| **Severe** | 92.0% | 97.0% | **79.0%** | `2.47s / 2.72s` vs. `2.90s / 7.05s` |

---

## 4. Reproducing From Scratch

```bash
# 1. Build environment & apply patches
bash environment/setup_env.sh
conda activate fw37_cnn
cd ~/rlproject/fixed-wing-gym/gym_fixed_wing/examples

# 2. Evaluate PID and Pretrained CNN baselines
python scripts/01_eval_baselines.py

# 3. Train all 5 CNN seeds (2,000,000 steps each; auto-resumes from checkpoints)
bash scripts/02_train_cnn_seeds.sh 0 1 2 3 4

# 4. Evaluate Table III reproduction metrics across all completed seeds
python scripts/03_eval_reproduction.py

# 5. Run 3-axis robustness sweeps & generate figures
MPLBACKEND=Agg python scripts/04_run_robustness.py
MPLBACKEND=Agg python scripts/05_make_plots.py
```
