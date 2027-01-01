# Reproduction and Robustness Analysis of Deep RL Attitude Control for Fixed-Wing UAVs

CMP620 Reinforcement Learning final project reproducing Bohn, Coates, Moe, and Johansen (ICUAS 2019), "Deep Reinforcement Learning Attitude Control of Fixed-Wing UAVs Using Proximal Policy Optimization", and extending it across a paired 168-run multi-seed robustness suite.

- Paper: https://ieeexplore.ieee.org/document/8780183
- Upstream Simulators: PyFly (21f5b5c), fixed-wing-gym, and custom stable-baselines (ece376f)

## 1. Summary of Key Findings
1. 5-Seed Table III Reproduction (2.0M Steps, num_envs=6): Two seeds converge (cnn_seed_0: 96.0% calm / 97.0% light success; cnn_seed_3: 76.0%), whereas three seeds (1, 2, 4) stall at 0.0% joint success due to flying-wing pitch-channel local minima (34.4% +/- 47.6% 5-seed calm mean vs. 100.0% PID).
2. 3.22M-Step Continuation Ablation: Extending cnn_seed_0 to 3.22M steps reduces roll rise time (1.159s -> 0.568s) and roll settling time (1.954s -> 1.675s), while control variation remains elevated (4.072 s^-1) and cnn_seed_1 remains pitch-locked (0.0%).
3. 168-Run Robustness Suite (None & Moderate Dryden Wind):
   - Sensor Noise (0.0x, 0.5x, 1.0x, 2.0x; 1x = 1 deg att, 0.5 m/s Va, 2 deg/s rate): 5-step 1D-CNN filtering limits actuator chatter to 4.97 s^-1 under 2.0x noise, whereas PID rises 36-fold to 10.07 s^-1.
   - Actuator Transport Delay (0, 2, 5, 10 steps = 0, 20, 50, 100 ms): 50 ms latency reduces 5-CNN success to 12.2% (10.2% moderate) while PID maintains 100.0% (91.0% moderate).
   - Aerodynamic Uncertainty (0%, +-10%, +-20%, +-30% across 29 coefficients): Gradual CNN degradation (34.4% -> 30.2% calm; Seed 0: 96% -> 91%) vs. 100.0% PID.

## 2. Package Layout
- verify.py : Quick Verification Component (< 2 min): verifies cached Table III & robustness metrics and executes live 6-DoF step-response rollouts (results/plots/verify_rollout_comparison.pdf).
- src/ & scripts/ : Reproduction, 3.22M ablation, 168-run robustness, ODE stiffness guard, and plotting scripts.
- models/ : Trained PPO-CNN weights and VecNormalize statistics (cnn_seed_0..4 and 322m ablations).
- data/ : Official 100-scenario Dryden wind test sets (none, light, moderate, severe).
- results/ : final_protocol_tables.txt, cached .npy outputs (results/cached_npy/), logs, and vector PDF figures.
- requirements.txt & environment/ : Pinned Python 3.7.12, TensorFlow 1.15.0, Gym 0.17.3, SciPy, and environment builder.

## 3. Environment Setup & Running Quick Verification (< 2 Minutes)
    bash environment/setup_env.sh
    conda activate fw37_cnn
    python verify.py

Expected verify.py output and tolerance: exact reproduction of cached Table III / robustness summary statistics (0.0 deviation) and live 6-DoF rollout plots within +-1e-5 floating-point tolerance on x86_64 CPU.

## 4. Reproducing Full Training & 168-Run Sweeps
    python scripts/01_eval_baselines.py
    bash scripts/02_train_cnn_seeds.sh 0 1 2 3 4
    python scripts/07_final_protocol_tables.py
    python scripts/08_make_protocol_plots.py

## 5. AI Use Statement
In accordance with the CMP620 course policy on AI tools, large language models (Claude and Gemini) were used for software debugging assistance (diagnosing SciPy solve_ivp stiffness handling and structuring modular Gym wrappers), verification script packaging, and English language editing. All reinforcement learning training runs, 168-run robustness simulations, numerical metrics, tables, plots, and scientific analyses were generated directly by executing the submitted code in the PyFly simulator and verified by the author.
