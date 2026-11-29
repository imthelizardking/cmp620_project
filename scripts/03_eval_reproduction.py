import os
import sys
import subprocess
import argparse
import numpy as np

TURB_LEVELS = ["none", "light", "moderate", "severe"]
SEEDS = [0, 1, 2, 3, 4]
REPRO_DIR = "project_results/reproduction"
BASE_DIR = "project_results/baselines"

PAPER_TABLE_III = {
    "none": {
        "RL":  {"succ": (100, 100, 100, 100), "rise": (0.265, 0.661, 0.825), "settle": (1.584, 1.663, 2.798), "os": (21, 31, 24), "cv": 0.517},
        "PID": {"succ": (100, 100,  98,  98), "rise": (1.344, 0.228, 0.962), "settle": (2.050, 1.364, 2.198), "os": (35, 17,  4), "cv": 0.199},
    },
    "light": {
        "RL":  {"succ": (100, 100, 100, 100), "rise": (0.210, 0.773, 0.744), "settle": (1.676, 2.738, 1.806), "os": (33, 28, 36), "cv": 0.748},
        "PID": {"succ": (100, 100,  99,  99), "rise": (1.081, 0.294, 0.863), "settle": (2.057, 1.638, 2.369), "os": (20, 43,  6), "cv": 0.457},
    },
    "moderate": {
        "RL":  {"succ": (100, 100,  98,  98), "rise": (0.192, 1.474, 0.934), "settle": (2.167, 2.438, 4.085), "os": (54, 74, 54), "cv": 0.913},
        "PID": {"succ": (100,  93,  90,  87), "rise": (0.793, 0.525, 0.864), "settle": (2.764, 2.563, 3.460), "os": (35, 34, 70), "cv": 0.781},
    },
    "severe": {
        "RL":  {"succ": (100, 100,  92,  92), "rise": (0.166, 1.792, 1.585), "settle": (2.903, 7.049, 3.280), "os": (156, 93, 122), "cv": 1.083},
        "PID": {"succ": ( 99,  96,  87,  86), "rise": (0.630, 0.945, 1.343), "settle": (3.576, 5.256, 5.470), "os": (80, 92, 122), "cv": 1.117},
    },
}


def extract_metrics(npy_path):
    r = np.load(npy_path, allow_pickle=True).item()
    s_all = r["success"]["all"]

    def m_succ(metric, state, scale=1.0):
        vals = [v if s_all[i] else np.nan for i, v in enumerate(r[metric][state])]
        return float(np.nanmean(vals) * scale)

    return {
        "succ": (
            float(np.mean(r["success"]["roll"]) * 100),
            float(np.mean(r["success"]["pitch"]) * 100),
            float(np.mean(r["success"]["Va"]) * 100),
            float(np.mean(s_all) * 100),
        ),
        "rise": (
            m_succ("rise_time", "roll", 0.01),
            m_succ("rise_time", "pitch", 0.01),
            m_succ("rise_time", "Va", 0.01),
        ),
        "settle": (
            m_succ("settling_time", "roll", 0.01),
            m_succ("settling_time", "pitch", 0.01),
            m_succ("settling_time", "Va", 0.01),
        ),
        "os": (
            m_succ("overshoot", "roll", 100.0),
            m_succ("overshoot", "pitch", 100.0),
            m_succ("overshoot", "Va", 100.0),
        ),
        "cv": m_succ("control_variation", "all", 1.0),
    }


def evaluate_completed_seeds(force=False, num_envs=4):
    os.makedirs(REPRO_DIR, exist_ok=True)
    py_exe = sys.executable
    completed_seeds = []

    for seed in SEEDS:
        marker = f"models/cnn_seed_{seed}/COMPLETED"
        model_path = f"models/cnn_seed_{seed}/model.pkl"
        if not os.path.exists(marker) or not os.path.exists(model_path):
            print(f"[INFO] Seed {seed} not completed yet; skipping.")
            continue
        completed_seeds.append(seed)
        for turb in TURB_LEVELS:
            out_path = os.path.join(REPRO_DIR, f"cnn_seed_{seed}_{turb}.npy")
            if force or not os.path.exists(out_path):
                print(f"[EVAL] Seed {seed} on '{turb}' turbulence...")
                subprocess.run([
                    py_exe, "evaluate_controller.py",
                    f"test_sets/test_set_wind_{turb}_step20-20-3.npy",
                    "--num-envs", str(num_envs),
                    "--model-path", model_path,
                    "--turbulence-intensity", turb,
                    "--output-path", out_path
                ], check=True)
            else:
                print(f"[SKIP] Found {out_path}")
    return completed_seeds


def ci95(arr):
    arr = np.asarray(arr, dtype=float)
    n = len(arr)
    mean = float(np.nanmean(arr))
    if n < 2:
        return mean, 0.0
    t_map = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
    t_val = t_map.get(n, 1.96)
    hw = float(t_val * np.nanstd(arr, ddof=1) / np.sqrt(n))
    return mean, hw


def print_comparison(completed_seeds):
    if not completed_seeds:
        print("\nNo completed CNN seeds found yet. Run again once cnn_seed_0 finishes!")
        return

    print(f"\n=== REPRODUCTION SUMMARY OVER {len(completed_seeds)} COMPLETED SEED(S): {completed_seeds} ===")
    for turb in TURB_LEVELS:
        print(f"\n--- Turbulence: {turb.upper()} ---")
        paper_rl = PAPER_TABLE_III[turb]["RL"]
        repo_cnn = extract_metrics(os.path.join(BASE_DIR, f"cnn_pretrained_{turb}.npy"))
        seed_metrics = [extract_metrics(os.path.join(REPRO_DIR, f"cnn_seed_{s}_{turb}.npy")) for s in completed_seeds]

        s_all_m, s_all_ci = ci95([m["succ"][3] for m in seed_metrics])
        cv_m, cv_ci = ci95([m["cv"] for m in seed_metrics])
        print(f"  All-State Success (%): Paper={paper_rl['succ'][3]:5.1f} | RepoCNN={repo_cnn['succ'][3]:5.1f} | Ours={s_all_m:5.1f} +/- {s_all_ci:4.1f}")
        for idx, name in enumerate(["roll", "pitch", "Va"]):
            rm, rci = ci95([m["rise"][idx] for m in seed_metrics])
            sm, sci = ci95([m["settle"][idx] for m in seed_metrics])
            om, oci = ci95([m["os"][idx] for m in seed_metrics])
            print(
                f"  {name:<5} -> Rise(s): Paper={paper_rl['rise'][idx]:.3f}, Repo={repo_cnn['rise'][idx]:.3f}, Ours={rm:.3f}+/-{rci:.3f} | "
                f"Settle(s): Paper={paper_rl['settle'][idx]:.3f}, Repo={repo_cnn['settle'][idx]:.3f}, Ours={sm:.3f}+/-{sci:.3f} | "
                f"OS(%): Paper={paper_rl['os'][idx]:3.0f}, Repo={repo_cnn['os'][idx]:3.0f}, Ours={om:3.0f}+/-{oci:3.0f}"
            )
        print(f"  Control Var (s^-1)   : Paper={paper_rl['cv']:.3f} | RepoCNN={repo_cnn['cv']:.3f} | Ours={cv_m:.3f} +/- {cv_ci:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--table-only", action="store_true")
    args = parser.parse_args()

    if args.table_only:
        done = [s for s in SEEDS if os.path.exists(os.path.join(REPRO_DIR, f"cnn_seed_{s}_none.npy"))]
    else:
        done = evaluate_completed_seeds(force=args.force)
    print_comparison(done)
