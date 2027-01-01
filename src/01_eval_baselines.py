import os
import subprocess
import sys
import argparse
import numpy as np

TURB_LEVELS = ["none", "light", "moderate", "severe"]
OUT_DIR = "project_results/baselines"


def run_evaluations(force=False, num_envs=4):
    os.makedirs(OUT_DIR, exist_ok=True)
    py_exe = sys.executable

    for turb in TURB_LEVELS:
        test_set = f"test_sets/test_set_wind_{turb}_step20-20-3.npy"

        # 1. Pretrained CNN
        cnn_out = os.path.join(OUT_DIR, f"cnn_pretrained_{turb}.npy")
        if force or not os.path.exists(cnn_out):
            print(f"[RUN] Pretrained CNN on '{turb}' turbulence...")
            subprocess.run([
                py_exe, "evaluate_controller.py", test_set,
                "--num-envs", str(num_envs),
                "--model-path", "models/cnn_controller/model.pkl",
                "--turbulence-intensity", turb,
                "--output-path", cnn_out
            ], check=True)
        else:
            print(f"[SKIP] Found existing {cnn_out}")

        # 2. PID Baseline
        pid_out = os.path.join(OUT_DIR, f"pid_{turb}.npy")
        if force or not os.path.exists(pid_out):
            print(f"[RUN] PID baseline on '{turb}' turbulence...")
            subprocess.run([
                py_exe, "evaluate_controller.py", test_set,
                "--num-envs", str(num_envs),
                "--PID",
                "--env-config-path", "fixed_wing_config.json",
                "--turbulence-intensity", turb,
                "--output-path", pid_out
            ], check=True)
        else:
            print(f"[SKIP] Found existing {pid_out}")


def print_summary():
    header = (
        f"\n{'Turb':<10} {'Ctrl':<6} | {'Succ(phi/th/Va/All)':<21} | "
        f"{'Rise(s) phi/th/Va':<20} | {'Settle(s) phi/th/Va':<22} | "
        f"{'OS(%) phi/th/Va':<16} | {'CV':<6}"
    )
    print(header)
    print("-" * len(header))

    for turb in TURB_LEVELS:
        for label, prefix in [("CNN", "cnn_pretrained"), ("PID", "pid")]:
            path = os.path.join(OUT_DIR, f"{prefix}_{turb}.npy")
            r = np.load(path, allow_pickle=True).item()
            s_all = r["success"]["all"]

            def mean_succ_only(metric, state, scale=1.0):
                vals = [v if s_all[i] else np.nan for i, v in enumerate(r[metric][state])]
                return np.nanmean(vals) * scale

            succ = (
                f"{np.mean(r['success']['roll'])*100:3.0f}/"
                f"{np.mean(r['success']['pitch'])*100:3.0f}/"
                f"{np.mean(r['success']['Va'])*100:3.0f}/"
                f"{np.mean(s_all)*100:3.0f}"
            )
            rise = (
                f"{mean_succ_only('rise_time','roll',0.01):.3f}/"
                f"{mean_succ_only('rise_time','pitch',0.01):.3f}/"
                f"{mean_succ_only('rise_time','Va',0.01):.3f}"
            )
            sett = (
                f"{mean_succ_only('settling_time','roll',0.01):.3f}/"
                f"{mean_succ_only('settling_time','pitch',0.01):.3f}/"
                f"{mean_succ_only('settling_time','Va',0.01):.3f}"
            )
            os_v = (
                f"{mean_succ_only('overshoot','roll',100):3.0f}/"
                f"{mean_succ_only('overshoot','pitch',100):3.0f}/"
                f"{mean_succ_only('overshoot','Va',100):3.0f}"
            )
            cv = f"{mean_succ_only('control_variation','all',1.0):.3f}"
            print(f"{turb:<10} {label:<6} | {succ:<21} | {rise:<20} | {sett:<22} | {os_v:<16} | {cv:<6}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Re-run even if .npy files exist")
    parser.add_argument("--table-only", action="store_true", help="Only print summary table from saved .npy files")
    args = parser.parse_args()

    if not args.table_only:
        run_evaluations(force=args.force)
    print_summary()
