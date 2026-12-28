import os
import sys
import json
import shutil
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.python.summary.summary_iterator import summary_iterator
from stable_baselines import PPO2

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate_controller import evaluate_model_on_set
import importlib.util

spec04 = importlib.util.spec_from_file_location("mod04", os.path.join(os.path.dirname(__file__), "04_run_robustness.py"))
mod04 = importlib.util.module_from_spec(spec04)
spec04.loader.exec_module(mod04)

OUT_REPO = "/workspaces/cmp620_project/results/ablation_322m"
WORK_DIR = "project_results/ablation_322m"
os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(f"{OUT_REPO}/plots", exist_ok=True)
os.makedirs(f"{OUT_REPO}/models", exist_ok=True)


def summarize_res(r):
    sa = r["success"]["all"]
    succ = float(np.mean(sa) * 100.0)
    cv = float(np.nanmean([v if sa[i] else np.nan for i, v in enumerate(r["control_variation"]["all"])])) if any(sa) else float("nan")
    settle = float(np.nanmean([v if sa[i] else np.nan for i, v in enumerate(r["settling_time"]["all"])]) * 0.01) if any(sa) else float("nan")
    return succ, settle, cv


def eval_repro_and_robustness():
    models = ["cnn_seed_0_322m", "cnn_seed_1_322m"]
    lines = []
    lines.append("========================================================================================")
    lines.append("              2.0M -> 3.22M ABLATION STUDY SUMMARY (SEED 0 & SEED 1)                    ")
    lines.append("========================================================================================\n")

    # 1. Curriculum & Checkpoint Audit
    lines.append("1) TRAINING PROGRESSION AUDIT")
    lines.append(f"{'Controller':<20} | {'Steps':<10} | {'CurrLvl':<8} | {'None':<7} | {'Light':<7} | {'Mod':<7} | {'Severe':<7} | {'CV (None)'}")
    lines.append("-" * 92)

    # Load baseline 2.0M stats for direct comparison
    for base_s in [0, 1]:
        st2 = json.load(open(f"models/cnn_seed_{base_s}/resume_state.json"))
        s_vals = []
        cv2 = float("nan")
        for t in ["none", "light", "moderate", "severe"]:
            r = np.load(f"project_results/reproduction/cnn_seed_{base_s}_{t}.npy", allow_pickle=True).item()
            su, _, c = summarize_res(r)
            s_vals.append(su)
            if t == "none":
                cv2 = c
        lines.append(f"{f'cnn_seed_{base_s} (2.0M)':<20} | {st2['num_timesteps']:<10} | {st2['curriculum_level']:<8.2f} | {s_vals[0]:5.1f}% | {s_vals[1]:5.1f}% | {s_vals[2]:5.1f}% | {s_vals[3]:5.1f}% | {cv2:.3f}")

        # Evaluate 3.22M counterpart
        mname = f"cnn_seed_{base_s}_322m"
        mdir = f"models/{mname}"
        st3 = json.load(open(f"{mdir}/resume_state.json"))
        # Backup lightweight weights + state to repo folder
        os.makedirs(f"{OUT_REPO}/models/{mname}", exist_ok=True)
        for fn in ["model.pkl", "obs_rms.pkl", "ret_rms.pkl", "resume_state.json", "fixed_wing_config.json"]:
            if os.path.exists(f"{mdir}/{fn}"):
                shutil.copy2(f"{mdir}/{fn}", f"{OUT_REPO}/models/{mname}/{fn}")

        s3_vals = []
        cv3 = float("nan")
        for t in ["none", "light", "moderate", "severe"]:
            out_npy = f"{WORK_DIR}/repro_{mname}_{t}.npy"
            if not os.path.exists(out_npy):
                tf.compat.v1.reset_default_graph()
                tf_m = PPO2.load(f"{mdir}/model.pkl")
                res = evaluate_model_on_set(
                    f"test_sets/test_set_wind_{t}_step20-20-3.npy",
                    tf_m, f"{mdir}/fixed_wing_config.json",
                    num_envs=4, turbulence_intensity=t, norm_data_path=mdir, use_pid=False
                )
                if getattr(tf_m, "sess", None) is not None:
                    tf_m.sess.close()
                np.save(out_npy, res)
            r3 = np.load(out_npy, allow_pickle=True).item()
            su, _, c = summarize_res(r3)
            s3_vals.append(su)
            if t == "none":
                cv3 = c
        lines.append(f"{f'{mname}':<20} | {st3['num_timesteps']:<10} | {st3['curriculum_level']:<8.2f} | {s3_vals[0]:5.1f}% | {s3_vals[1]:5.1f}% | {s3_vals[2]:5.1f}% | {s3_vals[3]:5.1f}% | {cv3:.3f}")
        lines.append("-" * 92)

    # 2. Robustness sweeps for converged 3.22M models
    converged_322m = []
    for mname in models:
        st3 = json.load(open(f"models/{mname}/resume_state.json"))
        if st3.get("curriculum_level", 0.0) >= 0.9:
            converged_322m.append(mname)

    for sweep_name in ["noise", "delay", "aero"]:
        scfg = mod04.SWEEP_CONFIGS[sweep_name]
        param_name = scfg["param"]
        for turb in ["none", "moderate"]:
            test_set = f"test_sets/test_set_wind_{turb}_step20-20-3.npy"
            lines.append(f"\n=== SWEEP: {sweep_name.upper()} | TURB: {turb.upper()} ===")
            hdr = f"{'Level':<15} | {'Author 3.22M':<17} | {'Seed0 (2.0M)':<17} | {'Seed0 (3.22M)':<17}"
            if "cnn_seed_1_322m" in converged_322m:
                hdr += f" | {'Seed1 (3.22M)':<17}"
            lines.append(hdr)
            lines.append("-" * len(hdr))

            for level in scfg["levels"]:
                lvl_tag = scfg["label_fn"](level)
                for mname in converged_322m:
                    out_p = f"{WORK_DIR}/{sweep_name}_{lvl_tag}_{turb}_{mname}.npy"
                    if not os.path.exists(out_p):
                        print(f"[RUN 3.22M] {mname} | {lvl_tag} | turb={turb}")
                        kw = {"noise_scale": 0.0, "delay_steps": 0, "aero_delta": 0.0}
                        kw[param_name] = level
                        mdir = f"models/{mname}"
                        tf.compat.v1.reset_default_graph()
                        tf_m = PPO2.load(f"{mdir}/model.pkl")
                        res = mod04.evaluate_perturbed(
                            test_set, tf_m, f"{mdir}/fixed_wing_config.json",
                            norm_data_path=mdir, num_envs=4, turbulence_intensity=turb, use_pid=False, **kw
                        )
                        if getattr(tf_m, "sess", None) is not None:
                            tf_m.sess.close()
                        np.save(out_p, res)

                r_pre = np.load(f"project_results/robustness/{sweep_name}_{lvl_tag}_{turb}_cnn_pretrained.npy", allow_pickle=True).item()
                r_s0_2m = np.load(f"project_results/robustness/{sweep_name}_{lvl_tag}_{turb}_cnn_seed_0.npy", allow_pickle=True).item()
                r_s0_3m = np.load(f"{WORK_DIR}/{sweep_name}_{lvl_tag}_{turb}_cnn_seed_0_322m.npy", allow_pickle=True).item()

                sp, _, cp = summarize_res(r_pre)
                s2, _, c2 = summarize_res(r_s0_2m)
                s3, _, c3 = summarize_res(r_s0_3m)
                row = f"{lvl_tag:<15} | {sp:5.1f}% / {cp:5.2f}   | {s2:5.1f}% / {c2:5.2f}   | {s3:5.1f}% / {c3:5.2f}  "
                if "cnn_seed_1_322m" in converged_322m:
                    r_s1_3m = np.load(f"{WORK_DIR}/{sweep_name}_{lvl_tag}_{turb}_cnn_seed_1_322m.npy", allow_pickle=True).item()
                    s13, _, c13 = summarize_res(r_s1_3m)
                    row += f" | {s13:5.1f}% / {c13:5.2f}  "
                lines.append(row)

    summary_txt = "\n".join(lines) + "\n"
    print(summary_txt)
    with open(f"{OUT_REPO}/ablation_322m_summary.txt", "w") as f:
        f.write(summary_txt)


def make_ablation_plots():
    import glob
    # Plot 1: Extended Learning Curves (0 -> 3.22M) for Seed 0 and Seed 1
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for idx, (mname, label, color) in enumerate([
        ("cnn_seed_0_322m", "Seed 0 (Converged -> Extended to 3.22M)", "C0"),
        ("cnn_seed_1_322m", "Seed 1 (Stuck @ 0.25 -> Extended to 3.22M)", "C3"),
    ]):
        efiles = glob.glob(f"models/{mname}/tb/**/events.out.tfevents.*", recursive=True)
        for ax_i, (tag, ylabel) in enumerate([("ep_info/curriculum_level", "Curriculum Level"), ("ep_info/success_all", "Training Success Rate")]):
            steps, vals = [], []
            for ef in sorted(efiles):
                try:
                    for e in summary_iterator(ef):
                        for v in e.summary.value:
                            if v.tag == tag:
                                steps.append(e.step); vals.append(v.simple_value)
                except Exception:
                    pass
            if steps:
                order = np.argsort(steps)
                s_arr, v_arr = np.array(steps)[order] / 1e6, np.array(vals)[order]
                if len(v_arr) > 15:
                    kernel = np.ones(10) / 10.0
                    v_smooth = np.convolve(v_arr, kernel, mode="valid")
                    s_smooth = s_arr[len(s_arr) - len(v_smooth):]
                    axes[ax_i].plot(s_smooth, v_smooth, linewidth=2, color=color, label=label)
                else:
                    axes[ax_i].plot(s_arr, v_arr, linewidth=2, color=color, label=label)
    for ax_i, title in enumerate(["Curriculum Progression (0 -> 3.22M)", "Training Episode Success (0 -> 3.22M)"]):
        axes[ax_i].axvline(2.0, color="k", linestyle="--", alpha=0.6, label="Paper Budget (2.0M)")
        axes[ax_i].set_title(title, fontsize=10)
        axes[ax_i].set_xlabel("Timesteps (Millions)")
        axes[ax_i].grid(True, alpha=0.3)
        axes[ax_i].legend(fontsize=8)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(f"{OUT_REPO}/plots/extended_322m_learning_curves.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Seed 0 (2.0M) vs Seed 0 (3.22M) vs Author (3.22M) vs PID Robustness
    SWEEP_META = {
        "noise": ([0.0, 0.5, 1.0, 2.0], ["noise_0.0x", "noise_0.5x", "noise_1.0x", "noise_2.0x"], "Sensor Noise Multiplier", "Sensor Noise"),
        "delay": ([0, 2, 5, 10], ["delay_0steps", "delay_2steps", "delay_5steps", "delay_10steps"], "Actuator Delay (steps @ 100Hz)", "Actuator Delay"),
        "aero":  ([0, 10, 20, 30], ["aero_0pct", "aero_10pct", "aero_20pct", "aero_30pct"], "Aero Uncertainty (±%)", "Aero Uncertainty"),
    }
    for turb in ["none", "moderate"]:
        fig, axes = plt.subplots(2, 3, figsize=(14, 6.8))
        for col, sname in enumerate(["noise", "delay", "aero"]):
            x, tags, xlabel, title = SWEEP_META[sname]
            series = [
                ("PID", "s--", "C1", [f"project_results/robustness/{sname}_{t}_{turb}_pid.npy" for t in tags]),
                ("Author CNN (3.22M)", "^-.", "C2", [f"project_results/robustness/{sname}_{t}_{turb}_cnn_pretrained.npy" for t in tags]),
                ("Seed 0 @ 2.0M", "o--", "C0", [f"project_results/robustness/{sname}_{t}_{turb}_cnn_seed_0.npy" for t in tags]),
                ("Seed 0 @ 3.22M (Extended)", "D-", "C4", [f"{WORK_DIR}/{sname}_{t}_{turb}_cnn_seed_0_322m.npy" for t in tags]),
            ]
            for lbl, fmt, clr, paths in series:
                su_l, cv_l = [], []
                for p in paths:
                    if os.path.exists(p):
                        su, _, cv = summarize_res(np.load(p, allow_pickle=True).item())
                        su_l.append(su); cv_l.append(cv)
                    else:
                        su_l.append(np.nan); cv_l.append(np.nan)
                axes[0, col].plot(x, su_l, fmt, color=clr, linewidth=2, label=lbl)
                axes[1, col].plot(x, cv_l, fmt, color=clr, linewidth=2, label=lbl)
            axes[0, col].set_title(f"{title} ({turb} wind)", fontsize=10)
            axes[0, col].set_ylim(-2, 105)
            axes[1, col].set_xlabel(xlabel, fontsize=9)
            axes[0, col].grid(True, alpha=0.3); axes[1, col].grid(True, alpha=0.3)
            if col == 0:
                axes[0, col].set_ylabel("All-State Success (%)")
                axes[1, col].set_ylabel("Control Variation (s⁻¹)")
                axes[0, col].legend(fontsize=7.5, loc="lower left")
        fig.tight_layout()
        for ext in ["pdf", "png"]:
            fig.savefig(f"{OUT_REPO}/plots/ablation_322m_robustness_{turb}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
    print("[SAVED] All ablation_322m plots generated.")


if __name__ == "__main__":
    eval_repro_and_robustness()
    make_ablation_plots()
