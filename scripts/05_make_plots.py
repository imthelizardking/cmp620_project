import os
import glob
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.python.summary.summary_iterator import summary_iterator

FIG_DIR = "project_results/figures"
ROBUST_DIR = "project_results/robustness"

SWEEP_META = {
    "noise": {
        "levels": [0.0, 0.5, 1.0, 2.0],
        "tags": ["noise_0.0x", "noise_0.5x", "noise_1.0x", "noise_2.0x"],
        "xlabel": "Sensor Noise Multiplier (1x = 1° att, 0.5 m/s Va, 2°/s rate)",
        "title": "Sensor Noise Robustness",
    },
    "delay": {
        "levels": [0, 2, 5, 10],
        "tags": ["delay_0steps", "delay_2steps", "delay_5steps", "delay_10steps"],
        "xlabel": "Actuator Transport Delay (steps @ 100 Hz; 1 step = 10 ms)",
        "title": "Actuator Delay Robustness",
    },
    "aero": {
        "levels": [0, 10, 20, 30],
        "tags": ["aero_0pct", "aero_10pct", "aero_20pct", "aero_30pct"],
        "xlabel": "Aerodynamic Coefficient Uncertainty (±%)",
        "title": "Aerodynamic Uncertainty Robustness",
    },
}


def ci95_hw(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[~np.isnan(vals)]
    n = len(vals)
    if n < 2:
        return 0.0
    t_map = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
    return float(t_map.get(n, 1.96) * np.std(vals, ddof=1) / np.sqrt(n))


def extract_tb_curve(seed, tag="ep_info/success_all"):
    event_files = glob.glob(f"models/cnn_seed_{seed}/tb/**/events.out.tfevents.*", recursive=True)
    steps, vals = [], []
    for ef in sorted(event_files):
        try:
            for e in summary_iterator(ef):
                for v in e.summary.value:
                    if v.tag == tag:
                        steps.append(e.step)
                        vals.append(v.simple_value)
        except Exception:
            pass
    if not steps:
        return None, None
    order = np.argsort(steps)
    return np.array(steps)[order], np.array(vals)[order]


def plot_learning_curves():
    os.makedirs(FIG_DIR, exist_ok=True)
    grid = np.linspace(0, 2_000_000, 201)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))

    for ax, (tag, ylabel, scale) in zip(
        axes,
        [("ep_info/success_all", "Training Episode Success (%)", 100.0),
         ("episode_reward", "Episode Return", 1.0)]
    ):
        interp_curves = []
        for s in range(5):
            if not os.path.exists(f"models/cnn_seed_{s}/model.pkl") and not os.path.exists(f"models/cnn_seed_{s}/tb"):
                continue
            st, vl = extract_tb_curve(s, tag=tag)
            if st is not None and len(st) > 5:
                vl_s = vl * scale
                ax.plot(st / 1e6, vl_s, alpha=0.25, linewidth=1.0, label=f"Seed {s}")
                if st[-1] >= 100_000:
                    interp_curves.append(np.interp(grid, st, vl_s))

        if interp_curves:
            arr = np.vstack(interp_curves)
            mean = np.mean(arr, axis=0)
            hw = np.array([ci95_hw(arr[:, j]) for j in range(arr.shape[1])])
            ax.plot(grid / 1e6, mean, color="C0", linewidth=2.2, label=f"Mean (n={len(interp_curves)})")
            if len(interp_curves) >= 2:
                ax.fill_between(grid / 1e6, mean - hw, mean + hw, color="C0", alpha=0.2, label="95% CI")

        ax.set_xlabel("Environment Steps (Millions)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_p = os.path.join(FIG_DIR, "learning_curves.pdf")
    fig.savefig(out_p, bbox_inches="tight")
    fig.savefig(out_p.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_p}")


def load_metric_summary(npy_path):
    r = np.load(npy_path, allow_pickle=True).item()
    s_all = r["success"]["all"]
    succ = float(np.mean(s_all) * 100.0)
    cv = float(np.nanmean([v if s_all[i] else np.nan for i, v in enumerate(r["control_variation"]["all"])]))
    return succ, cv


def _load_metric(npy_path):
    r = np.load(npy_path, allow_pickle=True).item()
    s_all = r["success"]["all"]
    succ = float(np.mean(s_all) * 100.0)
    cv = float(np.nanmean([v if s_all[i] else np.nan for i, v in enumerate(r["control_variation"]["all"])]))
    return succ, cv


def plot_robustness_sweeps(turb="none"):
    import json
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.8), sharex=False)
    converged_seeds = []
    for s in range(5):
        rp = f"models/cnn_seed_{s}/resume_state.json"
        if os.path.exists(rp) and json.load(open(rp)).get("curriculum_level", 0.0) >= 0.9:
            converged_seeds.append(s)

    for col, sweep_name in enumerate(["noise", "delay", "aero"]):
        meta = SWEEP_META[sweep_name]
        x = meta["levels"]
        pid_succ, pid_cv = [], []
        pre_succ, pre_cv = [], []
        cnn_succ_m, cnn_succ_sd = [], []
        cnn_cv_m, cnn_cv_sd = [], []
        has_data = False

        for tag in meta["tags"]:
            p_pid = os.path.join(ROBUST_DIR, f"{sweep_name}_{tag}_{turb}_pid.npy")
            if os.path.exists(p_pid):
                has_data = True
                s_val, c_val = _load_metric(p_pid)
                pid_succ.append(s_val); pid_cv.append(c_val)
            else:
                pid_succ.append(np.nan); pid_cv.append(np.nan)

            p_pre = os.path.join(ROBUST_DIR, f"{sweep_name}_{tag}_{turb}_cnn_pretrained.npy")
            if os.path.exists(p_pre):
                has_data = True
                s_val, c_val = _load_metric(p_pre)
                pre_succ.append(s_val); pre_cv.append(c_val)
            else:
                pre_succ.append(np.nan); pre_cv.append(np.nan)

            seed_s, seed_c = [], []
            for s in converged_seeds:
                ps = os.path.join(ROBUST_DIR, f"{sweep_name}_{tag}_{turb}_cnn_seed_{s}.npy")
                if os.path.exists(ps):
                    sv, cv = _load_metric(ps)
                    seed_s.append(sv); seed_c.append(cv)

            if seed_s:
                has_data = True
                cnn_succ_m.append(float(np.mean(seed_s)))
                cnn_succ_sd.append(float(np.std(seed_s, ddof=1)) if len(seed_s) > 1 else 0.0)
                cnn_cv_m.append(float(np.nanmean(seed_c)))
                cnn_cv_sd.append(float(np.nanstd(seed_c, ddof=1)) if len(seed_c) > 1 else 0.0)
            else:
                cnn_succ_m.append(np.nan); cnn_succ_sd.append(0.0)
                cnn_cv_m.append(np.nan); cnn_cv_sd.append(0.0)

        ax_s = axes[0, col]
        ax_c = axes[1, col]
        if has_data:
            ax_s.plot(x, pid_succ, "s--", color="C1", linewidth=2, label="PID")
            ax_s.plot(x, pre_succ, "^-.", color="C2", linewidth=2, label="Author CNN (3.22M)")
            ax_s.errorbar(x, cnn_succ_m, yerr=cnn_succ_sd, fmt="o-", color="C0", linewidth=2, capsize=4, label=f"Ours CNN (2.0M, n={len(converged_seeds)})")

            ax_c.plot(x, pid_cv, "s--", color="C1", linewidth=2, label="PID")
            ax_c.plot(x, pre_cv, "^-.", color="C2", linewidth=2, label="Author CNN (3.22M)")
            ax_c.errorbar(x, cnn_cv_m, yerr=cnn_cv_sd, fmt="o-", color="C0", linewidth=2, capsize=4, label=f"Ours CNN (2.0M, n={len(converged_seeds)})")

        ax_s.set_title(f"{meta['title']} ({turb} wind)", fontsize=10)
        ax_s.set_ylim(-2, 105)
        ax_c.set_xlabel(meta["xlabel"], fontsize=9)
        ax_s.grid(True, alpha=0.3)
        ax_c.grid(True, alpha=0.3)
        if col == 0:
            ax_s.set_ylabel("All-State Success (%)")
            ax_c.set_ylabel("Control Variation (s⁻¹)")
            ax_s.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    out_p = os.path.join(FIG_DIR, f"robustness_degradation_{turb}.pdf")
    fig.savefig(out_p, bbox_inches="tight")
    fig.savefig(out_p.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {out_p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--turb", nargs="+", default=["none", "moderate"], choices=["none", "light", "moderate", "severe"])
    args = parser.parse_args()
    plot_learning_curves()
    for t in (args.turb if isinstance(args.turb, list) else [args.turb]):
        plot_robustness_sweeps(turb=t)
