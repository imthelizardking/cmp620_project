import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EX_DIR = "/home/codespace/rlproject/fixed-wing-gym/gym_fixed_wing/examples"
ROBUST_DIR = os.path.join(EX_DIR, "project_results", "robustness")
FIG_DIR = os.path.join(EX_DIR, "project_results", "figures")

SWEEP_META = {
    "noise": {
        "levels": [0.0, 0.5, 1.0, 2.0],
        "tags": ["noise_0.0x", "noise_0.5x", "noise_1.0x", "noise_2.0x"],
        "xlabel": "Sensor Noise Multiplier (1x = 1 deg att, 0.5 m/s Va, 2 deg/s rate)",
        "title": "Sensor Noise",
    },
    "delay": {
        "levels": [0, 2, 5, 10],
        "tags": ["delay_0steps", "delay_2steps", "delay_5steps", "delay_10steps"],
        "xlabel": "Actuator Transport Delay (steps @ 100 Hz; 1 step = 10 ms)",
        "title": "Actuator Transport Delay",
    },
    "aero": {
        "levels": [0, 10, 20, 30],
        "tags": ["aero_0pct", "aero_10pct", "aero_20pct", "aero_30pct"],
        "xlabel": "Aerodynamic Coefficient Uncertainty (+/-%)",
        "title": "Aerodynamic Uncertainty",
    },
}


def load_summary(path):
    r = np.load(path, allow_pickle=True).item()
    s_all = np.asarray(r["success"]["all"], dtype=bool)
    succ = float(np.mean(s_all) * 100.0)
    st_vals = np.asarray(r["settling_time"]["all"], dtype=float)[s_all]
    st_vals = st_vals[~np.isnan(st_vals)] * 0.01
    cv_vals = np.asarray(r["control_variation"]["all"], dtype=float)[s_all]
    cv_vals = cv_vals[~np.isnan(cv_vals)]
    settle = float(np.mean(st_vals)) if len(st_vals) > 0 else np.nan
    cv = float(np.mean(cv_vals)) if len(cv_vals) > 0 else np.nan
    return succ, settle, cv, list(st_vals), list(cv_vals)


def mean_ci95(vals):
    v = np.asarray([x for x in vals if not np.isnan(x)], dtype=float)
    n = len(v)
    if n == 0:
        return np.nan, 0.0
    m = float(np.mean(v))
    if n < 2:
        return m, 0.0
    t_map = {2: 12.7062, 3: 4.3027, 4: 3.1824, 5: 2.7764}
    hw = float(t_map.get(n, 1.96) * np.std(v, ddof=1) / np.sqrt(n))
    return m, hw


def make_plot(turb):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig, axes = plt.subplots(3, 3, figsize=(14, 9.2), sharex=False)

    for col, sweep in enumerate(["noise", "delay", "aero"]):
        meta = SWEEP_META[sweep]
        x = meta["levels"]
        pid_s, pid_st, pid_cv = [], [], []
        cnn_s_m, cnn_s_ci = [], []
        cnn_st_m, cnn_st_sd = [], []
        cnn_cv_m, cnn_cv_sd = [], []

        for tag in meta["tags"]:
            p_pid = os.path.join(ROBUST_DIR, "{}_{}_{}_pid.npy".format(sweep, tag, turb))
            ps, pst, pcv, _, _ = load_summary(p_pid)
            pid_s.append(ps); pid_st.append(pst); pid_cv.append(pcv)

            s_list, st_list, cv_list = [], [], []
            for seed in range(5):
                p_s = os.path.join(ROBUST_DIR, "{}_{}_{}_cnn_seed_{}.npy".format(sweep, tag, turb, seed))
                sv, stv, cvv, _, _ = load_summary(p_s)
                s_list.append(sv); st_list.append(stv); cv_list.append(cvv)

            sm, sci = mean_ci95(s_list)
            cnn_s_m.append(sm); cnn_s_ci.append(sci)

            valid_st = [v for v in st_list if not np.isnan(v)]
            cnn_st_m.append(float(np.mean(valid_st)) if valid_st else np.nan)
            cnn_st_sd.append(float(np.std(valid_st, ddof=1)) if len(valid_st) > 1 else 0.0)

            valid_cv = [v for v in cv_list if not np.isnan(v)]
            cnn_cv_m.append(float(np.mean(valid_cv)) if valid_cv else np.nan)
            cnn_cv_sd.append(float(np.std(valid_cv, ddof=1)) if len(valid_cv) > 1 else 0.0)

        ax0, ax1, ax2 = axes[0, col], axes[1, col], axes[2, col]
        ax0.plot(x, pid_s, "s--", color="C1", linewidth=2.0, label="PID Baseline")
        ax0.errorbar(x, cnn_s_m, yerr=cnn_s_ci, fmt="o-", color="C0", linewidth=2.0, capsize=4, label="5-CNN Mean +/- 95% CI (n=5)")
        ax0.axhline(90.0, color="gray", linestyle=":", linewidth=1.0, label="90% Threshold")
        ax0.set_ylim(-5, 105)
        ax0.set_title("{} ({} turbulence)".format(meta["title"], turb), fontsize=10)
        ax0.grid(True, alpha=0.3)

        ax1.plot(x, pid_st, "s--", color="C1", linewidth=2.0, label="PID (successful runs)")
        ax1.errorbar(x, cnn_st_m, yerr=cnn_st_sd, fmt="o-", color="C0", linewidth=2.0, capsize=4, label="Valid CNN Seeds Mean +/- SD")
        ax1.grid(True, alpha=0.3)

        ax2.plot(x, pid_cv, "s--", color="C1", linewidth=2.0, label="PID (successful runs)")
        ax2.errorbar(x, cnn_cv_m, yerr=cnn_cv_sd, fmt="o-", color="C0", linewidth=2.0, capsize=4, label="Valid CNN Seeds Mean +/- SD")
        ax2.set_xlabel(meta["xlabel"], fontsize=9)
        ax2.grid(True, alpha=0.3)

        if col == 0:
            ax0.set_ylabel("All-State Success (%)")
            ax1.set_ylabel("Settling Time (s)")
            ax2.set_ylabel("Control Variation (s^-1)")
            ax0.legend(fontsize=8, loc="best")
            ax1.legend(fontsize=8, loc="best")

    fig.tight_layout()
    out_pdf = os.path.join(FIG_DIR, "robustness_5seed_vs_pid_{}.pdf".format(turb))
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_pdf.replace(".pdf", ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("[SAVED]", out_pdf)


if __name__ == "__main__":
    for t in ["none", "moderate"]:
        make_plot(t)
