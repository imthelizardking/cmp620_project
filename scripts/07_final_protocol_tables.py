import os
import sys
import time
import argparse
import numpy as np
import tensorflow as tf

from stable_baselines.bench import Monitor
from stable_baselines.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines.common import set_global_seeds
from stable_baselines import PPO2
from gym_fixed_wing.fixed_wing import FixedWingAircraft
from pyfly.pid_controller import PIDController

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from robustness_wrappers import RobustnessWrapper

EX_DIR = "/home/codespace/rlproject/fixed-wing-gym/gym_fixed_wing/examples"
BASE_RES = os.path.join(EX_DIR, "project_results")
ROBUST_DIR = os.path.join(BASE_RES, "robustness")
OUT_SUMMARY = "/workspaces/cmp620_project/results/final_protocol_tables.txt"

TURBS = ["none", "light", "moderate", "severe"]
STATES = ["roll", "pitch", "Va"]

PAPER = {
    "none": {
        "RL":  {"succ": [100.0, 100.0, 100.0, 100.0], "rise": [0.265, 0.661, 0.825], "settle": [1.584, 1.663, 2.798], "os": [21.0, 31.0, 24.0], "cv": 0.517},
        "PID": {"succ": [100.0, 100.0,  98.0,  98.0], "rise": [1.344, 0.228, 0.962], "settle": [2.050, 1.364, 2.198], "os": [35.0, 17.0,  4.0], "cv": 0.199},
    },
    "light": {
        "RL":  {"succ": [100.0, 100.0, 100.0, 100.0], "rise": [0.210, 0.773, 0.744], "settle": [1.676, 2.738, 1.806], "os": [33.0, 28.0, 36.0], "cv": 0.748},
        "PID": {"succ": [100.0, 100.0,  99.0,  99.0], "rise": [1.081, 0.294, 0.863], "settle": [2.057, 1.638, 2.369], "os": [20.0, 43.0,  6.0], "cv": 0.457},
    },
    "moderate": {
        "RL":  {"succ": [100.0, 100.0,  98.0,  98.0], "rise": [0.192, 1.474, 0.934], "settle": [2.167, 2.438, 4.085], "os": [54.0, 74.0, 54.0], "cv": 0.913},
        "PID": {"succ": [100.0,  93.0,  90.0,  87.0], "rise": [0.793, 0.525, 0.864], "settle": [2.764, 2.563, 3.460], "os": [35.0, 34.0, 70.0], "cv": 0.781},
    },
    "severe": {
        "RL":  {"succ": [100.0, 100.0,  92.0,  92.0], "rise": [0.166, 1.792, 1.585], "settle": [2.903, 7.049, 3.280], "os": [156.0, 93.0, 122.0], "cv": 1.083},
        "PID": {"succ": [ 99.0,  96.0,  87.0,  86.0], "rise": [0.630, 0.945, 1.343], "settle": [3.576, 5.256, 5.470], "os": [80.0, 92.0, 122.0], "cv": 1.117},
    },
}

SWEEP_CONFIGS = {
    "noise": {"param": "noise_scale", "levels": [0.0, 0.5, 1.0, 2.0], "label_fn": lambda x: "noise_{:.1f}x".format(x)},
    "delay": {"param": "delay_steps", "levels": [0, 2, 5, 10], "label_fn": lambda x: "delay_{:d}steps".format(int(x))},
    "aero":  {"param": "aero_delta",  "levels": [0.0, 0.10, 0.20, 0.30], "label_fn": lambda x: "aero_{:d}pct".format(int(round(x * 100)))},
}


def install_ode_stiffness_guard(max_evals=200):
    import scipy.integrate
    import pyfly.pyfly as pyfly_mod
    if getattr(scipy.integrate, "_stiff_guard_installed", False):
        return
    orig_solve_ivp = scipy.integrate.solve_ivp

    def guarded_solve_ivp(fun, t_span, y0, *args, **kwargs):
        calls = [0]

        def wrapped_fun(t, y):
            calls[0] += 1
            if calls[0] > max_evals or not np.all(np.isfinite(y)):
                raise pyfly_mod.ConstraintException("ode_stiffness", float(calls[0]), float(max_evals))
            return fun(t, y)

        return orig_solve_ivp(wrapped_fun, t_span, y0, *args, **kwargs)

    scipy.integrate.solve_ivp = guarded_solve_ivp
    scipy.integrate._stiff_guard_installed = True


def make_robust_env_safe(config_path, rank, seed=0, config_kw=None, sim_config_kw=None,
                         noise_scale=0.0, delay_steps=0, aero_delta=0.0, base_seed=12345, max_ode_evals=200):
    def _init():
        install_ode_stiffness_guard(max_evals=max_ode_evals)
        env = FixedWingAircraft(config_path, config_kw=config_kw, sim_config_kw=sim_config_kw)
        env = RobustnessWrapper(
            env,
            noise_scale=noise_scale,
            delay_steps=delay_steps,
            aero_delta=aero_delta,
            base_seed=base_seed,
        )
        env = Monitor(env, filename=None, allow_early_resets=True)
        env.seed(seed + rank)
        return env
    set_global_seeds(seed)
    return _init


def evaluate_perturbed_safe(set_path, model, config_path, norm_data_path=None, num_envs=4,
                            turbulence_intensity="none", use_pid=False,
                            noise_scale=0.0, delay_steps=0, aero_delta=0.0, base_seed=12345):
    scenarios = list(enumerate(np.load(set_path, allow_pickle=True)))
    scenario_count = len(scenarios)
    metrics = ("success", "control_variation", "rise_time", "overshoot", "settling_time")

    config_kw = {
        "steps_max": 1500,
        "target": {
            "on_success": "done",
            "success_streak_fraction": 1,
            "success_streak_req": 100,
            "states": {0: {"bound": 5}, 1: {"bound": 5}, 2: {"bound": 2}},
        },
    }
    if use_pid:
        config_kw["action"] = {"scale_space": False}

    sim_config_kw = {
        "turbulence": turbulence_intensity != "none",
        "turbulence_intensity": turbulence_intensity,
    }

    test_env = SubprocVecEnv([
        make_robust_env_safe(
            config_path, i, config_kw=config_kw, sim_config_kw=sim_config_kw,
            noise_scale=noise_scale, delay_steps=delay_steps, aero_delta=aero_delta, base_seed=base_seed
        )
        for i in range(num_envs)
    ])

    if use_pid:
        dt = test_env.get_attr("simulator")[0].dt
        for pid in model:
            pid.dt = dt
        env_cfg = test_env.get_attr("cfg")[0]
        obs_states = [var["name"] for var in env_cfg["observation"]["states"]]
        phi_i, theta_i, Va_i = obs_states.index("roll"), obs_states.index("pitch"), obs_states.index("Va")
        omega_i = [obs_states.index("omega_p"), obs_states.index("omega_q"), obs_states.index("omega_r")]
    else:
        test_env = VecNormalize(test_env)
        assert norm_data_path is not None
        test_env.load_running_average(norm_data_path)
        test_env.training = False

    res = {m: {} for m in metrics}
    res["rewards"] = [[] for _ in range(scenario_count)]
    res["scenario_order"] = []
    res["terminations"] = []
    active_envs = [i < scenario_count for i in range(num_envs)]
    env_scen_i = [0 for _ in range(num_envs)]
    test_done = False
    obs = np.array([np.zeros(test_env.observation_space.shape) for _ in range(num_envs)])
    done = [True for _ in range(num_envs)]
    info = None

    while not test_done:
        for i, env_done in enumerate(done):
            if env_done:
                if len(scenarios) > 0 or active_envs[i]:
                    if info is not None and active_envs[i]:
                        res["scenario_order"].append(env_scen_i[i])
                        res["terminations"].append(info[i].get("termination", "unknown"))
                        for metric in metrics:
                            if isinstance(info[i][metric], dict):
                                for state, value in info[i][metric].items():
                                    res[metric].setdefault(state, []).append(value)
                            else:
                                res[metric].setdefault("all", []).append(info[i][metric])

                    if len(scenarios) > 0:
                        scen_idx, scenario = scenarios.pop(0)
                        env_scen_i[i] = scen_idx
                        obs[i] = test_env.env_method("reset", indices=i, scenario_id=scen_idx, **scenario)[0]
                        if use_pid:
                            model[i].reset()
                            model[i].set_reference(
                                scenario["target"]["roll"],
                                scenario["target"]["pitch"],
                                scenario["target"]["Va"],
                            )
                    else:
                        active_envs[i] = False

        if len(scenarios) == 0:
            test_done = not any(active_envs)
            if test_done:
                break

        if use_pid:
            actions = []
            for i, pid in enumerate(model):
                roll, pitch, Va = obs[i, phi_i], obs[i, theta_i], obs[i, Va_i]
                omega = obs[i, omega_i]
                if info is not None and "target" in info[i]:
                    pid.set_reference(
                        phi=info[i]["target"]["roll"],
                        theta=info[i]["target"]["pitch"],
                        va=info[i]["target"]["Va"],
                    )
                actions.append(pid.get_action(roll, pitch, Va, omega))
            actions = np.array(actions)
        else:
            actions, _ = model.predict(obs, deterministic=True)

        obs, rew, done, info = test_env.step(actions)
        for i, env_rew in enumerate(rew):
            if active_envs[i]:
                res["rewards"][env_scen_i[i]].append(env_rew)

    test_env.close()
    return res


def load_m(path):
    r = np.load(path, allow_pickle=True).item()
    s_all = np.asarray(r["success"]["all"], dtype=bool)

    def ms(metric, st, scale=1.0):
        arr = np.asarray(r[metric][st], dtype=float)
        vals = arr[s_all]
        vals = vals[~np.isnan(vals)]
        return float(np.mean(vals) * scale) if len(vals) > 0 else np.nan

    def raw_succ_vals(metric, st, scale=1.0):
        arr = np.asarray(r[metric][st], dtype=float)
        vals = arr[s_all]
        vals = vals[~np.isnan(vals)]
        return list(vals * scale)

    return {
        "n_succ": int(np.sum(s_all)),
        "succ": [float(np.mean(r["success"][k]) * 100.0) for k in ["roll", "pitch", "Va", "all"]],
        "rise": [ms("rise_time", k, 0.01) for k in STATES],
        "settle": [ms("settling_time", k, 0.01) for k in STATES],
        "settle_all": ms("settling_time", "all", 0.01),
        "os": [ms("overshoot", k, 100.0) for k in STATES],
        "cv": ms("control_variation", "all", 1.0),
        "raw_rise": [raw_succ_vals("rise_time", k, 0.01) for k in STATES],
        "raw_settle": [raw_succ_vals("settling_time", k, 0.01) for k in STATES],
        "raw_settle_all": raw_succ_vals("settling_time", "all", 0.01),
        "raw_cv": raw_succ_vals("control_variation", "all", 1.0),
    }


def stats_valid(vals):
    v = np.asarray([x for x in vals if not np.isnan(x)], dtype=float)
    n = len(v)
    if n == 0:
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(v))
    if n == 1:
        return mean, 0.0, 0.0, 1
    sd = float(np.std(v, ddof=1))
    t_map = {2: 12.7062, 3: 4.3027, 4: 3.1824, 5: 2.7764}
    t_val = t_map.get(n, 1.96)
    hw = float(t_val * sd / np.sqrt(n))
    return mean, sd, hw, n


def run_missing_5seed_robustness(num_envs=4, max_runs=None):
    os.makedirs(ROBUST_DIR, exist_ok=True)
    all_ctrls = [("pid", None)] + [
        ("cnn_seed_{}".format(s), os.path.join(EX_DIR, "models", "cnn_seed_{}".format(s), "model.pkl"))
        for s in range(5)
    ]
    done_runs = 0

    for sweep_name in ["noise", "delay", "aero"]:
        scfg = SWEEP_CONFIGS[sweep_name]
        param_name = scfg["param"]
        for turb in ["none", "moderate"]:
            test_set = os.path.join(EX_DIR, "test_sets", "test_set_wind_{}_step20-20-3.npy".format(turb))
            for level in scfg["levels"]:
                lvl_tag = scfg["label_fn"](level)
                for ctrl_name, model_path in all_ctrls:
                    out_file = os.path.join(ROBUST_DIR, "{}_{}_{}_{}.npy".format(sweep_name, lvl_tag, turb, ctrl_name))
                    if not os.path.exists(out_file):
                        t0 = time.time()
                        print("[RUN-MISSING] {} | {} | turb={}".format(ctrl_name, lvl_tag, turb), flush=True)
                        kw = {"noise_scale": 0.0, "delay_steps": 0, "aero_delta": 0.0}
                        kw[param_name] = level
                        if ctrl_name == "pid":
                            model = [PIDController() for _ in range(num_envs)]
                            res = evaluate_perturbed_safe(
                                test_set, model, os.path.join(EX_DIR, "fixed_wing_config.json"),
                                num_envs=num_envs, turbulence_intensity=turb, use_pid=True, **kw
                            )
                        else:
                            tf.compat.v1.reset_default_graph()
                            tf_model = PPO2.load(load_path=model_path)
                            cfg_p = os.path.join(os.path.dirname(model_path), "fixed_wing_config.json")
                            norm_p = os.path.dirname(model_path)
                            res = evaluate_perturbed_safe(
                                test_set, tf_model, cfg_p, norm_data_path=norm_p,
                                num_envs=num_envs, turbulence_intensity=turb, use_pid=False, **kw
                            )
                            if getattr(tf_model, "sess", None) is not None:
                                tf_model.sess.close()
                        np.save(out_file, res)
                        stiff_cnt = sum(1 for t in res.get("terminations", []) if t == "ode_stiffness")
                        succ_pct = float(np.mean(res["success"]["all"]) * 100.0)
                        print("  [DONE in {:.1f}s] Succ={:.1f}% | stiff_aborts={}/100".format(time.time() - t0, succ_pct, stiff_cnt), flush=True)
                        done_runs += 1
                        if max_runs is not None and done_runs >= max_runs:
                            return


def print_table_iii(lines):
    lines.append("================================================================================")
    lines.append("PART 1A: PRIMARY TABLE III CELL-BY-CELL VALIDATION (5 CNN SEEDS & PID vs PAPER)")
    lines.append("================================================================================")
    for turb in TURBS:
        lines.append("\n--- TURBULENCE: {} ---".format(turb.upper()))
        seeds = [load_m(os.path.join(BASE_RES, "reproduction", "cnn_seed_{}_{}.npy".format(s, turb))) for s in range(5)]
        pid = load_m(os.path.join(BASE_RES, "baselines", "pid_{}.npy".format(turb)))
        prl = PAPER[turb]["RL"]
        ppid = PAPER[turb]["PID"]

        lines.append("  Per-seed All-State Succ (%): " + str([round(m["succ"][3], 1) for m in seeds]))
        lines.append("  Per-seed Roll Succ (%)     : " + str([round(m["succ"][0], 1) for m in seeds]))
        lines.append("  Per-seed Pitch Succ (%)    : " + str([round(m["succ"][1], 1) for m in seeds]))
        lines.append("  Per-seed Va Succ (%)       : " + str([round(m["succ"][2], 1) for m in seeds]))

        for idx, sname in enumerate(["roll", "pitch", "Va", "all"]):
            m, sd, hw, n = stats_valid([x["succ"][idx] for x in seeds])
            tgt = prl["succ"][idx]
            diff = m - tgt
            ci_lo, ci_hi = m - hw, m + hw
            by_abs = abs(diff) <= 5.0
            by_ci = (ci_lo <= tgt <= ci_hi)
            pid_tgt = ppid["succ"][idx]
            pid_our = pid["succ"][idx]
            pid_diff = pid_our - pid_tgt
            lines.append(
                "  Succ-{:<5} | Paper={:5.1f}% | 5Seed={:5.1f}+/-{:4.1f} (95%CI [{:6.1f},{:6.1f}], n={}) | Diff={:+6.1f}pp | Abs<=5pp:{} | InCI:{} || PID Paper={:5.1f}%, Ours={:5.1f}% (Diff={:+5.1f}pp)".format(
                    sname, tgt, m, sd, ci_lo, ci_hi, n, diff, by_abs, by_ci, pid_tgt, pid_our, pid_diff
                )
            )

        for metric, label, unit, is_time in [("rise", "Rise", "s", True), ("settle", "Settle", "s", True), ("os", "OS", "%", False)]:
            for idx, sname in enumerate(STATES):
                m, sd, hw, n = stats_valid([x[metric][idx] for x in seeds])
                tgt = prl[metric][idx]
                diff = m - tgt
                rel = (diff / tgt) * 100.0 if tgt != 0 else np.nan
                ci_lo, ci_hi = m - hw, m + hw
                if is_time:
                    by_rel = abs(rel) <= 30.0
                    by_ci = (ci_lo <= tgt <= ci_hi)
                    tol_s = "Rel<=30%:{} | InCI:{}".format(by_rel, by_ci)
                else:
                    tol_s = "Diagnostic(no_time_tol)"
                pid_tgt = ppid[metric][idx]
                pid_our = pid[metric][idx]
                pid_rel = ((pid_our - pid_tgt) / pid_tgt) * 100.0 if pid_tgt != 0 else np.nan
                lines.append(
                    "  {}-{:<5} | Paper={:6.3f}{} | ValidSeeds(n={})={:6.3f}+/-{:5.3f} (CI [{:7.3f},{:7.3f}]) | Diff={:+6.3f} ({:+6.1f}%) | {} || PID Paper={:6.3f}, Ours={:6.3f} ({:+5.1f}%)".format(
                        label, sname, tgt, unit, n, m, sd, ci_lo, ci_hi, diff, rel, tol_s, pid_tgt, pid_our, pid_rel
                    )
                )

        m, sd, hw, n = stats_valid([x["cv"] for x in seeds])
        tgt = prl["cv"]
        diff = m - tgt
        rel = (diff / tgt) * 100.0
        pid_tgt = ppid["cv"]
        pid_our = pid["cv"]
        pid_rel = ((pid_our - pid_tgt) / pid_tgt) * 100.0
        lines.append(
            "  CV-all     | Paper={:6.3f}  | ValidSeeds(n={})={:6.3f}+/-{:5.3f} (CI [{:7.3f},{:7.3f}]) | Diff={:+6.3f} ({:+6.1f}%) | Diagnostic || PID Paper={:6.3f}, Ours={:6.3f} ({:+5.1f}%)".format(
                tgt, n, m, sd, m - hw, m + hw, diff, rel, pid_tgt, pid_our, pid_rel
            )
        )

    lines.append("\n================================================================================")
    lines.append("PART 1B: SECONDARY REFERENCE SEPARATION (PRETRAINED REPO 3.22M & OUR 3.22M)")
    lines.append("================================================================================")
    for turb in TURBS:
        pre = load_m(os.path.join(BASE_RES, "baselines", "cnn_pretrained_{}.npy".format(turb)))
        s0 = load_m(os.path.join(BASE_RES, "reproduction", "cnn_seed_0_{}.npy".format(turb)))
        s3 = load_m(os.path.join(BASE_RES, "reproduction", "cnn_seed_3_{}.npy".format(turb)))
        lines.append(
            "  {:8s} | RepoPretrained(3.22M): Succ={:5.1f}%, Rise={:.3f}/{:.3f}/{:.3f}, Settle={:.3f}/{:.3f}/{:.3f}, CV={:.3f} || Seed0(2M): Succ={:5.1f}%, CV={:.3f} || Seed3(2M): Succ={:5.1f}%, CV={:.3f}".format(
                turb.upper(), pre["succ"][3], pre["rise"][0], pre["rise"][1], pre["rise"][2],
                pre["settle"][0], pre["settle"][1], pre["settle"][2], pre["cv"],
                s0["succ"][3], s0["cv"], s3["succ"][3], s3["cv"]
            )
        )


def print_robustness_5seed_tables(lines):
    lines.append("\n================================================================================")
    lines.append("PART 2: 3 PERTURBATION FAMILIES x {NONE, MODERATE} - ALL 5 CNN POLICIES vs PID")
    lines.append("Rule: Failures kept in 5-seed Success Rate; Durations & CV over successful runs")
    lines.append("================================================================================")
    for sweep_name in ["noise", "delay", "aero"]:
        scfg = SWEEP_CONFIGS[sweep_name]
        for turb in ["none", "moderate"]:
            lines.append("\n=== SWEEP: {} | TURBULENCE: {} ===".format(sweep_name.upper(), turb.upper()))
            for level in scfg["levels"]:
                lvl_tag = scfg["label_fn"](level)
                pid_p = os.path.join(ROBUST_DIR, "{}_{}_{}_pid.npy".format(sweep_name, lvl_tag, turb))
                seed_paths = [os.path.join(ROBUST_DIR, "{}_{}_{}_cnn_seed_{}.npy".format(sweep_name, lvl_tag, turb, s)) for s in range(5)]
                if not os.path.exists(pid_p) or not all(os.path.exists(p) for p in seed_paths):
                    lines.append("  {:14s} | [PENDING SOME SEED NPY FILES]".format(lvl_tag))
                    continue
                pid_m = load_m(pid_p)
                s_ms = [load_m(p) for p in seed_paths]

                succ_m, succ_sd, succ_hw, _ = stats_valid([x["succ"][3] for x in s_ms])
                per_seed_succ = [round(x["succ"][3], 1) for x in s_ms]

                set_m, set_sd, set_hw, n_valid = stats_valid([x["settle_all"] for x in s_ms])
                s_roll_m, _, _, _ = stats_valid([x["settle"][0] for x in s_ms])
                s_pit_m, _, _, _ = stats_valid([x["settle"][1] for x in s_ms])
                s_va_m, _, _, _ = stats_valid([x["settle"][2] for x in s_ms])
                cv_m, cv_sd, cv_hw, _ = stats_valid([x["cv"] for x in s_ms])
                r_roll_m, _, _, _ = stats_valid([x["rise"][0] for x in s_ms])
                r_pit_m, _, _, _ = stats_valid([x["rise"][1] for x in s_ms])
                r_va_m, _, _, _ = stats_valid([x["rise"][2] for x in s_ms])

                pooled_settle = [v for x in s_ms for v in x["raw_settle_all"]]
                p_set_m = float(np.mean(pooled_settle)) if len(pooled_settle) > 0 else np.nan
                p_set_n = len(pooled_settle)

                lines.append(
                    "  {:14s} | 5-CNN Succ={:5.1f}%+/-{:4.1f} (95%CI [{:5.1f},{:5.1f}], seeds={}) | ValidSeed(n={}) SettleAll={:5.2f}s+/-{:4.2f} (Settle r/p/v={:.2f}/{:.2f}/{:.2f}s; Pooled N={} eps: {:5.2f}s), Rise(r/p/v)={:.2f}/{:.2f}/{:.2f}s, CV={:.2f}+/-{:.2f} || PID: Succ={:5.1f}%, SettleAll={:5.2f}s (r/p/v={:.2f}/{:.2f}/{:.2f}s), Rise(r/p/v)={:.2f}/{:.2f}/{:.2f}s, CV={:.2f}".format(
                        lvl_tag, succ_m, succ_sd, succ_m - succ_hw, succ_m + succ_hw, per_seed_succ,
                        n_valid, set_m, set_sd, s_roll_m, s_pit_m, s_va_m, p_set_n, p_set_m,
                        r_roll_m, r_pit_m, r_va_m, cv_m, cv_sd,
                        pid_m["succ"][3], pid_m["settle_all"], pid_m["settle"][0], pid_m["settle"][1], pid_m["settle"][2],
                        pid_m["rise"][0], pid_m["rise"][1], pid_m["rise"][2], pid_m["cv"]
                    )
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--table-iii-only", action="store_true")
    parser.add_argument("--run-missing", action="store_true")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--num-envs", type=int, default=4)
    args = parser.parse_args()

    os.chdir(EX_DIR)
    if args.run_missing:
        run_missing_5seed_robustness(num_envs=args.num_envs, max_runs=args.max_runs)
        if args.max_runs is not None:
            sys.exit(0)

    out_lines = []
    print_table_iii(out_lines)
    if not args.table_iii_only:
        print_robustness_5seed_tables(out_lines)

    text = "\n".join(out_lines)
    print(text)
    if not args.table_iii_only:
        os.makedirs(os.path.dirname(OUT_SUMMARY), exist_ok=True)
        with open(OUT_SUMMARY, "w") as f:
            f.write(text + "\n")
