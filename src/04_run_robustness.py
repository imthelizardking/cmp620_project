import os
import sys
import argparse
import json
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

ROBUST_DIR = "project_results/robustness"

SWEEP_CONFIGS = {
    "noise": {
        "param": "noise_scale",
        "levels": [0.0, 0.5, 1.0, 2.0],
        "label_fn": lambda x: f"noise_{x:.1f}x",
    },
    "delay": {
        "param": "delay_steps",
        "levels": [0, 2, 5, 10],
        "label_fn": lambda x: f"delay_{int(x)}steps",
    },
    "aero": {
        "param": "aero_delta",
        "levels": [0.0, 0.10, 0.20, 0.30],
        "label_fn": lambda x: f"aero_{int(round(x*100))}pct",
    },
}


def make_robust_env(config_path, rank, seed=0, config_kw=None, sim_config_kw=None,
                    noise_scale=0.0, delay_steps=0, aero_delta=0.0, base_seed=12345):
    def _init():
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


def evaluate_perturbed(set_path, model, config_path, norm_data_path=None, num_envs=4,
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
        make_robust_env(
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


def summarize_file(npy_path):
    r = np.load(npy_path, allow_pickle=True).item()
    s_all = r["success"]["all"]
    succ_pct = float(np.mean(s_all) * 100.0)
    cv = float(np.nanmean([v if s_all[i] else np.nan for i, v in enumerate(r["control_variation"]["all"])]))
    settle_all = float(np.nanmean([v if s_all[i] else np.nan for i, v in enumerate(r["settling_time"]["all"])]) * 0.01)
    return succ_pct, settle_all, cv


def discover_controllers(include_pretrained=True):
    ctrls = [("pid", None)]
    if include_pretrained and os.path.exists("models/cnn_controller/model.pkl"):
        ctrls.append(("cnn_pretrained", "models/cnn_controller/model.pkl"))
    for s in range(5):
        marker = f"models/cnn_seed_{s}/COMPLETED"
        mpath = f"models/cnn_seed_{s}/model.pkl"
        rstate = f"models/cnn_seed_{s}/resume_state.json"
        curr_lvl = json.load(open(rstate)).get("curriculum_level", 0.0) if os.path.exists(rstate) else 0.0
        if os.path.exists(marker) and os.path.exists(mpath) and curr_lvl >= 0.9:
            ctrls.append((f"cnn_seed_{s}", mpath))
    return ctrls


def main():
    parser = argparse.ArgumentParser(description="Run robustness sweeps (noise, delay, aero) across PID & CNN seeds.")
    parser.add_argument("--sweep", choices=["noise", "delay", "aero", "all"], default="all")
    parser.add_argument("--turbulence", nargs="+", default=["none", "moderate"], choices=["none", "light", "moderate", "severe"])
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()

    os.makedirs(ROBUST_DIR, exist_ok=True)
    sweeps = ["noise", "delay", "aero"] if args.sweep == "all" else [args.sweep]
    controllers = discover_controllers()

    for sweep_name in sweeps:
        scfg = SWEEP_CONFIGS[sweep_name]
        param_name = scfg["param"]
        for turb in args.turbulence:
            test_set = f"test_sets/test_set_wind_{turb}_step20-20-3.npy"
            print(f"\n================ SWEEP: {sweep_name.upper()} | TURB: {turb.upper()} ================")
            for level in scfg["levels"]:
                lvl_tag = scfg["label_fn"](level)
                for ctrl_name, model_path in controllers:
                    out_file = os.path.join(ROBUST_DIR, f"{sweep_name}_{lvl_tag}_{turb}_{ctrl_name}.npy")
                    if not args.summary_only and (args.force or not os.path.exists(out_file)):
                        print(f"[RUN] {ctrl_name:<15} | {lvl_tag:<14} | turb={turb}")
                        kw = {"noise_scale": 0.0, "delay_steps": 0, "aero_delta": 0.0}
                        kw[param_name] = level
                        if ctrl_name == "pid":
                            model = [PIDController() for _ in range(args.num_envs)]
                            res = evaluate_perturbed(
                                test_set, model, "fixed_wing_config.json",
                                num_envs=args.num_envs, turbulence_intensity=turb, use_pid=True, **kw
                            )
                        else:
                            tf.compat.v1.reset_default_graph()
                            tf_model = PPO2.load(load_path=model_path)
                            cfg_p = os.path.join(os.path.dirname(model_path), "fixed_wing_config.json")
                            norm_p = os.path.dirname(model_path)
                            res = evaluate_perturbed(
                                test_set, tf_model, cfg_p, norm_data_path=norm_p,
                                num_envs=args.num_envs, turbulence_intensity=turb, use_pid=False, **kw
                            )
                            if getattr(tf_model, "sess", None) is not None:
                                tf_model.sess.close()
                        np.save(out_file, res)

                    if os.path.exists(out_file):
                        succ, settle, cv = summarize_file(out_file)
                        print(f"  -> {ctrl_name:<15} | {lvl_tag:<14} | Succ={succ:5.1f}% | Settle={settle:5.2f}s | CV={cv:.3f}")


if __name__ == "__main__":
    main()
