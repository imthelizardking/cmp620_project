import gym
import json
import numpy as np

from stable_baselines.bench import Monitor
from stable_baselines.common.policies import MlpPolicy
from stable_baselines.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines.common import set_global_seeds
from stable_baselines import PPO2
from gym_fixed_wing.fixed_wing import FixedWingAircraft
import tensorflow as tf
import time
import os
import io
from PIL import Image
import shutil
import matplotlib.pyplot as plt
from evaluate_controller import evaluate_model_on_set


def save_model(model, save_folder):
    model.save(os.path.join(save_folder, "model.pkl"))
    model.env.save_running_average(save_folder)
    state_path = os.path.join(save_folder, "resume_state.json")
    with open(state_path, "w") as f:
        json.dump({
            "num_timesteps": int(model.num_timesteps),
            "curriculum_level": float(curriculum_level),
            "curriculum_cooldown": int(curriculum_cooldown),
        }, f, indent=2)


def monitor_training(_locals, _globals):
    global curriculum_level, last_ep_info, info_kw, log_interval, curriculum_cooldown, render_interval, last_render, \
        render_check, model_folder, test_interval, last_test, checkpoint_save_interval, last_save, test_set_path, \
        config_path
    if "ep_info_buf" in _locals:
        ep_info_buf = _locals["ep_info_buf"]
    else:
        ep_info_buf = _locals["self"].ep_info_buf
    if len(ep_info_buf) > 0 and ep_info_buf[-1] != last_ep_info:
        last_ep_info = ep_info_buf[-1]
        now = time.time()

        info = {}
        for ep_info in ep_info_buf:
            for k in ep_info.keys():
                if k in info_kw:
                    info.setdefault(k, {})
                    if isinstance(ep_info[k], dict):
                        for state, v in ep_info[k].items():
                            info[k].setdefault(state, []).append(v)
                    else:
                        info[k].setdefault("all", []).append(ep_info[k])

        if _locals["writer"] is not None:
            if "success" in info:
                summaries = []
                for measure in info_kw:
                    for k, v in info[measure].items():
                        summaries.append(tf.Summary.Value(
                            tag="ep_info/{}_{}".format(measure, k),
                            simple_value=np.nanmean(v)
                        ))
                _locals["writer"].add_summary(tf.Summary(value=summaries), _locals["self"].num_timesteps)

        if curriculum_level < 1:
            if curriculum_cooldown <= 0:
                if np.mean(info["success"]["all"]) > curriculum_level:
                    curriculum_level = min(float(np.mean(info["success"]["all"]) * 2), 1.0)
                    env.env_method("set_curriculum_level", curriculum_level)
                    curriculum_cooldown = 15
            else:
                curriculum_cooldown -= 1

        if now - last_render >= render_interval:
            env.env_method("render", indices=0, mode="plot", show=False, close=True,
                           save_path=os.path.join(model_folder, "render", str(_locals["self"].num_timesteps)))
            last_render = time.time()

        if test_set_path is not None and _locals["self"].num_timesteps - last_test >= test_interval:
            last_test = _locals["self"].num_timesteps
            evaluate_model_on_set(test_set_path, model, config_path=config_path,
                                  num_envs=_locals["self"].env.num_envs,
                                  writer=_locals["writer"], timestep=_locals["self"].num_timesteps)

        if now - render_check["time"] >= 30:
            render_dir = os.path.join(model_folder, "render")
            if os.path.isdir(render_dir):
                for render_file in os.listdir(render_dir):
                    if render_file not in render_check["files"]:
                        render_check["files"].append(render_file)
                        stem = os.path.splitext(render_file)[0]
                        if stem.isdigit() and _locals["writer"] is not None:
                            summary = tf.Summary.Value(
                                tag="render",
                                image=object_to_summary_image(os.path.join(render_dir, render_file))
                            )
                            _locals["writer"].add_summary(tf.Summary(value=[summary]), int(stem))
            render_check["time"] = now

        if now - last_save >= checkpoint_save_interval:
            save_model(_locals["self"], model_folder)
            last_save = now

    return True


def object_to_summary_image(obj):
    buf = io.BytesIO()
    if isinstance(obj, str):
        img = Image.open(obj)
        height, width = img.size
        channels = len(img.getbands())
        img.save(buf, format="PNG")
    else:
        height, width = obj.get_size_inches() * obj.dpi
        channels = 4
        obj.savefig(buf, format="png")
        plt.close(obj)
    buf.seek(0)
    image_string = buf.getvalue()
    buf.close()
    return tf.Summary.Image(height=int(height), width=int(width), colorspace=channels,
                            encoded_image_string=image_string)


def make_env(config_path, rank, seed=0, info_kw=None, sim_config_kw=None):
    def _init():
        env = FixedWingAircraft(config_path, sim_config_kw=sim_config_kw)
        env = Monitor(env, filename=None, allow_early_resets=True, info_keywords=info_kw)
        env.seed(seed + rank)
        return env
    set_global_seeds(seed)
    return _init


if __name__ == "__main__":
    from argparse import ArgumentParser
    curriculum_level = 0.25
    curriculum_cooldown = 25
    render_interval = 600
    last_test = 0
    last_render = time.time()
    checkpoint_save_interval = 180
    last_save = time.time()
    last_ep_info = None
    log_interval = 50
    info_kw = ["success", "control_variation", "end_error", "total_error", "success_time_frac"]

    parser = ArgumentParser()
    parser.add_argument("model_name")
    parser.add_argument("num_envs")
    parser.add_argument("--env-config-path", required=False)
    parser.add_argument("--train-steps", required=False)
    parser.add_argument("--policy", required=False)
    parser.add_argument("--disable-curriculum", dest="disable_curriculum", action="store_true", required=False)
    parser.add_argument("--test-set-path", required=False)
    parser.add_argument("--seed", type=int, default=0, required=False)

    args = parser.parse_args()
    num_cpu = int(args.num_envs)
    test_set_path = args.test_set_path

    if args.policy is None or args.policy == "MLP":
        policy = MlpPolicy
    elif args.policy == "CNN":
        from stable_baselines.common.policies import CnnMlpPolicy
        policy = CnnMlpPolicy
    else:
        raise ValueError("Invalid policy (must be 'MLP' or 'CNN')")

    training_steps = int(args.train_steps) if args.train_steps else int(5e6)
    test_interval = int(training_steps / 5)

    model_folder = os.path.join("models", args.model_name)
    ckpt_path = os.path.join(model_folder, "model.pkl")
    load = os.path.exists(ckpt_path)

    if not load:
        if os.path.exists(model_folder):
            shutil.rmtree(model_folder)
        src_cfg = args.env_config_path if args.env_config_path else "fixed_wing_config.json"
        os.makedirs(os.path.join(model_folder, "render"), exist_ok=True)
        shutil.copy2(src_cfg, os.path.join(model_folder, "fixed_wing_config.json"))
    else:
        os.makedirs(os.path.join(model_folder, "render"), exist_ok=True)
        state_path = os.path.join(model_folder, "resume_state.json")
        if os.path.exists(state_path):
            with open(state_path) as f:
                st = json.load(f)
            curriculum_level = float(st.get("curriculum_level", curriculum_level))
            curriculum_cooldown = int(st.get("curriculum_cooldown", curriculum_cooldown))

    if args.disable_curriculum:
        curriculum_level = 1.0

    render_dir = os.path.join(model_folder, "render")
    render_check = {"files": os.listdir(render_dir) if os.path.isdir(render_dir) else [], "time": time.time()}
    config_path = os.path.join(model_folder, "fixed_wing_config.json")

    seed = int(args.seed)
    resume_offset = 0
    if load:
        tmp_m = PPO2.load(ckpt_path)
        resume_offset = int(getattr(tmp_m, "num_timesteps", 0))
        del tmp_m

    set_global_seeds(seed)
    env = VecNormalize(SubprocVecEnv([
        make_env(config_path, i, seed=seed * 10000 + (resume_offset // 100), info_kw=info_kw)
        for i in range(num_cpu)
    ]))
    env.seed = lambda s=None: None
    if load and os.path.exists(os.path.join(model_folder, "obs_rms.pkl")):
        env.load_running_average(model_folder)

    env.env_method("set_curriculum_level", curriculum_level)
    env.set_attr("training", True)

    if load:
        model = PPO2.load(ckpt_path, env=env, verbose=1, tensorboard_log=os.path.join(model_folder, "tb"))
        remaining_steps = max(0, training_steps - int(model.num_timesteps))
        last_test = int(model.num_timesteps)
        print(f"[RESUME] Loaded {ckpt_path} at step {model.num_timesteps}; curriculum={curriculum_level:.3f}; remaining={remaining_steps}")
        if remaining_steps > 0:
            model.learn(total_timesteps=remaining_steps, log_interval=log_interval,
                        callback=monitor_training, reset_num_timesteps=False)
    else:
        model = PPO2(policy, env, verbose=1, seed=seed, tensorboard_log=os.path.join(model_folder, "tb"))
        model.learn(total_timesteps=training_steps, log_interval=log_interval, callback=monitor_training)

    save_model(model, model_folder)
    env.close()
