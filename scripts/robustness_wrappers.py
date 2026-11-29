import copy
from collections import deque
import gym
import numpy as np


# All non-zero aerodynamic & propulsion force/moment coefficients in PyFly
AERO_PARAM_NAMES = [
    "C_L_0", "C_L_alpha", "C_L_q", "C_L_delta_e",
    "C_D_0", "C_D_alpha1", "C_D_alpha2", "C_D_beta1", "C_D_beta2", "C_D_p", "C_D_delta_e",
    "C_m_0", "C_m_alpha", "C_m_q", "C_m_delta_e", "C_m_fp",
    "C_Y_beta", "C_Y_p", "C_Y_r", "C_Y_delta_a",
    "C_l_beta", "C_l_p", "C_l_r", "C_l_delta_a",
    "C_n_beta", "C_n_p", "C_n_r", "C_n_delta_a",
    "C_prop",
]

# Nominal physical sensor noise standard deviations (1x baseline level):
# Attitude (roll, pitch): 1.0 deg | Airspeed (Va): 0.5 m/s | Body rates (p, q, r): 2.0 deg/s
# Sweep multipliers e.g. [0.5, 1.0, 2.0] correspond to:
#   0.5x -> (0.5 deg, 0.25 m/s, 1.0 deg/s)
#   1.0x -> (1.0 deg, 0.50 m/s, 2.0 deg/s)
#   2.0x -> (2.0 deg, 1.00 m/s, 4.0 deg/s)
BASE_SENSOR_NOISE_STD = {
    "roll": np.radians(1.0),
    "pitch": np.radians(1.0),
    "Va": 0.5,
    "omega_p": np.radians(2.0),
    "omega_q": np.radians(2.0),
    "omega_r": np.radians(2.0),
}


def _wrap_angle_pi(ang):
    dist = (ang + np.pi) % (2.0 * np.pi) - np.pi
    if dist < -np.pi:
        dist += 2.0 * np.pi
    return dist


class RobustnessWrapper(gym.Wrapper):
    """
    Unified, non-invasive Gym wrapper for evaluating fixed-wing controllers under:
      1. Sensor Noise (additive zero-mean Gaussian noise on IMU/airspeed channels, preserving
         5-step observation history consistency and target-error channel coupling).
      2. Actuator Transport Delay (d-step FIFO queue initialized at zero physical actuator trim).
      3. Aerodynamic Coefficient Uncertainty (episode-level uniform multiplicative perturbation
         U(1 - delta, 1 + delta) across PyFly aerodynamic coefficients).

    Crucially, ground-truth simulator states and reward/success metrics inside FixedWingAircraft
    remain completely untouched so all metrics measure true physical flight performance.
    """

    def __init__(self, env, noise_scale=0.0, delay_steps=0, aero_delta=0.0, base_seed=12345):
        super(RobustnessWrapper, self).__init__(env)
        self.noise_scale = float(noise_scale)
        self.delay_steps = int(delay_steps)
        self.aero_delta = float(aero_delta)
        self.base_seed = int(base_seed)

        # Cache nominal PyFly parameters once so perturbations never accumulate across episodes
        self._nominal_params = {
            k: copy.deepcopy(self.env.simulator.params[k])
            for k in AERO_PARAM_NAMES
            if k in self.env.simulator.params
        }

        self._obs_len = int(self.env.cfg["observation"]["length"])
        self._obs_shape_mode = self.env.cfg["observation"]["shape"]
        self._obs_states = self.env.cfg["observation"]["states"]

        # Map channel indices in each 12-element observation slice
        self._state_idx = {}
        self._rel_target_idx = {}
        for idx, st in enumerate(self._obs_states):
            if st["type"] == "state":
                self._state_idx[st["name"]] = idx
            elif st["type"] == "target" and st.get("value") == "relative":
                self._rel_target_idx[st["name"]] = idx

        self._rng = np.random.RandomState(self.base_seed)
        self._noise_history = deque(maxlen=max(self._obs_len, 1))
        self._action_queue = deque()

    @property
    def simulator(self):
        return self.env.simulator

    @property
    def cfg(self):
        return self.env.cfg

    def _zero_physical_action_in_env_space(self):
        phys_zero = np.zeros(len(self.env.cfg["action"]["states"]), dtype=np.float64)
        if self.env.scale_actions:
            return self.env.linear_action_scaling(phys_zero, direction="backward")
        return phys_zero

    def _sample_step_noise_vec(self):
        """Sample a single-timestep additive perturbation vector matching the 12-channel layout."""
        delta_vec = np.zeros(len(self._obs_states), dtype=np.float64)
        if self.noise_scale <= 0.0:
            return delta_vec

        sampled = {}
        for name, base_std in BASE_SENSOR_NOISE_STD.items():
            eps = self._rng.normal(0.0, base_std * self.noise_scale)
            sampled[name] = eps
            if name in self._state_idx:
                delta_vec[self._state_idx[name]] = eps

        # Propagate state measurement noise consistently into onboard tracking error (target - state_meas)
        for t_name, t_idx in self._rel_target_idx.items():
            if t_name in sampled:
                delta_vec[t_idx] = -sampled[t_name]

        return delta_vec

    def _apply_obs_noise(self, raw_obs):
        if self.noise_scale <= 0.0:
            return raw_obs

        obs = np.array(raw_obs, copy=True)
        if self._obs_shape_mode == "vector":
            obs = obs + self._noise_history[-1]
            for t_name in ("roll", "pitch"):
                if t_name in self._rel_target_idx:
                    idx = self._rel_target_idx[t_name]
                    obs[idx] = _wrap_angle_pi(obs[idx])
            return obs

        # Matrix shape: row 0 is most recent step (-1), row k is step -(k+1)
        for row_k in range(obs.shape[0]):
            hist_idx = -1 - row_k
            if abs(hist_idx) <= len(self._noise_history):
                noise_vec = self._noise_history[hist_idx]
            else:
                noise_vec = self._noise_history[0]
            obs[row_k] = obs[row_k] + noise_vec
            for t_name in ("roll", "pitch"):
                if t_name in self._rel_target_idx:
                    idx = self._rel_target_idx[t_name]
                    obs[row_k, idx] = _wrap_angle_pi(obs[row_k, idx])
        return obs

    def _apply_aero_perturbation(self):
        # Always restore exact nominal parameters first
        for k, v in self._nominal_params.items():
            self.env.simulator.params[k] = v

        if self.aero_delta > 0.0:
            for k, v in self._nominal_params.items():
                if v != 0:
                    mult = self._rng.uniform(1.0 - self.aero_delta, 1.0 + self.aero_delta)
                    self.env.simulator.params[k] = v * mult

    def reset(self, scenario_id=None, **kwargs):
        # Deterministic per-scenario seeding guarantees paired perturbations across all controllers
        if scenario_id is not None:
            self._rng = np.random.RandomState(self.base_seed + int(scenario_id) * 9973)

        raw_obs = self.env.reset(**kwargs)

        # Apply episode-level aerodynamic uncertainty after simulator.reset()
        self._apply_aero_perturbation()

        # Initialize FIFO action delay queue with physical zero-trim actions
        self._action_queue.clear()
        if self.delay_steps > 0:
            init_act = self._zero_physical_action_in_env_space()
            for _ in range(self.delay_steps):
                self._action_queue.append(np.array(init_act, copy=True))

        # Initialize sensor noise history for reset step
        self._noise_history.clear()
        first_noise = self._sample_step_noise_vec()
        for _ in range(max(self._obs_len, 1)):
            self._noise_history.append(np.array(first_noise, copy=True))

        return self._apply_obs_noise(raw_obs)

    def step(self, action):
        if self.delay_steps > 0:
            self._action_queue.append(np.array(action, copy=True))
            applied_action = self._action_queue.popleft()
        else:
            applied_action = action

        raw_obs, rew, done, info = self.env.step(applied_action)

        if self.noise_scale > 0.0:
            self._noise_history.append(self._sample_step_noise_vec())
            noisy_obs = self._apply_obs_noise(raw_obs)
        else:
            noisy_obs = raw_obs

        return noisy_obs, rew, done, info
