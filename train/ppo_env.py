import numpy as np
import gymnasium as gym
from gymnasium import spaces
import os, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from poolenv import PoolEnv
from agent import NewAgent

class PoolToolGymEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self, opponent_mode="heuristic", target_ball="solid"):
        self.env = PoolEnv()
        self.opponent_mode = opponent_mode
        self.target_ball = target_ball
        self.control_player = 'A'
        self.action_low = np.array([0.5, 0.0, 0.0, -0.5, -0.5], dtype=np.float32)
        self.action_high = np.array([8.0, 360.0, 90.0, 0.5, 0.5], dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.obs_dim = 62
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)
        self.opponent = NewAgent()
    def _encode_obs(self, player):
        balls, my_targets, table = self.env.get_observation(player)
        l = float(table.l)
        w = float(table.w)
        cue = np.array(balls['cue'].state.rvw[0], dtype=float)
        feats = [cue[0]/l*2-1, cue[1]/w*2-1]
        ids = [str(i) for i in range(1,16)]
        for bid in ids:
            b = balls[bid]
            pos = np.array(b.state.rvw[0], dtype=float)
            sflag = 1.0 if int(b.state.s) == 4 else 0.0
            feats.extend([pos[0]/l*2-1, pos[1]/w*2-1, sflag])
        for bid in ids:
            feats.append(1.0 if bid in my_targets else 0.0)
        return np.array(feats, dtype=np.float32)
    def _scale_action(self, a):
        a = np.clip(a, -1.0, 1.0).astype(np.float32)
        v = (a + 1.0) / 2.0
        lo = self.action_low
        hi = self.action_high
        return np.array(lo + v*(hi-lo))
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.env.reset(target_ball=self.target_ball)
        return self._encode_obs(self.control_player), {}
    def step(self, action):
        act = self._scale_action(action)
        obs = self.env.get_observation(self.control_player)
        balls, my_targets, table = obs
        a = {'V0': float(act[0]), 'phi': float(act[1]), 'theta': float(act[2]), 'a': float(act[3]), 'b': float(act[4])}
        step_info = self.env.take_shot(a)
        r = 0.0
        if step_info.get('WHITE_BALL_INTO_POCKET'):
            r -= 100.0
        if step_info.get('BLACK_BALL_INTO_POCKET'):
            if len(my_targets) == 1 and my_targets[0] == '8':
                r += 100.0
            else:
                r -= 150.0
        if step_info.get('FOUL_FIRST_HIT'):
            r -= 30.0
        if step_info.get('NO_POCKET_NO_RAIL'):
            r -= 30.0
        if step_info.get('ME_INTO_POCKET'):
            r += 50.0 * len(step_info['ME_INTO_POCKET'])
        if step_info.get('ENEMY_INTO_POCKET'):
            r -= 20.0 * len(step_info['ENEMY_INTO_POCKET'])
        done, info = self.env.get_done()
        if not done:
            while self.env.get_curr_player() != self.control_player:
                opp_obs = self.env.get_observation(self.env.get_curr_player())
                opp_action = self.opponent.decision(*opp_obs)
                opp_step = self.env.take_shot(opp_action)
                if opp_step.get('ME_INTO_POCKET'):
                    r -= 20.0 * len(opp_step['ME_INTO_POCKET'])
                done, info = self.env.get_done()
                if done:
                    break
        term, trunc = False, False
        if done:
            term = True
        return self._encode_obs(self.control_player), float(r), term, trunc, {'winner': info.get('winner') if done else None}
    def set_opponent(self, mode):
        self.opponent_mode = mode
    def set_target_ball(self, tb):
        self.target_ball = tb
