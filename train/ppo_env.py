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
        self.shots_A = 0
        self.shots_total = 0
        self.action_low = np.array([0.5, 0.0, 0.0, -0.5, -0.5], dtype=np.float32)
        self.action_high = np.array([8.0, 360.0, 90.0, 0.5, 0.5], dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(77,), dtype=np.float32)
        self.opponent = NewAgent()
    def _seg_dist_point(self, p, a, b):
        p = np.array(p[:2]); a = np.array(a[:2]); b = np.array(b[:2])
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
        proj = a + t * ab
        return float(np.linalg.norm(p - proj))
    def _is_blocked(self, balls, a, b, exclude_ids):
        for oid, ob in balls.items():
            if oid in exclude_ids:
                continue
            if int(ob.state.s) == 4:
                continue
            if self._seg_dist_point(ob.state.rvw[0], a, b) < 0.06:
                return True
        return False
    def _best_feasibility(self, balls, my_targets, table):
        cue = np.array(balls['cue'].state.rvw[0])
        pockets = list(table.pockets.values())
        scores = []
        ids = [str(i) for i in range(1,16)]
        for bid in ids:
            if bid not in my_targets or int(balls[bid].state.s) == 4:
                scores.append(0.0)
                continue
            obj = np.array(balls[bid].state.rvw[0])
            if self._is_blocked(balls, cue, obj, {bid,'cue'}):
                scores.append(-1.0)
                continue
            best = -1e9
            for pk in pockets:
                pkc = np.array(pk.center)
                if self._is_blocked(balls, obj, pkc, {bid,'cue'}):
                    continue
                vco = obj[:2] - cue[:2]
                vop = pkc[:2] - obj[:2]
                cosv = 0.0
                if np.linalg.norm(vco) > 1e-6 and np.linalg.norm(vop) > 1e-6:
                    cosv = float(np.dot(vco, vop) / (np.linalg.norm(vco) * np.linalg.norm(vop)))
                sc = 2.0 * cosv - 0.2 * np.linalg.norm(vco) - 0.3 * np.linalg.norm(vop)
                if sc > best:
                    best = sc
            if best == -1e9:
                scores.append(-1.0)
            else:
                scores.append(float(np.clip(best / 10.0, -1.0, 1.0)))
        return np.array(scores, dtype=np.float32)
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
        feas = self._best_feasibility(balls, my_targets, table)
        feats.extend(list(feas))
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
        self.shots_A += 1
        self.shots_total += 1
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
                self.shots_total += 1
                if opp_step.get('ME_INTO_POCKET'):
                    r -= 20.0 * len(opp_step['ME_INTO_POCKET'])
                done, info = self.env.get_done()
                if done:
                    break
        if not done and self.env.get_curr_player() == self.control_player:
            balls2, my_targets2, table2 = self.env.get_observation(self.control_player)
            feas2 = self._best_feasibility(balls2, my_targets2, table2)
            best_next = float(np.max(feas2))
            r += 20.0 * best_next
        term, trunc = False, False
        if done:
            term = True
        return self._encode_obs(self.control_player), float(r), term, trunc, {'winner': info.get('winner') if done else None}
    def set_opponent(self, mode):
        self.opponent_mode = mode
    def set_target_ball(self, tb):
        self.target_ball = tb
