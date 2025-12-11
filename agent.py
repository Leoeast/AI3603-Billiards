"""
agent.py - Agent 决策模块

定义 Agent 基类和具体实现：
- Agent: 基类，定义决策接口
- BasicAgent: 基于贝叶斯优化的参考实现
- NewAgent: 学生自定义实现模板
- analyze_shot_for_reward: 击球结果评分函数
"""

import math
import pooltool as pt
import numpy as np
from pooltool.objects import PocketTableSpecs, Table, TableType
import copy
import os
from datetime import datetime
import random
# from poolagent.pool import Pool as CuetipEnv, State as CuetipState
# from poolagent import FunctionAgent

from bayes_opt import BayesianOptimization, SequentialDomainReductionTransformer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


def analyze_shot_for_reward(shot: pt.System, last_state: dict, player_targets: list):
    """
    分析击球结果并计算奖励分数
    
    参数：
        shot: 已完成物理模拟的 System 对象
        last_state: 击球前的球状态，{ball_id: Ball}
        player_targets: 当前玩家目标球ID，['1', '2', ...]
    
    返回：
        float: 奖励分数
            +50/球（己方进球）, +100（合法黑8）, +10（合法无进球）
            -100（白球进袋）, -150（非法黑8）, -30（首球/碰库犯规）
    """
    
    # 1. 基本分析
    new_pocketed = [bid for bid, b in shot.balls.items() if b.state.s == 4 and last_state[bid].state.s != 4]
    
    own_pocketed = [bid for bid in new_pocketed if bid in player_targets]
    enemy_pocketed = [bid for bid in new_pocketed if bid not in player_targets and bid not in ["cue", "8"]]
    
    cue_pocketed = "cue" in new_pocketed
    eight_pocketed = "8" in new_pocketed

    # 2. 分析首球碰撞
    first_contact_ball_id = None
    foul_first_hit = False
    
    for e in shot.events:
        et = str(e.event_type).lower()
        ids = list(e.ids) if hasattr(e, 'ids') else []
        if ('cushion' not in et) and ('pocket' not in et) and ('cue' in ids):
            other_ids = [i for i in ids if i != 'cue']
            if other_ids:
                first_contact_ball_id = other_ids[0]
                break
    
    if first_contact_ball_id is None:
        if len(last_state) > 2:  # 只有白球和8号球时不算犯规
             foul_first_hit = True
    else:
        remaining_own_before = [bid for bid in player_targets if last_state[bid].state.s != 4]
        opponent_plus_eight = [bid for bid in last_state.keys() if bid not in player_targets and bid not in ['cue']]
        if ('8' not in opponent_plus_eight):
            opponent_plus_eight.append('8')
            
        if len(remaining_own_before) > 0:
            if first_contact_ball_id in opponent_plus_eight:
                foul_first_hit = True
        else:
            if first_contact_ball_id != '8':
                foul_first_hit = True

    
    # 3. 分析碰库
    cue_hit_cushion = False
    target_hit_cushion = False
    foul_no_rail = False
    
    for e in shot.events:
        et = str(e.event_type).lower()
        ids = list(e.ids) if hasattr(e, 'ids') else []
        if 'cushion' in et:
            if 'cue' in ids:
                cue_hit_cushion = True
            if first_contact_ball_id is not None and first_contact_ball_id in ids:
                target_hit_cushion = True

    if len(new_pocketed) == 0 and first_contact_ball_id is not None and (not cue_hit_cushion) and (not target_hit_cushion):
        foul_no_rail = True
        
    # 计算奖励分数
    score = 0
    
    if cue_pocketed and eight_pocketed:
        score -= 150
    elif cue_pocketed:
        score -= 100
    elif eight_pocketed:
        is_targeting_eight_ball_legally = (len(player_targets) == 1 and player_targets[0] == "8")
        score += 100 if is_targeting_eight_ball_legally else -150
            
    if foul_first_hit:
        score -= 30
    if foul_no_rail:
        score -= 30
        
    score += len(own_pocketed) * 50
    score -= len(enemy_pocketed) * 20
    
    if score == 0 and not cue_pocketed and not eight_pocketed and not foul_first_hit and not foul_no_rail:
        score = 10
        
    return score

class Agent():
    """Agent 基类"""
    def __init__(self):
        pass
    
    def decision(self, *args, **kwargs):
        """决策方法（子类需实现）
        
        返回：dict, 包含 'V0', 'phi', 'theta', 'a', 'b'
        """
        pass
    
    def _random_action(self,):
        """生成随机击球动作
        
        返回：dict
            V0: [0.5, 8.0] m/s
            phi: [0, 360] 度
            theta: [0, 90] 度
            a, b: [-0.5, 0.5] 球半径比例
        """
        action = {
            'V0': round(random.uniform(0.5, 8.0), 2),   # 初速度 0.5~8.0 m/s
            'phi': round(random.uniform(0, 360), 2),    # 水平角度 (0°~360°)
            'theta': round(random.uniform(0, 90), 2),   # 垂直角度
            'a': round(random.uniform(-0.5, 0.5), 3),   # 杆头横向偏移（单位：球半径比例）
            'b': round(random.uniform(-0.5, 0.5), 3)    # 杆头纵向偏移
        }
        return action

    def update(self, obs=None, action=None, step_info=None):
        return None



class BasicAgent(Agent):
    """基于贝叶斯优化的智能 Agent"""
    
    def __init__(self, target_balls=None):
        """初始化 Agent
        
        参数：
            target_balls: 保留参数，暂未使用
        """
        super().__init__()
        
        # 搜索空间
        self.pbounds = {
            'V0': (0.5, 8.0),
            'phi': (0, 360),
            'theta': (0, 90), 
            'a': (-0.5, 0.5),
            'b': (-0.5, 0.5)
        }
        
        # 优化参数
        self.INITIAL_SEARCH = 20
        self.OPT_SEARCH = 10
        self.ALPHA = 1e-2
        
        # 模拟噪声（可调整以改变训练难度）
        self.noise_std = {
            'V0': 0.1,
            'phi': 0.1,
            'theta': 0.1,
            'a': 0.003,
            'b': 0.003
        }
        self.enable_noise = False
        
        print("BasicAgent (Smart, pooltool-native) 已初始化。")

    
    def _create_optimizer(self, reward_function, seed):
        """创建贝叶斯优化器
        
        参数：
            reward_function: 目标函数，(V0, phi, theta, a, b) -> score
            seed: 随机种子
        
        返回：
            BayesianOptimization对象
        """
        gpr = GaussianProcessRegressor(
            kernel=Matern(nu=2.5),
            alpha=self.ALPHA,
            n_restarts_optimizer=10,
            random_state=seed
        )
        
        bounds_transformer = SequentialDomainReductionTransformer(
            gamma_osc=0.8,
            gamma_pan=1.0
        )
        
        optimizer = BayesianOptimization(
            f=reward_function,
            pbounds=self.pbounds,
            random_state=seed,
            verbose=0,
            bounds_transformer=bounds_transformer
        )
        optimizer._gp = gpr
        
        return optimizer


    def decision(self, balls=None, my_targets=None, table=None):
        """使用贝叶斯优化搜索最佳击球参数
        
        参数：
            balls: 球状态字典，{ball_id: Ball}
            my_targets: 目标球ID列表，['1', '2', ...]
            table: 球桌对象
        
        返回：
            dict: 击球动作 {'V0', 'phi', 'theta', 'a', 'b'}
                失败时返回随机动作
        """
        if balls is None:
            print(f"[BasicAgent] Agent decision函数未收到balls关键信息，使用随机动作。")
            return self._random_action()
        try:
            
            # 保存一个击球前的状态快照，用于对比
            last_state_snapshot = {bid: copy.deepcopy(ball) for bid, ball in balls.items()}

            remaining_own = [bid for bid in my_targets if balls[bid].state.s != 4]
            if len(remaining_own) == 0:
                my_targets = ["8"]
                print("[BasicAgent] 我的目标球已全部清空，自动切换目标为：8号球")

            # 1.动态创建“奖励函数” (Wrapper)
            # 贝叶斯优化器会调用此函数，并传入参数
            def reward_fn_wrapper(V0, phi, theta, a, b):
                # 创建一个用于模拟的沙盒系统
                sim_balls = {bid: copy.deepcopy(ball) for bid, ball in balls.items()}
                sim_table = copy.deepcopy(table)
                cue = pt.Cue(cue_ball_id="cue")

                shot = pt.System(table=sim_table, balls=sim_balls, cue=cue)
                
                try:
                    if self.enable_noise:
                        V0_noisy = V0 + np.random.normal(0, self.noise_std['V0'])
                        phi_noisy = phi + np.random.normal(0, self.noise_std['phi'])
                        theta_noisy = theta + np.random.normal(0, self.noise_std['theta'])
                        a_noisy = a + np.random.normal(0, self.noise_std['a'])
                        b_noisy = b + np.random.normal(0, self.noise_std['b'])
                        
                        V0_noisy = np.clip(V0_noisy, 0.5, 8.0)
                        phi_noisy = phi_noisy % 360
                        theta_noisy = np.clip(theta_noisy, 0, 90)
                        a_noisy = np.clip(a_noisy, -0.5, 0.5)
                        b_noisy = np.clip(b_noisy, -0.5, 0.5)
                        
                        shot.cue.set_state(V0=V0_noisy, phi=phi_noisy, theta=theta_noisy, a=a_noisy, b=b_noisy)
                    else:
                        shot.cue.set_state(V0=V0, phi=phi, theta=theta, a=a, b=b)
                    
                    # 关键：使用 pooltool 物理引擎 (世界A)
                    pt.simulate(shot, inplace=True)
                except Exception as e:
                    # 模拟失败，给予极大惩罚
                    return -500
                
                # 使用我们的“裁判”来打分
                score = analyze_shot_for_reward(
                    shot=shot,
                    last_state=last_state_snapshot,
                    player_targets=my_targets
                )


                return score

            print(f"[BasicAgent] 正在为 Player (targets: {my_targets}) 搜索最佳击球...")
            
            seed = np.random.randint(1e6)
            optimizer = self._create_optimizer(reward_fn_wrapper, seed)
            optimizer.maximize(
                init_points=self.INITIAL_SEARCH,
                n_iter=self.OPT_SEARCH
            )
            
            best_result = optimizer.max
            best_params = best_result['params']
            best_score = best_result['target']

            if best_score < 10:
                print(f"[BasicAgent] 未找到好的方案 (最高分: {best_score:.2f})。使用随机动作。")
                return self._random_action()
            action = {
                'V0': float(best_params['V0']),
                'phi': float(best_params['phi']),
                'theta': float(best_params['theta']),
                'a': float(best_params['a']),
                'b': float(best_params['b']),
            }

            print(f"[BasicAgent] 决策 (得分: {best_score:.2f}): "
                  f"V0={action['V0']:.2f}, phi={action['phi']:.2f}, "
                  f"θ={action['theta']:.2f}, a={action['a']:.3f}, b={action['b']:.3f}")
            return action

        except Exception as e:
            print(f"[BasicAgent] 决策时发生严重错误，使用随机动作。原因: {e}")
            import traceback
            traceback.print_exc()
            return self._random_action()

class NewAgent(Agent):
    """自定义 Agent 模板（待学生实现）"""
    
    def __init__(self):
        super().__init__()
        self.cem_samples = 60
        self.cem_elite_frac = 0.2
        self.cem_iters = 4
        self.min_std = np.array([0.2, 5.0, 2.0, 0.01, 0.01])
        self.v_ct_coef = 1.2
        self.v_op_coef = 0.6
        self.pocket_bias = {}
        self.lr = 0.1
        self.decay = 0.98
        self.last_ctx = None
    
    def decision(self, balls=None, my_targets=None, table=None):
        """决策方法
        
        参数：
            observation: (balls, my_targets, table)
        
        返回：
            dict: {'V0', 'phi', 'theta', 'a', 'b'}
        """
        if balls is None or my_targets is None or table is None:
            return self._random_action()

        last_state_snapshot = {bid: copy.deepcopy(ball) for bid, ball in balls.items()}

        remaining_own = [bid for bid in my_targets if balls[bid].state.s != 4]
        if len(remaining_own) == 0:
            my_targets = ["8"]

        cue_pos = np.array(balls['cue'].state.rvw[0])

        def seg_dist_point(p, a, b):
            p = np.array(p[:2]); a = np.array(a[:2]); b = np.array(b[:2])
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
            proj = a + t * ab
            return float(np.linalg.norm(p - proj))

        def is_blocked(a, b, exclude_ids):
            for other_id, other_ball in balls.items():
                if other_id in exclude_ids:
                    continue
                if other_ball.state.s == 4:
                    continue
                if seg_dist_point(other_ball.state.rvw[0], a, b) < 0.06:
                    return True
            return False

        target_ball_id = None
        target_ball_pos = None
        chosen_pocket_center = None
        best_target_score = -1e9

        pockets = list(table.pockets.values())
        xs = [float(p.center[0]) for p in pockets]
        ys = [float(p.center[1]) for p in pockets]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        def reflect_pk(pk, axis, val):
            r = np.array(pk, dtype=float)
            if axis == 'x':
                r[0] = 2.0 * val - r[0]
            else:
                r[1] = 2.0 * val - r[1]
            return r
        for bid in my_targets:
            if balls[bid].state.s == 4:
                continue
            obj_pos = np.array(balls[bid].state.rvw[0])
            if is_blocked(cue_pos, obj_pos, exclude_ids={bid, 'cue'}):
                continue
            for pocket in pockets:
                pk = np.array(pocket.center)
                if not is_blocked(obj_pos, pk, exclude_ids={bid, 'cue'}):
                    v_co = obj_pos[:2] - cue_pos[:2]
                    v_op = pk[:2] - obj_pos[:2]
                    cos_ang = 0.0
                    if np.linalg.norm(v_co) > 1e-6 and np.linalg.norm(v_op) > 1e-6:
                        cos_ang = float(np.dot(v_co, v_op) / (np.linalg.norm(v_co) * np.linalg.norm(v_op)))
                    score = 2.0 * cos_ang - 0.2 * np.linalg.norm(v_co) - 0.3 * np.linalg.norm(v_op)
                    if score > best_target_score:
                        best_target_score = score
                        target_ball_id = bid
                        target_ball_pos = obj_pos
                        chosen_pocket_center = pk
                for axis, val in [('x', min_x), ('x', max_x), ('y', min_y), ('y', max_y)]:
                    rpk = reflect_pk(pk, axis, val)
                    if is_blocked(obj_pos, rpk, exclude_ids={bid, 'cue'}):
                        continue
                    v_co = obj_pos[:2] - cue_pos[:2]
                    v_op = rpk[:2] - obj_pos[:2]
                    cos_ang = 0.0
                    if np.linalg.norm(v_co) > 1e-6 and np.linalg.norm(v_op) > 1e-6:
                        cos_ang = float(np.dot(v_co, v_op) / (np.linalg.norm(v_co) * np.linalg.norm(v_op)))
                    score = 1.5 * cos_ang - 0.25 * np.linalg.norm(v_co) - 0.35 * np.linalg.norm(v_op)
                    if score > best_target_score:
                        best_target_score = score
                        target_ball_id = bid
                        target_ball_pos = obj_pos
                        chosen_pocket_center = rpk

        if target_ball_id is None:
            return self._random_action()

        dx = target_ball_pos[0] - cue_pos[0]
        dy = target_ball_pos[1] - cue_pos[1]
        phi0 = (math.degrees(math.atan2(dy, dx)) + 360.0) % 360.0
        dist_ct = max(1e-3, np.linalg.norm(target_ball_pos[:2] - cue_pos[:2]))
        dist_op = 0.0
        if chosen_pocket_center is not None:
            dist_op = float(np.linalg.norm(chosen_pocket_center[:2] - target_ball_pos[:2]))
        V0_0 = float(np.clip(2.0 + self.v_ct_coef * dist_ct + self.v_op_coef * dist_op, 0.5, 8.0))
        theta0 = 0.0
        a0 = 0.0
        b0 = 0.0
        if chosen_pocket_center is not None:
            key = (round(float(chosen_pocket_center[0]), 3), round(float(chosen_pocket_center[1]), 3))
            bias = self.pocket_bias.get(key, {'phi': 0.0, 'a': 0.0, 'b': 0.0})
            phi0 = (phi0 + float(bias['phi'])) % 360.0
            a0 = float(bias['a'])
            b0 = float(bias['b'])

        mean = np.array([V0_0, phi0, theta0, a0, b0], dtype=float)
        std = np.array([1.5, 25.0, 8.0, 0.06, 0.06], dtype=float)

        def clip_params(x):
            x = np.array(x, dtype=float)
            x[0] = np.clip(x[0], 0.5, 8.0)
            x[1] = x[1] % 360.0
            x[2] = np.clip(x[2], 0.0, 90.0)
            x[3] = np.clip(x[3], -0.5, 0.5)
            x[4] = np.clip(x[4], -0.5, 0.5)
            return x

        def evaluate_params(params):
            sim_balls = {bid: copy.deepcopy(ball) for bid, ball in balls.items()}
            sim_table = copy.deepcopy(table)
            cue = pt.Cue(cue_ball_id="cue")
            shot = pt.System(table=sim_table, balls=sim_balls, cue=cue)
            try:
                cue.set_state(V0=float(params[0]), phi=float(params[1]), theta=float(params[2]), a=float(params[3]), b=float(params[4]))
                pt.simulate(shot, inplace=True)
            except Exception:
                return -500.0, None
            score = analyze_shot_for_reward(shot=shot, last_state=last_state_snapshot, player_targets=my_targets)
            return float(score), params

        best_score = -1e9
        best_params = mean.copy()

        for _ in range(self.cem_iters):
            samples = np.random.randn(self.cem_samples, 5) * std + mean
            samples = np.array([clip_params(s) for s in samples])
            scores = []
            for s in samples:
                sc, _ = evaluate_params(s)
                scores.append(sc)
                if sc > best_score:
                    best_score = sc
                    best_params = s
            scores = np.array(scores)
            elite_count = max(1, int(self.cem_elite_frac * self.cem_samples))
            elite_idx = np.argsort(scores)[-elite_count:]
            elite = samples[elite_idx]
            mean = elite.mean(axis=0)
            std = elite.std(axis=0)
            std = np.maximum(std, self.min_std)
            mean = clip_params(mean)

        self.last_ctx = {
            'pocket_key': (round(float(chosen_pocket_center[0]), 3), round(float(chosen_pocket_center[1]), 3)) if chosen_pocket_center is not None else None,
            'seed': {'V0': float(V0_0), 'phi': float(phi0), 'theta': float(theta0), 'a': float(a0), 'b': float(b0)},
            'dist_ct': float(dist_ct),
            'dist_op': float(dist_op)
        }

        if best_score < 10:
            return self._random_action()

        return {
            'V0': float(best_params[0]),
            'phi': float(best_params[1]),
            'theta': float(best_params[2]),
            'a': float(best_params[3]),
            'b': float(best_params[4]),
        }

    def update(self, obs=None, action=None, step_info=None):
        if self.last_ctx is None or action is None or step_info is None:
            return None
        key = self.last_ctx['pocket_key']
        seed = self.last_ctx['seed']
        good = bool(step_info.get('ME_INTO_POCKET')) and not bool(step_info.get('WHITE_BALL_INTO_POCKET')) and not bool(step_info.get('FOUL_FIRST_HIT')) and not bool(step_info.get('NO_POCKET_NO_RAIL'))
        sign = 1.0 if good else -1.0
        self.v_ct_coef = float(np.clip(self.v_ct_coef * (1.0 + 0.02 * sign), 0.3, 2.5))
        self.v_op_coef = float(np.clip(self.v_op_coef * (1.0 + 0.02 * sign), 0.2, 2.0))
        dphi = float(action['phi']) - float(seed['phi'])
        while dphi > 180.0:
            dphi -= 360.0
        while dphi < -180.0:
            dphi += 360.0
        da = float(action['a']) - float(seed['a'])
        db = float(action['b']) - float(seed['b'])
        old = self.pocket_bias.get(key, {'phi': 0.0, 'a': 0.0, 'b': 0.0})
        new_phi = float(self.decay * old['phi'] + self.lr * dphi)
        new_a = float(self.decay * old['a'] + self.lr * da)
        new_b = float(self.decay * old['b'] + self.lr * db)
        self.pocket_bias[key] = {
            'phi': np.clip(new_phi, -15.0, 15.0),
            'a': np.clip(new_a, -0.2, 0.2),
            'b': np.clip(new_b, -0.2, 0.2)
        }
        self.last_ctx = None
        return None

class PPOAgentAdapter(Agent):
    def __init__(self, model_path=None):
        super().__init__()
        self.model = None
        self.model_path = model_path
        self.action_low = np.array([0.5, 0.0, 0.0, -0.5, -0.5], dtype=np.float32)
        self.action_high = np.array([8.0, 360.0, 90.0, 0.5, 0.5], dtype=np.float32)
        try:
            from stable_baselines3 import PPO
            if model_path is not None:
                self.model = PPO.load(model_path, device='cpu')
        except Exception:
            self.model = None
    def _encode_obs(self, balls=None, my_targets=None, table=None):
        if balls is None or my_targets is None or table is None:
            return None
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
        pockets = list(table.pockets.values())
        def seg_dist_point(p, a, b):
            p = np.array(p[:2]); a = np.array(a[:2]); b = np.array(b[:2])
            ab = b - a
            t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0.0, 1.0)
            proj = a + t * ab
            return float(np.linalg.norm(p - proj))
        def is_blocked(a, b, exclude):
            for oid, ob in balls.items():
                if oid in exclude:
                    continue
                if int(ob.state.s) == 4:
                    continue
                if seg_dist_point(ob.state.rvw[0], a, b) < 0.06:
                    return True
            return False
        cuep = np.array(balls['cue'].state.rvw[0])
        feas = []
        for bid in ids:
            if bid not in my_targets or int(balls[bid].state.s) == 4:
                feas.append(0.0)
                continue
            obj = np.array(balls[bid].state.rvw[0])
            if is_blocked(cuep, obj, {bid,'cue'}):
                feas.append(-1.0)
                continue
            best = -1e9
            for pk in pockets:
                pkc = np.array(pk.center)
                if is_blocked(obj, pkc, {bid,'cue'}):
                    continue
                vco = obj[:2] - cuep[:2]
                vop = pkc[:2] - obj[:2]
                cosv = 0.0
                if np.linalg.norm(vco) > 1e-6 and np.linalg.norm(vop) > 1e-6:
                    cosv = float(np.dot(vco, vop) / (np.linalg.norm(vco) * np.linalg.norm(vop)))
                sc = 2.0 * cosv - 0.2 * np.linalg.norm(vco) - 0.3 * np.linalg.norm(vop)
                if sc > best:
                    best = sc
            if best == -1e9:
                feas.append(-1.0)
            else:
                feas.append(float(np.clip(best / 10.0, -1.0, 1.0)))
        feats.extend(list(np.array(feas, dtype=np.float32)))
        return np.array(feats, dtype=np.float32)
    def _scale_action(self, a):
        a = np.array(a, dtype=np.float32)
        a = np.clip(a, -1.0, 1.0)
        v = (a + 1.0) / 2.0
        lo = self.action_low
        hi = self.action_high
        return np.array(lo + v*(hi-lo))
    def decision(self, balls=None, my_targets=None, table=None):
        if self.model is None:
            return NewAgent().decision(balls, my_targets, table)
        obs = self._encode_obs(balls, my_targets, table)
        if obs is None:
            return self._random_action()
        try:
            action, _ = self.model.predict(obs, deterministic=True)
            act = self._scale_action(action)
            return {
                'V0': float(act[0]),
                'phi': float(act[1]),
                'theta': float(act[2]),
                'a': float(act[3]),
                'b': float(act[4])
            }
        except Exception:
            return self._random_action()
