import os
import argparse
from ppo_env import PoolToolGymEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=20000)
    parser.add_argument('--save', type=str, default=os.path.join('train', 'models', 'ppo_newagent'))
    parser.add_argument('--target', type=str, default='solid')
    parser.add_argument('--log_every', type=int, default=100)
    args = parser.parse_args()
    env = PoolToolGymEnv(opponent_mode='heuristic', target_ball=args.target)
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback
        class ShotCounterCallback(BaseCallback):
            def __init__(self, log_every=100):
                super().__init__()
                self.log_every = int(log_every)
            def _on_step(self):
                if self.log_every > 0 and (self.n_calls % self.log_every == 0):
                    vec = self.model.get_env()
                    a = vec.get_attr('shots_A')[0]
                    t = vec.get_attr('shots_total')[0]
                    print({'timesteps': self.num_timesteps, 'shots_A': a, 'shots_total': t})
                return True
        model = PPO(
            'MlpPolicy',
            env,
            verbose=1,
            gamma=0.995,
            n_steps=4096,
            batch_size=256,
            learning_rate=3e-4,
            policy_kwargs=dict(net_arch=[256, 256]),
            device='cpu'
        )
        model.learn(total_timesteps=args.timesteps, callback=ShotCounterCallback(args.log_every))
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        model.save(args.save)
        vec = model.get_env()
        a = vec.get_attr('shots_A')[0]
        t = vec.get_attr('shots_total')[0]
        print({'final_timesteps': args.timesteps, 'shots_A': a, 'shots_total': t, 'save': args.save})
    except Exception as e:
        print(e)

if __name__ == '__main__':
    main()
