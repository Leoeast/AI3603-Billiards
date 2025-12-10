import os
import argparse
from ppo_env import PoolToolGymEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timesteps', type=int, default=20000)
    parser.add_argument('--save', type=str, default=os.path.join('train', 'models', 'ppo_newagent'))
    parser.add_argument('--target', type=str, default='solid')
    args = parser.parse_args()
    env = PoolToolGymEnv(opponent_mode='heuristic', target_ball=args.target)
    try:
        from stable_baselines3 import PPO
        model = PPO('MlpPolicy', env, verbose=1)
        model.learn(total_timesteps=args.timesteps)
        os.makedirs(os.path.dirname(args.save), exist_ok=True)
        model.save(args.save)
    except Exception as e:
        print(e)

if __name__ == '__main__':
    main()
