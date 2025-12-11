import os
import argparse
from ppo_env import PoolToolGymEnv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=os.path.join('train', 'models', 'ppo_newagent'))
    parser.add_argument('--episodes', type=int, default=10)
    args = parser.parse_args()
    env = PoolToolGymEnv(opponent_mode='heuristic', target_ball='solid')
    try:
        from stable_baselines3 import PPO
        model = PPO.load(args.model, device='cpu')
        wins = 0
        for i in range(args.episodes):
            obs, _ = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                done = term or trunc
            if info.get('winner') == 'A':
                wins += 1
        print({'episodes': args.episodes, 'wins': wins})
    except Exception as e:
        print(e)

if __name__ == '__main__':
    main()
