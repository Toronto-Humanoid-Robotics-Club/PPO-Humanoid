import gymnasium as gym
import numpy as np
import torch
import argparse

from lib.agent_ppo import PPOAgent


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="model.pt",
        help="Path to the model wanted to test (default: model.pt)"
    )
    
    
    args = parser.parse_args()
    
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = gym.make("Humanoid-v5", render_mode="human")

    obs_dim = env.observation_space.shape
    action_dim = env.action_space.shape

    agent = PPOAgent(obs_dim[0], action_dim[0]).to(device)
    agent.load_state_dict(torch.load(args.model, map_location=device))
    agent.eval()

    obs, _ = env.reset()
    episode = 1

    print("Press Ctrl+C to quit")

    try:
        while True:
            env.render()

            with torch.no_grad():
                action, _, _, _ = agent.get_action_and_value(
                    torch.tensor(
                        np.array([obs], dtype=np.float32),
                        device=device
                    )
                )

            obs, _, terminated, truncated, _ = env.step(
                action.squeeze(0).cpu().numpy()
            )

            if terminated or truncated:
                print(f"Episode {episode} complete. Resetting...")
                episode += 1
                obs, _ = env.reset()

    except KeyboardInterrupt:
        print("\nExiting...")

    finally:
        env.close()