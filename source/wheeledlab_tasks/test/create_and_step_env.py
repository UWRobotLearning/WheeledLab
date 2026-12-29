"""Create an environment and step it with random actions."""

import argparse
from isaaclab.app import add_launcher_args, launch_simulation

# create argparser
parser = argparse.ArgumentParser()
# append launcher cli args
add_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

from isaaclab.envs.utils.spaces import sample_space
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

import torch
import gymnasium as gym

import wheeledlab_tasks

def main(task_name: str="Isaac-MushrDriftRL-v0", num_envs: int = 16, num_steps: int = 1000):
    env_cfg = parse_env_cfg(task_name, num_envs=num_envs)

    # launch the simulator that the environment needs
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(task_name, cfg=env_cfg)

        # reset environment
        obs, _ = env.reset()

        # simulate environment for num_steps steps
        with torch.inference_mode():
            for _ in range(num_steps):
                # sample actions according to the defined space
                actions = sample_space(
                    env.unwrapped.single_action_space, device=env.unwrapped.device, batch_size=num_envs
                )
                # apply actions
                transition = env.step(actions)

        env.close()

if __name__ == "__main__":
    main()
