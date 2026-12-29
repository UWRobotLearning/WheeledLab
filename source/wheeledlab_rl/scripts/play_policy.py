"""
Play a policy in an environment and record the data.

Usage:

python play_policy.py -p <path-to-run> -sd --video

This command will save data and record a video of the playback using an existing run folder.
The run must have been trained with the same Isaac Lab version.

"""

###################################
###### BEGIN ISAACLAB SPINUP ######
###################################

from wheeledlab_rl.startup import startup, needs_kit
import argparse
import os
import yaml
parser = argparse.ArgumentParser(description="Play a policy in WheeledLab.")
# These arguments assume that a run folder can be found
parser.add_argument('-p', "--run-path", type=str, default=None, help="Path to run folder")
parser.add_argument("--checkpoint", type=int, default=None, help="Checkpoint to load")
# If no run folder, the task and policy model must be provided
parser.add_argument("--task", type=str, default=None, help="Task name. Overrides run config env if provided")
parser.add_argument("--policy-path", type=str, default=None, help="Path to policy file.")
# Playback
parser.add_argument("--steps", type=int, default=200, help="Length of recorded video in steps")
# Logging
parser.add_argument('-sd', "--save-data", action="store_true", help="Save episode data")
# Not stored as "video": Isaac Lab reads that name as an option of its own recorder
parser.add_argument("--video", dest="record_video", action="store_true", help="Record video of the playback")
parser.add_argument("--log-dir", type=str, default="playback/",
                    help="Directory to save logs. If run path is provided, this is ignored.")
parser.add_argument("--play-name", type=str, default="play-name", help="Name of the playback")

def resolve_task(args_cli):
    """Validate arguments and read the task from the run folder. The task decides which simulator starts."""
    if args_cli.run_path is None:
        if args_cli.task is None or args_cli.policy_path is None:
            raise ValueError("Either path to run directory or task/policy must be provided.")
    elif args_cli.task is None:
        with open(os.path.join(args_cli.run_path, "run_config.yaml")) as f:
            args_cli.task = yaml.load(f, Loader=yaml.BaseLoader)["env_setup"]["task_name"]

args_cli = startup(parser=parser, prelaunch_callback=resolve_task)
### Extract agent_cfg from run_config.pkl ###

import gymnasium as gym
import torch
from tqdm import tqdm
from rsl_rl.runners import OnPolicyRunner

from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import resolve_task_config
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

from wheeledlab_rl.configs import RunConfig
from wheeledlab_rl.utils import ClipAction, CustomRecordVideo, prepare_video
from wheeledlab_rl.utils.io import load_pickle


# Resolve paths
FROM_RUN = args_cli.run_path is not None
task = args_cli.task
if FROM_RUN: # Load paths for run folder

    # Load run config
    path_to_run_cfg_pkl = os.path.join(args_cli.run_path, "run_config.pkl")
    run_cfg: RunConfig = load_pickle(path_to_run_cfg_pkl) # load_yaml does not work on slices
    run_agent_cfg = run_cfg.agent
    agent_entry_point = None

    # Get policy path
    chkpt = f"model_{args_cli.checkpoint}.pt" if args_cli.checkpoint is not None else ".*"
    fp = os.path.abspath(args_cli.run_path)
    run_dirname = os.path.dirname(fp)
    run_folder = os.path.basename(fp)
    policy_resume_path = get_checkpoint_path(log_path=run_dirname, run_dir=run_folder,
                                        other_dirs=["models"], checkpoint=chkpt)

    # Set playback directory to be in run folder
    playback_dir = os.path.join(args_cli.run_path, "playback")

else:

    agent_entry_point = "rsl_rl_cfg_entry_point" # rsl is the only supported library for now
    playback_dir = args_cli.log_dir
    policy_resume_path = args_cli.policy_path


def main():
    env_cfg, agent_cfg = resolve_task_config(task, agent_entry_point)
    if FROM_RUN:
        agent_cfg = run_agent_cfg

    if args_cli.record_video:
        prepare_video(env_cfg, source="viz:kit" if needs_kit(args_cli) else "viz")
    with launch_simulation(env_cfg, args_cli):
        env_cfg.video_recorders = [] # The visualizer is ready. Videos are recorded with CustomRecordVideo below
        play(env_cfg, agent_cfg)

def play(env_cfg: ManagerBasedRLEnvCfg, agent_cfg): # TODO: Add SB3 config support

    if not os.path.exists(playback_dir):
        os.makedirs(playback_dir)
    print(f"[INFO] Created playback directory: {playback_dir}")

    ####################################
    #### POLICY LOADING CODE ####
    ####################################

    env = gym.make(task, cfg=env_cfg)

    env.action_space.low = -1.
    env.action_space.high = 1.
    env = ClipAction(env)

    if args_cli.record_video:
        video_kwargs = {
            "video_folder": playback_dir,
            "step_trigger": lambda step: step % args_cli.steps == 0,
            "video_length": args_cli.steps, # updated to use args_cli
            "name_prefix": args_cli.play_name,
            "enable_wandb": False,
        }
        print(f"[INFO] Recording video of playback to: {playback_dir}")
        env = CustomRecordVideo(env, **video_kwargs)

    env = RslRlVecEnvWrapper(env)

    ############################################
    ########### BEGIN PLAYBACK SETUP ###########
    ############################################

    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), device=env.unwrapped.device)
    ppo_runner.load(policy_resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # Data storage
    data = {
        'observations': [],
        'actions': [],
    }

    ### PLAY POLICY ###

    # reset environment
    obs = env.get_observations()
    # simulate environment
    for _ in tqdm(range(args_cli.steps), desc="Playing policy"):
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
        # save data
        data['observations'].append(obs["policy"])
        data['actions'].append(actions)

    ###

    ########################
    ###### SAVE DATA #######
    ########################

    if args_cli.save_data:
        for key in data.keys():
            data[key] = torch.stack(data[key], dim=0)
        save_path = os.path.join(playback_dir, f"{args_cli.play_name}-rollouts.pt")
        torch.save(data, save_path)
        print(f"[INFO] Saved episode data to: {save_path}")

    print("Done playing policy. Closing environment.")
    env.close()

if __name__ == "__main__":
    main()