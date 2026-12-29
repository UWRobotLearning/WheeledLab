"""
Boilerplate code for starting up IsaacLab backend
"""

import argparse
import sys

# Run configs and tasks whose cameras need Isaac Sim (Kit). The visual task builds its track with USD while it is
# imported, and Isaac Sim crashes if it starts after that, so for these it starts before the tasks are imported.
KIT_RUN_CONFIGS = ("RSS_VISUAL_CONFIG",)
KIT_TASKS = ("Isaac-MushrVisualRL-v0",)

def needs_kit(args_cli):
    ''' Whether the run config (train_rl.py) or the task (play_policy.py) on the command line needs Isaac Sim '''
    return getattr(args_cli, "run_config_name", None) in KIT_RUN_CONFIGS or getattr(args_cli, "task", None) in KIT_TASKS

def startup(parser=None, prelaunch_callback=None, register_cfgs=True):
    from isaaclab.app import AppLauncher, add_launcher_args
    '''
    Parses the command line and imports wheeled_gym environments optionally. The simulator itself starts later,
    with `launch_simulation(env_cfg, args_cli)`, because Isaac Lab 3.x chooses it from the environment configuration.
    Runs listed in KIT_RUN_CONFIGS or KIT_TASKS start Isaac Sim here, and `launch_simulation` then uses the running one.
    Args:
        parser: argparse.ArgumentParser, optional, default=None
            Argument parser to add arguments to.
        prelaunch(args): function to be executed right after parsing, optional, default=None
    Returns:
        args_cli: argparse.Namespace
            Parsed command line arguments.
    '''

    if parser is None:
        parser = argparse.ArgumentParser(description="Used Boilerplate Starter.")

    add_launcher_args(parser)
    args_cli, hydra_args = parser.parse_known_args()

    if prelaunch_callback is not None:
        prelaunch_callback(args_cli)

    sys.argv = [sys.argv[0]] + hydra_args

    if needs_kit(args_cli):
        args_cli.enable_cameras = True
        AppLauncher(args_cli)

    if register_cfgs:
        import wheeledlab_tasks # env configs
        import wheeledlab_rl.configs.runs # run configs

    return args_cli
