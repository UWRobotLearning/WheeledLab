"""
Boilerplate code for starting up IsaacLab backend
"""

import argparse
import sys

def startup(parser=None, prelaunch_callback=None, register_cfgs=True):
    from isaaclab.app import add_launcher_args
    '''
    Parses the command line and imports wheeled_gym environments optionally. The simulator itself starts later,
    with `launch_simulation(env_cfg, args_cli)`, because Isaac Lab 3.x chooses it from the environment configuration.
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

    if register_cfgs:
        import wheeledlab_tasks # env configs
        import wheeledlab_rl.configs.runs # run configs

    return args_cli
