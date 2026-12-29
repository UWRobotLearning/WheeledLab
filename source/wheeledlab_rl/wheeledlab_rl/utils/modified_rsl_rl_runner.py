import os

from rsl_rl import runners


class OnPolicyRunner(runners.OnPolicyRunner):
    """RSL-RL's runner with WheeledLab's logging options and folder layout"""

    def __init__(self, env, agent_cfg, log_cfg, device="cpu"):
        if not log_cfg.no_wandb:
            agent_cfg["logger"] = {"class_name": "WandbLogWriter", "project_name": log_cfg.wandb_project}
        super().__init__(env, agent_cfg, None if log_cfg.no_log else log_cfg.run_log_dir, device)
        self.no_checkpoints = log_cfg.no_checkpoints
        self.model_save_path = log_cfg.model_save_path

    def save(self, path, infos=None):
        if not self.no_checkpoints:
            super().save(os.path.join(self.model_save_path, os.path.basename(path)), infos)
