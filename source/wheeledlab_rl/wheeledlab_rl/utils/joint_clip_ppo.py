import math

import torch
from rsl_rl.algorithms import PPO


class JointClipPPO(PPO):
    """PPO that limits the gradients of the actor and the critic together, as RSL-RL 2.3 did.

    Newer RSL-RL versions limit each network separately. With this project's large rewards the critic's gradients are
    much larger than the actor's, so the same `max_grad_norm` would let the actor take much larger steps.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.joint_max_grad_norm = self.max_grad_norm
        self.max_grad_norm = math.inf  # turns off the separate limits in PPO.update()
        self.optimizer.register_step_pre_hook(self._clip_jointly)

    def _clip_jointly(self, optimizer, args, kwargs):
        params = [p for group in optimizer.param_groups for p in group["params"]]
        torch.nn.utils.clip_grad_norm_(params, self.joint_max_grad_norm)
