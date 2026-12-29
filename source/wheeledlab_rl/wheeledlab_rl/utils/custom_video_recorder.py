import math
import os
from typing import Callable

import av
import gymnasium as gym
import numpy as np
import wandb

from isaaclab.envs.utils.video_recorder_cfg import CAPTURE_VISUALIZER_TYPES, VideoRecorderCfg
from isaaclab.visualizers import VisualizerCfg


def prepare_video(env_cfg, video_resolution: tuple[int, int] = (1280, 720), source: str = "viz"):
    """Make `launch_simulation` provide a visualizer to record from. Call this before `launch_simulation`.

    Since Isaac Lab 3.x, `env.render()` returns no image. Images come from a visualizer, which Isaac Lab adds without
    a window if `--viz` does not start one. "viz" uses the Newton visualizer, "viz:kit" the one of Isaac Sim.
    """
    env_cfg.viewer.resolution = tuple(video_resolution)
    if env_cfg.sim.visualizer_cfgs == VisualizerCfg(): # nothing configured
        # The camera positions of the tasks were chosen for Isaac Sim's viewport, which is 60 degrees wide.
        # Isaac Lab computes the height of the view from a 15.2908 mm sensor.
        width, height = video_resolution
        focal_length = 15.2908 / 2 / (math.tan(math.radians(30)) * height / width)
        env_cfg.sim.visualizer_cfgs = VisualizerCfg(focal_length=focal_length)
    env_cfg.video_recorders = [VideoRecorderCfg(source=source)]


class CustomRecordVideo(gym.Wrapper):
    """Records videos of the environment, and uploads them to `wandb`. Needs `prepare_video`."""

    def __init__(
        self,
        env: gym.Env,
        video_folder: str,
        step_trigger: Callable[[int], bool],
        video_length: int,
        name_prefix: str = "rl-video",
        enable_wandb: bool = True,
        video_resolution: tuple[int, int] = (1280, 720),
        video_crf: int = 30,
    ):
        if enable_wandb and wandb.run.name is None:
            raise ValueError("wandb must be initialized before wrapping.")

        super().__init__(env)
        self.video_folder = os.path.abspath(video_folder)
        os.makedirs(self.video_folder, exist_ok=True)
        self.step_trigger = step_trigger
        self.video_length = video_length
        self.name_prefix = name_prefix
        self.enable_wandb = enable_wandb
        self.video_resolution = video_resolution
        self.video_crf = video_crf
        self.frames_per_sec = self.unwrapped.metadata.get("render_fps", 30)

        visualizers = self.unwrapped.sim.visualizers
        self.visualizer = next(
            (v for v in visualizers if v.cfg.backend.visualizer_type in CAPTURE_VISUALIZER_TYPES), None
        )
        if self.visualizer is None:
            raise RuntimeError("No visualizer to record from. Call `prepare_video` before `launch_simulation`.")

        self.step_id = -1
        self.recorded_frames = 0
        self._output = None

    @property
    def recording(self) -> bool:
        return self._output is not None

    def step(self, action):
        transition = self.env.step(action)
        self.step_id += 1

        if self.step_trigger(self.step_id):
            self.start_recording(f"{self.name_prefix}-step-{self.step_id}")
        if self.recording:
            self._capture_frame()
            if self.recorded_frames >= self.video_length:
                self.stop_recording()

        return transition

    def start_recording(self, video_name: str):
        """Start a new recording. Stops and saves the current one first, if there is one."""
        if self.recording:
            self.stop_recording()

        self._path = os.path.join(self.video_folder, f"{video_name}.mp4")
        self._output = av.open(self._path, "w")
        self._stream = self._output.add_stream("libx264", rate=round(self.frames_per_sec))
        self._stream.width, self._stream.height = self.video_resolution
        self._stream.pix_fmt = "yuv420p"
        self._stream.options = {"crf": str(self.video_crf), "preset": "veryslow"}
        self.recorded_frames = 0

    def _capture_frame(self):
        frame = np.ascontiguousarray(self.visualizer.render_rgb_array())
        video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
        video_frame = video_frame.reformat(width=self.video_resolution[0], height=self.video_resolution[1])
        self._output.mux(self._stream.encode(video_frame))
        self.recorded_frames += 1

    def stop_recording(self):
        """Stop current recording and save the video."""
        assert self.recording, "stop_recording was called, but no recording was started"

        self._output.mux(self._stream.encode())
        self._output.close()
        self._output = None
        if self.enable_wandb and wandb.run is not None: # RSL-RL ends the wandb run when training is done
            wandb.log({"Video": wandb.Video(self._path)}, commit=False)

    def close(self):
        if self.recording:
            self.stop_recording()
        super().close()
