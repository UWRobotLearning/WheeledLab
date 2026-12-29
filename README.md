<img src="docs/media/fig1.png" alt="fig1" />

---

# WheeledLab

[![IsaacLab](https://img.shields.io/badge/IsaacLab-3.1.0-silver.svg)](https://isaac-sim.github.io/IsaacLab/v3.1.0/)
[![IsaacSim](https://img.shields.io/badge/IsaacSim-6.3.0-silver.svg)](https://docs.isaacsim.omniverse.nvidia.com/latest/index.html)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3/whatsnew/3.12.html)
[![Linux platform](https://img.shields.io/badge/platform-linux--64-orange.svg)](https://releases.ubuntu.com/24.04/)

Environments, assets, workflow for open-source mobile robotics, integrated with IsaacLab.

[Website](https://uwrobotlearning.github.io/WheeledLab/) | [Paper](https://arxiv.org/abs/2502.07380)

## Installing IsaacLab (~20 min)

WheeledLab needs Isaac Lab 3.1.0, which needs Python 3.12 and a recent NVIDIA driver (595.58.03 or newer on Linux x86_64). Isaac Lab supports Ubuntu 24.04. For older systems, use the last WheeledLab version for Isaac Lab 2.0.2 (`git checkout a5017ce`) and its README.

If you already have Isaac Lab 3.1.0 with the `ovphysx` extra installed, feel free to move directly to installing Wheeled Lab. Though, we recommend at least creating a new environment for Isaac Lab + Wheeled Lab development.

Install [uv](https://docs.astral.sh/uv/) and download Isaac Lab:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

git clone --branch v3.1.0 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
```

Then choose **one** of the two options. Both install the same package versions, which Isaac Lab keeps in its lock file.

<details open>
  <summary><b>Option 1: Conda</b></summary>

  Conda can be installed [here](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html).

  ```bash
  # Create a conda environment named WL
  conda create -n WL python=3.12
  conda activate WL

  # Install Isaac Lab into it. Run this in the IsaacLab folder
  UV_PROJECT_ENVIRONMENT=$CONDA_PREFIX uv sync --frozen --inexact --no-managed-python --extra ovphysx
  ```
</details>

<details>
  <summary><b>Option 2: uv</b></summary>

  ```bash
  # Creates the environment in IsaacLab/.venv. Run this in the IsaacLab folder
  uv sync --frozen --inexact --extra ovphysx
  source .venv/bin/activate
  ```

</details>

> [!NOTE]
> Keep `--inexact` if you run `uv sync` again later. Without it, `uv` removes every package that is not part of Isaac Lab, including WheeledLab.

### Isaac Sim (only for the visual task)

The drift and elevation tasks run without Isaac Sim. The visual task needs it for its cameras. To install it, run the `uv sync` command above again with `--extra isaacsim` added. Isaac Sim asks you to accept NVIDIA's licence when it starts for the first time.

Source: https://isaac-sim.github.io/IsaacLab/v3.1.0/source/isaaclab/installation.html

## Installing WheeledLab (~5 min)

```bash
# Activate the environment that was created via the IsaacLab setup.
conda activate WL # or, with uv: source <IsaacLab>/.venv/bin/activate

git clone git@github.com:UWRobotLearning/WheeledLab.git
cd WheeledLab/source
uv pip install -e wheeledlab -e wheeledlab_tasks -e wheeledlab_assets -e wheeledlab_rl
```

After this, we recommend [Setting Up VSCode](https://github.com/UWRobotLearning/WheeledLab?tab=readme-ov-file#training-quick-start).

## Training Quick Start

Training runs can take a couple hours to produce a transferable policy.

To start a drifting run:

```bash
python source/wheeledlab_rl/scripts/train_rl.py -r RSS_DRIFT_CONFIG
```

To start a elevation run:

```bash
python source/wheeledlab_rl/scripts/train_rl.py -r RSS_ELEV_CONFIG
```

To start a visual run:

```bash
python source/wheeledlab_rl/scripts/train_rl.py -r RSS_VISUAL_CONFIG
```

Though optional (and free), we strongly advise using [Weights & Biases](https://wandb.ai/site/) (`wandb`) to record and track training status. Logging to `wandb` is turned on by default. If you would like to disable it, add `train.log.no_wandb=True` to the CLI arguments.

See more details about training in the `wheeledlab_rl` [README.md](source/wheeledlab_rl/docs/README.md)

> [!TIP]
> If the visual task stops with `ModuleNotFoundError: No module named 'isaacsim'`, Isaac Sim is not installed. See [Isaac Sim](#isaac-sim-only-for-the-visual-task).

## Deployment

A separate repository is maintained for existing integrations and deployments. See https://github.com/UWRobotLearning/RealLab for code.

### Current Integrations

1. HOUND [1] - https://github.com/UWRobotLearning/RealLab/tree/hound
2. MuSHR [2] - https://github.com/UWRobotLearning/RealLab/tree/mushr
3. F1Tenth [3] - (coming soon)

If you have an integration or request for a platform not seen above, please contact us or consider contributing!

## Setting Up VSCode

It is a million times harder to develop in IsaacLab without Intellisense. Setting up the vscode workspace is
STRONGLY advised.

> [!NOTE]
> Isaac Lab 3.1 no longer has `isaaclab.sh`, so steps 0 to 4 only work with older versions. With Isaac Lab 3.1, select the Python of your environment in VSCode (`Python: Select Interpreter`) and add the paths under [If it still doesn't work](#if-it-still-doesnt-work).

0. Find where your `IsaacLab` directory currently is. We'll refer to it as `<IsaacLab>` in this section. Move the VSCode tools to this workspace.

   ```bash
   cd <WheeledLab>
   cp -r <IsaacLab>/.vscode/tools ./.vscode/
   cp -r <IsaacLab>/.vscode/*.json ./.vscode/
   ```

1. Change `.vscode/tasks.json` line 11

   ```json
   "command": "${workspaceFolder}/../IsaacLab/isaaclab.sh -p ${workspaceFolder}/.vscode/tools/setup_vscode.py"
   ```

   to

   ```json
   "command": "<IsaacLabDir>/isaaclab.sh -p ${workspaceFolder}/.vscode/tools/setup_vscode.py"
   ```

2. `Ctrl` + `Shift` + `P` to bring up the VSCode command palette. type `Tasks:Run Task` or type until you see it show up and highlight it and press `Enter`.
3. Click on `setup_python_env`. Follow the prompts until you're able to run the task. You should see a console at the bottom and the status of the task.
4. If successful, you should now have `.vscode/{settings.json, launch.json}` in your `<WheeledLab>` repo and `settings.json` should have a populated list of paths under the `"python.analysis.extraPaths"` key.
5. Make sure you at least have Microsoft's Python extension installed for intellisense to work. 

### If it still doesn't work

The `setup_vscode` task doesn't work for me for whatever reason. If that's true for you too, add the following lines to the end of the list under the key `"python.analysis.extraPaths"` in the `.vscode/settings.json` file:

```json
    "<IsaacLab>/source/isaaclab",
    "<IsaacLab>/source/isaaclab_assets",
    "<IsaacLab>/source/isaaclab_tasks",
    "<IsaacLab>/source/isaaclab_rl",
```

## References

### This work

```
@misc{2502.07380,
Author = {Tyler Han and Preet Shah and Sidharth Rajagopal and Yanda Bao and Sanghun Jung and Sidharth Talia and Gabriel Guo and Bryan Xu and Bhaumik Mehta and Emma Romig and Rosario Scalise and Byron Boots},
Title = {Demonstrating WheeledLab: Modern Sim2Real for Low-cost, Open-source Wheeled Robotics},
Year = {2025},
Eprint = {arXiv:2502.07380},
}
```

### Cited

[1] Sidharth Talia, Matt Schmittle, Alexander Lambert, Alexander Spitzer, Christoforos Mavrogiannis, and Siddhartha S. Srinivasa.Demonstrating HOUND: A Low-cost Research Platform for High-speed Off-road Underactuated Nonholonomic Driving, July 2024.URL http://arxiv.org/abs/2311.11199.arXiv:2311.11199 [cs].

[2] Siddhartha S. Srinivasa, Patrick Lancaster, Johan Michalove, Matt Schmittle, Colin Summers, Matthew Rockett, Rosario Scalise, Joshua R. Smith, Sanjiban Choudhury, Christoforos Mavrogiannis, and Fereshteh Sadeghi.MuSHR: A Low-Cost, Open-Source Robotic Racecar for Education and Research, December 2023.URL http://arxiv.org/abs/1908.08031.arXiv:1908.08031 [cs].

[3] Matthew O’Kelly, Hongrui Zheng, Dhruv Karthik, and Rahul Mangharam. F1TENTH: An Open-source Eval- uation Environment for Continuous Control and Reinforcement Learning. In Proceedings of the NeurIPS 2019 Competition and Demonstration Track, pages 77– 89. PMLR, August 2020. URL https://proceedings.mlr. press/v123/o-kelly20a.html. ISSN: 2640-3498.
