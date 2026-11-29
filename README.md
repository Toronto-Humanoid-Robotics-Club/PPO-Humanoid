# PPO-Humanoid

This repository contains an implementation of a Proximal Policy Optimization (PPO) agent to control a humanoid in the
Gymnasium MuJoCo environment. The agent is trained to perform humanoid locomotion using deep reinforcement learning.

Cloned From: [ProfessorNova/PPO-Humanoid](https://github.com/ProfessorNova/PPO-Humanoid)

**Modified by CJ Mejia from the Toronto Humanoid Robotics Club @ TMU**

## Changes

- `test_ppo.py` supports selecting a model checkpoint with the `--model` argument and automatically uses CUDA when available.

---

## Results

![Demo Gif](/docs/demo.gif)

The clip above showcases the performance of the PPO agent in the Humanoid-v5 environment after about 1000 epochs of
training.

---

## Getting Started

To get started with this project, follow these steps:

1. **Clone the Repository**:
    ```bash
    git clone https://github.com/Toronto-Humanoid-Robotics-Club/PPO-Humanoid.git
    cd PPO-Humanoid
    ```

2. **Set Up Python Environment**:
   Make sure you have Python installed (tested with Python 3.10.11). It's recommended to create a virtual environment to
   avoid dependency conflicts. You can use `venv` or `conda` for this purpose.

3. **Install Dependencies**:
   Run the following command to install the required packages:
    ```bash
    pip install -r req.txt
    ```

   For proper PyTorch installation, visit [pytorch.org](https://pytorch.org/get-started/locally/) and follow the
   instructions based on your system configuration.

4. **Train the Model**:
   To start training the model, run:
    ```bash
    python train_ppo.py
    ```
   This creates timestamped run folders under `checkpoints`, `logs`, and `videos`. The `checkpoints` folder contains
   `best.pt` and `last.pt` for each run, the `logs` folder contains TensorBoard logs, and the `videos` folder contains
   recorded evaluation videos.

5. **Monitor Training Progress**:
   You can monitor training progress by viewing the videos in the `videos` folder or by looking at the graphs in
   TensorBoard:
    ```bash
    tensorboard --logdir "logs"
    ```

---

## Usage

### Running a pre-trained model

To run a pre-trained PPO model, execute the following command (make sure you followed the installation steps above):

```bash
python test_ppo.py
```

By default, this loads `model.pt` from the repository root and runs it in the Humanoid-v5 environment. To run a different
checkpoint, provide its path with `--model`:

```bash
python test_ppo.py --model <filepath>
```

If Git LFS is not installed or working properly, you can download `model.pt` manually from the original repo's
[release page](https://github.com/ProfessorNova/PPO-Humanoid/releases) and place it in the repository root.

### Training with custom hyperparameters

You can customize training with command-line arguments:

```bash
python train_ppo.py --n-envs <number_of_envs> --n-epochs <number_of_epochs> ...
```

All available arguments and their defaults can be viewed with `python train_ppo.py --help` or by looking at the
`parse_args_ppo` function in `lib/utils.py`.

---

## Structure

The training process mainly involves the following components:

- **lib/agent_ppo.py**: Contains the PPO agent implementation, including the policy and value networks and the necessary
  methods for sampling actions, getting log probabilities and entropy, as well as values from the value network.
- **lib/buffer_ppo.py**: Implements the buffer to store experiences and sample batches for training. It also handles
  GAE (Generalized Advantage Estimation) for calculating advantages.
- **lib/utils.py**: Contains utility functions for parsing command-line arguments, setting up the environment, and
  creating recordings of the agent's performance.
- **train_ppo.py**: The main script for training the PPO agent. It initializes the environment, agent, and buffer,
  and handles the training loop.
- **test_ppo.py**: Loads a saved model checkpoint and runs the agent in a rendered Humanoid-v5 environment.

---

## Statistics

### Performance Metrics:

The following charts provide insights into the performance during training with the current default hyperparameters:

- **Reward**:
  ![Reward](/docs/reward_mean.svg)

The average reward per step basically indicates how fast the humanoid is moving.

The graph starts with a quick increase in the reward, which is expected as the agent learns to not instantly fall over.
After that, the reward stays relatively stable, with some fluctuations. After about 500 epochs, it starts to increase
significantly, indicating that the agent has learned to walk and tries to go faster and faster.

If the reward drops temporarily, it does not necessarily mean that the agent is performing worse. It can also be due to
the agent learning to stabilize and thus moving not as fast per step.

---

- **Policy Loss**:
  ![Policy Loss](/docs/loss_policy.svg)

- **Value Loss**:
  ![Value Loss](/docs/loss_value.svg)

- **Entropy**:
  ![Entropy](/docs/loss_entropy.svg)

---

- **Learning Rate**:
  ![Learning Rate](/docs/metrics_learning_rate.svg)

- **KL Divergence**:
  ![KL Divergence](/docs/metrics_kl.svg)

---

## References

The knowledge to implement this project was mainly acquired from the following book:

- [Deep Reinforcement Learning Hands-On](https://www.amazon.com/Deep-Reinforcement-Learning-Hands-Q-networks/dp/1788834240)
  by Maxim Lapan
