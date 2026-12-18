# Navigation: Banana Collection with Deep Q-Learning

This project trains a reinforcement learning agent to navigate a square arena and collect bananas in a Unity ML-Agents environment. The agent is a Deep Q-Network extended with a dueling architecture and prioritized experience replay. It solved the environment in 754 episodes. The method and results are described in [Report.pdf](Report.pdf).

## Project Details

The agent moves through a large, square world that contains yellow and blue bananas. Collecting a yellow banana yields a reward of +1, and collecting a blue banana yields a reward of −1. The agent's goal is therefore to collect as many yellow bananas as possible while avoiding blue ones.

The state space has 37 dimensions. It contains the agent's velocity and a ray-based perception of objects in its forward field of view. At each time step the agent selects one of four discrete actions:

| Action | Meaning       |
|:------:|---------------|
| 0      | Move forward  |
| 1      | Move backward |
| 2      | Turn left     |
| 3      | Turn right    |

Every task is episodic, so the environment is considered solved when the agent achieves an average score of at least +13 over 100 consecutive episodes.

## Getting Started

The code depends on version 0.4 of the Unity ML-Agents Python interface (`unityagents==0.4.0`), which requires Python 3.6. The following steps create a suitable environment with conda.

1. Create and activate a Python 3.6 environment:

   ```bash
   conda create -n drlnd python=3.6 -y
   conda activate drlnd
   ```

2. Install the Unity interface, PyTorch and Jupyter. The PyTorch command below installs a CUDA 11.3 build. Machines without an NVIDIA GPU can use `pip install torch==1.10.2` instead.

   ```bash
   pip install unityagents==0.4.0
   pip install torch==1.10.2+cu113 -f https://download.pytorch.org/whl/torch_stable.html
   pip install matplotlib jupyter ipykernel
   python -m ipykernel install --user --name drlnd --display-name "drlnd"
   ```

3. Download the Banana environment for your operating system:

   - Linux: [Banana_Linux.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana_Linux.zip)
   - Linux, without graphics (for headless servers): [Banana_Linux_NoVis.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana_Linux_NoVis.zip)
   - macOS: [Banana.app.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana.app.zip)
   - Windows (64-bit): [Banana_Windows_x86_64.zip](https://s3-us-west-1.amazonaws.com/udacity-drlnd/P1/Banana/Banana_Windows_x86_64.zip)

4. Extract the archive into the parent directory of this folder (`DQN/`), so that the executable is found at `../Banana_Linux/Banana.x86_64` relative to the notebook. On Linux, make the file executable with `chmod +x Banana_Linux/Banana.x86_64`. On other platforms, or if the environment is stored elsewhere, update the `file_name` argument of `UnityEnvironment` in `Navigation.ipynb`.

## Instructions

Activate the environment and start Jupyter from this directory:

```bash
conda activate drlnd
jupyter notebook Navigation.ipynb
```

Select the `drlnd` kernel and run the cells in order. The notebook starts the Unity environment, prints the state and action spaces, and then trains the agent. Training stops once the 100-episode average reaches +13. The trained weights are then saved to `checkpoint.pth`, and a plot of the score per episode is displayed.