import torch
import torch.nn as nn
import torch.nn.functional as F

class QNetwork(nn.Module):
    """Actor (Policy) Model."""

    def __init__(self, state_size, action_size, seed):
        """Initialize parameters and build model.
        Params
        ======
            state_size (int): Dimension of each state
            action_size (int): Dimension of each action
            seed (int): Random seed
        """
        super(QNetwork, self).__init__()
        self.seed = torch.manual_seed(seed)
        "*** YOUR CODE HERE ***"
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 64)

        self.value_stream = nn.Linear(64, 1)
        self.action_stream = nn.Linear(64, action_size)

        
        self.relu = nn.ReLU()

    def forward(self, state):
        """Build a network that maps state -> action values."""
        x = self.relu(self.fc1(state))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        V_s = self.value_stream(x)
        A_s_a = self.action_stream(x)
        return V_s + A_s_a - A_s_a.mean(dim=1, keepdim=True)
