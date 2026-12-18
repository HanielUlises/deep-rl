import numpy as np
from collections import deque, namedtuple
import torch

class ReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        np.random.seed(seed) 

        self.experience = namedtuple('Experience', ['state','action','reward','next_state','done'])

        self.memory = deque(maxlen=buffer_size)
        self.priorities = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.alpha = 0.4
        self.epsilon = 0.01
        

    def add(self, state, action, reward, next_state, done):
        # store transition + assign max current priority to new transition
        transition = self.experience(state, action, reward, next_state, done)
        max_priority = max(self.priorities) if len(self.priorities) > 0 else 1.0
        self.memory.append(transition)
        self.priorities.append(max_priority)
    
    def sample(self, beta=0.4):
        assert len(self.memory) >= self.batch_size
        priorities = np.array(self.priorities, dtype=np.float32)

        scaled_priorities = priorities ** self.alpha
        probs = scaled_priorities / scaled_priorities.sum()

        indices = np.random.choice(len(self.memory), self.batch_size, replace=False, p=probs)
        samples = [self.memory[idx] for idx in indices]

        # convert to tensors
        states = torch.from_numpy(np.vstack([e.state for e in samples])).float()
        actions = torch.from_numpy(np.vstack([e.action for e in samples])).long()
        rewards = torch.from_numpy(np.vstack([e.reward for e in samples])).float()
        next_states = torch.from_numpy(np.vstack([e.next_state for e in samples])).float()
        dones = torch.from_numpy(np.vstack([e.done for e in samples]).astype(np.uint8)).float()

        N = len(self.memory)
        weights = (N * probs[indices]) ** (-beta)
        weights /= weights.max()
        weights = weights.astype(np.float32)

        return (states, actions, rewards, next_states, dones), weights, indices

    def update_priorities(self, indices, td_errors):
        for idx, error in zip(indices, td_errors):
            self.priorities[idx] = abs(float(error)) + self.epsilon

    def __len__(self):
        return len(self.memory)
