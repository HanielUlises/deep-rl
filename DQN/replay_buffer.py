import numpy as np
from collections import deque, namedtuple

class ReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        np.random.seed(seed) 

        self.memory = deque(maxlen=buffer_size)
        self.priorities = deque(maxlen=buffer_size)
        self.batch_size = batch_size
        self.alpha = 0.6
        self.epsilon = 0.01
        

    def add(self, state, action, reward, next_state, done):
        # store transition + assign max current priority to new transition
        self.experience = namedtuple('Experience', ['state','action','reward','next_state','done'])
        transition = self.experience(state, action, reward, next_state, done)
        max_priority = max(self.priorities) if len(self.priorities) > 0 else 1.0
        self.memory.append(transition)
        self.priorities.append(max_priority)

        assert len(self.memory) >= self.batch_size

    
    def sample(self, beta=0.4):
        priorities = np.array(self.priorities, dtype=np.float32)

        # Compute sampling probabilities
        scaled_priorities = priorities ** self.alpha
        probs = scaled_priorities / scaled_priorities.sum()

        # Sample indices according to probabilities
        indices = np.random.choice(
            len(self.memory),
            self.batch_size,
            replace=False,
            p=probs
        )

        # Retrieve sampled transitions
        samples = [self.memory[idx] for idx in indices]

        # Importance-sampling weights
        N = len(self.memory)
        weights = (N * probs[indices]) ** (-beta)

        # Normalize for stability
        weights /= weights.max()

        return samples, weights, indices

    def update_priorities(self, indices, td_errors):
        for idx, error in zip(indices, td_errors):
            self.priorities[idx] = abs(error) + self.epsilon
