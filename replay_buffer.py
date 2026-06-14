class ReplayBuffer:
    def __init__(self, action_size, buffer_size, batch_size, seed):
        self.memory = []
        self.priorities = []
        self.batch_size = batch_size
        self.alpha = 0.6
        self.epsilon = 0.01
        

    def add(self, state, action, reward, next_state, done):
        # store transition + assign max current priority to new transition
        next_state

    def sample(self, beta=0.4):
        # compute probs from priorities
        # sample indices using np.random.choice with p=probs
        # compute importance-sampling weights
        # return transitions + weights + indices
        ...

    def update_priorities(self, indices, td_errors):
        # recompute priorities from new TD errors
        ...