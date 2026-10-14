from collections import deque
import random
class ReplayBuffer:
    def __init__(self,capacity): self.buf=deque(maxlen=capacity)
    def add(self,*x): self.buf.append(x)
    def sample(self,n): return random.sample(self.buf,n)
    def __len__(self): return len(self.buf)
