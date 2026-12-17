import torch

# One intra-op thread keeps CPU measurements reproducible across machines.
torch.set_num_threads(1)
