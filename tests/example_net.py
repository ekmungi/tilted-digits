"""A small network for the tests of the training loop, its callbacks and its checks.

Those tests belong to files that a project keeps, so they bring their own network: the project's networks in models.py
can change or go without breaking one of them.

Reads: nothing.
Writes or returns: the class SmallNet.
Used by: test_callbacks.py, test_checks.py and test_trainer.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallNet(nn.Module):
    """Three linear layers that give ten class scores for a batch of grey pictures of 28 by 28 pixels."""

    def __init__(self):
        """Creates the layers."""
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 10)

    def forward(self, x):
        """Returns the ten class scores of each picture in the batch x."""
        x = F.relu(self.fc1(torch.flatten(x, 1)))
        return self.fc3(F.relu(self.fc2(x)))
