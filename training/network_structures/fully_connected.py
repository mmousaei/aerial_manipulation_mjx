from torch import nn

class DynamicsModel(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(DynamicsModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )

    def forward(self, x):
        return self.network(x)