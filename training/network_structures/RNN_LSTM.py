from torch import nn

class DynamicsModelRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(DynamicsModelRNN, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.linear = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # Check if input has a time dimension, and add one if not
        if x.dim() == 2:  # Shape (batch, features)
            x = x.unsqueeze(1)  # Add a time dimension, shape becomes (batch, 1, features)
        lstm_out, _ = self.lstm(x)
        # Since we're treating each input as a sequence of length 1, we can take the output directly
        output = self.linear(lstm_out[:, -1, :])
        return output
