import torch
import math
from torch import nn

class DynamicsModelTransformer(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=1, nhead=1, dropout=0.1):
        super(DynamicsModelTransformer, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.nhead = nhead
        self.model_type = 'Transformer'

        # Positional Encoding to add information about the position of the tokens in the sequence
        self.positional_encoding = PositionalEncoding(input_dim, dropout)

        # Transformer Encoder Layer
        encoder_layers = nn.TransformerEncoderLayer(d_model=input_dim, nhead=nhead, dim_feedforward=hidden_dim, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)

        # Output linear layer
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        # x expected to be of shape (sequence_length, batch, features)
        x = self.positional_encoding(x)  # Apply positional encoding

        # Transform input through the transformer encoder
        transformer_output = self.transformer_encoder(x)

        # Apply linear layer to each time step in the sequence
        output = self.linear(transformer_output)
        return output

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, 1, d_model)

        pe[:, 0, 0::2] = torch.sin(position * div_term)
        
        # Adjust cosine calculation to account for potential odd d_model
        if d_model % 2 == 0:
            pe[:, 0, 1::2] = torch.cos(position * div_term)
        else:
            # When d_model is odd, ensure the cosine calculation doesn't exceed d_model size
            pe[:, 0, 1::2] = torch.cos(position * div_term)[:, :d_model // 2]

        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Adds positional encoding to the input tensor.
        
        Args:
            x (Tensor): Input tensor of shape [seq_len, batch_size, d_model].
            
        Returns:
            Tensor: The input tensor with added positional encodings.
        """
        # Assuming x is [batch_size, sequence_length, features]
        x = x + self.pe[:x.size(1), :x.size(0), :]
        return self.dropout(x)