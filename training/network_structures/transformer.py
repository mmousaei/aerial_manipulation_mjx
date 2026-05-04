from torch import nn

class DynamicsModelTransformer(nn.Module):
    def __init__(self, input_dim, output_dim, nhead, num_encoder_layers, dim_feedforward, dropout=0.1):
        super(DynamicsModelTransformer, self).__init__()

        # Optional input projection layer
        self.input_proj = nn.Linear(input_dim, dim_feedforward)

        # Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim_feedforward, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # Output projection layer
        self.output_proj = nn.Linear(dim_feedforward, output_dim)

    def forward(self, x):
        # Assuming x is of shape [batch_size, sequence_length, features]
        x = self.input_proj(x)  # Project input to model dimension if necessary

        # Assuming x is of shape [batch_size, features], and we need [sequence_length, batch_size, features]
        # If treating each sample as a sequence of length 1, you might need to add a sequence dimension:
        if x.size(1) == 1:
            x = x.squeeze(1)  # Squeeze out the sequence dimension only if it's of size 1
        # Now x is [batch_size, 1 (sequence_length), features]

        # Reshape & transpose x to fit Transformer input requirements: [sequence_length, batch_size, features]
        x = x.transpose(0, 1)

        # Pass through the Transformer encoder
        x = self.transformer_encoder(x)

        # Revert transpose to match the original shape conventions
        x = x.transpose(0, 1)

        # Since we're only dealing with sequences of length 1, we can simply squeeze out the sequence dimension
        x = x.squeeze(1)  # Now x is [batch_size, features]

        # Project the output to the desired output dimension
        x = self.output_proj(x)

        # Assuming the output needs to be aggregated or you are interested in a specific vector
        # For instance, taking the output corresponding to the first token or applying a mean operation
        x = x.mean(dim=1)  # This is highly dependent on your specific task

        return x
