from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Initialize the Sequential model
model = Sequential()

# Model parameters
input_dim = 12 + 6 + 50*6  # Example input dimension based on your description
hidden_dim = 128  # Hidden dimension for LSTM layers
output_dim = 50 * 3  # Output dimension for the final Dense layer
num_layers = 3  # Number of LSTM layers

# Adding LSTM layers
for i in range(num_layers):
    # For the first LSTM layer, specify the input shape
    if i == 0:
        model.add(LSTM(hidden_dim, input_shape=(None, input_dim), return_sequences=(i < num_layers - 1)))
    else:
        model.add(LSTM(hidden_dim, return_sequences=(i < num_layers - 1)))

# Adding the output layer
model.add(Dense(output_dim, activation='linear'))  # Assuming linear activation for the output

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, InputLayer

# Re-define the model with a fixed input shape for visualization
model_visualization = Sequential()

# Fixed input dimensions
fixed_seq_length = 100  # Example fixed sequence length
input_dim = 12 + 6 + 50*6  # Example input dimension based on your description
hidden_dim = 128  # Example hidden dimension
output_dim = 50 * 3  # Example output dimension
num_layers = 3  # Number of LSTM layers

# Add InputLayer with fixed input shape
model_visualization.add(InputLayer(input_shape=(fixed_seq_length, input_dim)))

# Adding LSTM layers with fixed sequence length
for i in range(num_layers):
    return_sequences = i < num_layers - 1  # Return sequences for all but the last LSTM layer
    model_visualization.add(LSTM(hidden_dim, return_sequences=return_sequences))

# Adding the output layer
model_visualization.add(Dense(output_dim, activation='linear'))

# Now you can visualize this model with visualkeras
import visualkeras

visualkeras.layered_view(model_visualization, to_file='dynamics_model_rnn_visualization_fixed.png')
