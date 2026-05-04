import numpy as np
import os
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
import glob
from network_structures.fully_connected import DynamicsModel
from network_structures.RNN_LSTM import DynamicsModelRNN 
from network_structures.deeper_fully_connected import DynamicsModelDeeper
from network_structures.transformer import DynamicsModelTransformer



def main():
    # Load data
    # Define the path to your data directory
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/residual_dynamics_learning"))

    # Use glob to find all .npz files in the directory
    data_files = glob.glob(os.path.join(data_dir, "*.npz"))

    # Initialize lists to hold data from all files
    all_states = []
    all_actions = []
    all_next_states = []
    all_ee_force = []
    all_bolt_state = []

    # Iterate over the list of files and load data from each file
    for file_path in data_files:
        data = np.load(file_path)
        all_states.append(data['states'])
        all_actions.append(data['actions'])
        all_next_states.append(data['next_states'])
        all_ee_force.append(data['ee_force'])
        all_bolt_state.append(data['bolt_state'])

    # Concatenate data from all files
    states = np.concatenate(all_states, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    next_states = np.concatenate(all_next_states, axis=0)
    ee_force = np.concatenate(all_ee_force, axis=0)
    bolt_state = np.concatenate(all_bolt_state, axis=0)

    input_dim = 12 + 6 + 3 + 6  # Assuming the input dimension is the size of state + action
    hidden_dim = 12 + 6
    output_dim = 12  # Assuming the output dimension is the size of state
    nhead = 4  # Number of heads in the multiheadattention models
    num_encoder_layers = 3  # Number of sub-encoder-layers in the encoder
    dim_feedforward = 512  # Dimension of the feedforward network model
    dropout = 0.1  # Dropout rate

    
    model = DynamicsModel(input_dim, output_dim)
    # model = DynamicsModelDeeper(input_dim, output_dim)
    # model = DynamicsModelRNN(input_dim, hidden_dim, output_dim)
    # model = DynamicsModelTransformer(input_dim, output_dim, nhead, num_encoder_layers, dim_feedforward, dropout)
    X = np.concatenate([states, actions, ee_force, bolt_state], axis=1)  # Combine states and actions as inputs
    y = next_states  # next_states as outputs

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    train_losses = []
    val_losses = []

    for epoch in range(100):
        model.train()
        train_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            predictions = model(X_batch)
            loss = criterion(predictions, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X_val, y_val in val_loader:
                predictions = model(X_val)
                val_loss += criterion(predictions, y_val).item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        print(f"Epoch {epoch}, Training Loss: {train_loss}, Validation Loss: {val_loss}")

    # Plotting
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.savefig('training_validation_loss.png')
    plt.show()

    # Save the model
    torch.save(model.state_dict(), 'dynamics_model.pth')
    # Save the model parameters
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./models", "dynamics_model_fully_connected.pth"))
    torch.save(model.state_dict(), model_path)

    # Optionally, save the scaler for input normalization
    scaler_path = model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./models", "scalar_fully_connected.save"))
    joblib.dump(scaler, scaler_path)

if __name__ == "__main__":
    main()
