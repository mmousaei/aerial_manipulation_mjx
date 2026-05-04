import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
import os
import glob
from training.network_structures.RNN_horizon import DynamicsModelRNN  # Assuming adaptation for sequence prediction

# Assuming your data is organized in a way that each sequence of states and actions is long enough
# to extract subsequences of the desired length (51 states and 50 actions per sequence)

def prepare_sequences(states, actions, f_ee, next_states, sequence_length=50):
    """
    Prepare data sequences for training the model to predict a sequence of future states.
    This function assumes that `states`, `actions`, and `next_states` are numpy arrays
    containing sequences of data points.
    """
    X, y = [], []
    for i in range(len(states) - sequence_length):
        state_sequence = states[i]  # Initial state
        f_ee_sequence = f_ee[i] # Initial f_ee state
        action_sequence = actions[i:i+sequence_length].flatten()  # Sequence of actions
        next_f_ee_sequence = f_ee[i+1:i+1+sequence_length].flatten()
        X.append(np.concatenate([state_sequence, f_ee_sequence, action_sequence]))
        y.append(np.concatenate([next_f_ee_sequence]))
    return np.array(X), np.array(y)

def main():
    # Load data
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/friction_learning"))
    data_files = glob.glob(os.path.join(data_dir, "*.npz"))
    all_states, all_actions, all_next_states, all_f_ee = [], [], [], []
    for file_path in data_files:
        data = np.load(file_path)
        all_states.append(data['states'])
        all_actions.append(data['actions'])
        all_next_states.append(data['next_states'])
        all_f_ee.append(data['contact_forces'])

    states = np.concatenate(all_states, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    f_ee = np.concatenate(all_f_ee, axis=0)
    next_states = np.concatenate(all_next_states, axis=0)

    # Prepare sequences
    sequence_length = 50
    X, y = prepare_sequences(states, actions, f_ee, next_states, sequence_length)
    
    # Define your model
    input_dim = states.shape[1] + f_ee.shape[1] + actions.shape[1] * sequence_length
    output_dim = (f_ee.shape[1]) * sequence_length
    hidden_dim = 128  # Example hidden dimension, adjust based on your data/model
    model = DynamicsModelRNN(input_dim, hidden_dim, output_dim)  # Initialize your sequence model here
    # model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./models", "10_contact_force_model_horizon_full_state.pth"))
    # scaler_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "./models/scalars", "10_scaler_contact_force_horizon_full_state.save"))
    # # Load pre-trained model
    # model.load_state_dict(torch.load(model_path))
    # model.train()
    # Load the scaler
    # loaded_scaler = joblib.load(scaler_path)
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Convert to PyTorch datasets
    train_dataset = TensorDataset(torch.tensor(X_train_scaled, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    val_dataset = TensorDataset(torch.tensor(X_val_scaled, dtype=torch.float32), torch.tensor(y_val, dtype=torch.float32))
    
    # DataLoader
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    
    # Training setup
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    epochs = 200
    best_val_loss = float('inf')
    train_losses = []
    val_losses = []
    # Training loop
    for epoch in range(epochs):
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
        # Check if the current model is the best one
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()  # Save the best model state
        save_interval = 10
        # Save model every 10 epochs
        if (epoch + 1) % save_interval == 0:
            torch.save(best_model_state, f'friction_model_epoch_{epoch+1}.pth')
            joblib.dump(scaler, 'scaler_friction_horizon_full_state.save')
            print(f'Model saved at epoch {epoch+1}')
        print(f'Epoch {epoch+1}/{epochs}, Training Loss: {train_loss}, Validation Loss: {val_loss}')
    
    # Evaluate the model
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
    # Save the model and scaler
    torch.save(model.state_dict(), 'contact_force_model_horizon_full_state.pth')
    joblib.dump(scaler, 'scaler_contact_force_horizon_full_state.save')

if __name__ == "__main__":
    main()
