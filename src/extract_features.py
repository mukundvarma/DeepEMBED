# Imports for Feature Extraction
import torch
import numpy as np
from src.model import MaskedTaxaModel

# Check if MPS (Metal Performance Shaders) is available for Apple Silicon GPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Function to extract features from the pretrained model
def extract_features(model, data, batch_size=32):
    model.to(device)  # Ensure the model is on the correct device
    model.eval()  # Set the model to evaluation mode
    features = []

    with torch.no_grad():
        # Loop over the data in batches
        for i in range(0, len(data), batch_size):
            batch_data = data[i:i+batch_size]
            batch_data = torch.tensor(batch_data, dtype=torch.float32).to(device)
            
            # Forward pass to get the features (hidden layer outputs)
            hidden = model.fc1(batch_data)  # Extract features from the first hidden layer
            hidden = torch.relu(hidden)
            hidden = model.fc2(hidden)  # Get further features
            hidden = torch.relu(hidden)
            
            # Collect features
            features.append(hidden.cpu().numpy())  # Collect features and move to CPU for storage
    
    # Convert list of features to a numpy array
    features = np.concatenate(features, axis=0)
    return features

