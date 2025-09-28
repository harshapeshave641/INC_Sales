#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import torch
from torch.utils.data import Dataset, DataLoader
MODEL_VERSION = 1

# ## Load Required Libraries
# Import necessary Python libraries for data preprocessing, modeling, and training.

# In[2]:


# Load the data
train_data = pd.read_csv('../data/train_data.csv')
val_data = pd.read_csv('../data/val_data.csv')

# ## Load and Explore Data
# Load the training and validation datasets from CSV files.

# In[3]:


# Preprocessing function
def preprocess_data(data, encoder=None, scaler=None):
    categorical_features = ['distributor_id', 'industry', 'sku', 'category', 'movement_category']
    numerical_features = ['sales', 'avg_quarterly_sales', 'total_quarter_sales', 'prev_quarter_sales',
                          'is_diwali', 'is_ganesh_chaturthi', 'is_gudi_padwa', 'is_eid',
                          'is_akshay_tritiya', 'is_dussehra_navratri', 'is_onam', 'is_christmas', 'time_idx']

    # One-hot encoding for categorical features
    if encoder is None:
        encoder = OneHotEncoder(sparse_output=False)
        encoded_categorical = encoder.fit_transform(data[categorical_features])
    else:
        encoded_categorical = encoder.transform(data[categorical_features])

    # Scaling numerical features
    if scaler is None:
        scaler = StandardScaler()
        scaled_numerical = scaler.fit_transform(data[numerical_features])
    else:
        scaled_numerical = scaler.transform(data[numerical_features])

    # Combine processed features
    processed_data = np.hstack((encoded_categorical, scaled_numerical))

    print(f"Processed data shape: {processed_data.shape}")
    return processed_data, encoder, scaler

# Extract extra columns before encoding
extra_columns = ['sku', 'distributor_id', 'industry', 'category']
extra_data_train = train_data[extra_columns].reset_index(drop=True)
extra_data_val = val_data[extra_columns].reset_index(drop=True)

# Preprocess train and validation data
X_train = preprocess_data(train_data)
y_train = train_data['sales'].values  # Target variable
X_val = preprocess_data(val_data)
y_val = val_data['sales'].values  # Target variable

# Fit encoders/scalers on training data
X_train, encoder, scaler = preprocess_data(train_data)
X_val, _, _ = preprocess_data(val_data, encoder, scaler)


# ## Define Preprocessing Function
# Perform one-hot encoding on categorical features and scale numerical features using StandardScaler.

# In[4]:


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class TFTModel(nn.Module):
    def __init__(self, input_size):
        super(TFTModel, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)  # Output layer for regression

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class SalesDataset(Dataset):
    def __init__(self, features, targets):
        self.features = features
        self.targets = targets

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return (torch.tensor(self.features[idx], dtype=torch.float32),
                torch.tensor(self.targets[idx], dtype=torch.float32))

# ## Apply Preprocessing
# Transform training and validation datasets using the preprocessing function.

# In[5]:


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Create datasets
train_dataset = SalesDataset(X_train, y_train)
val_dataset = SalesDataset(X_val, y_val)

# Create data loaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Initialize model, loss function, and optimizer
input_size = X_train.shape[1]
model = TFTModel(input_size).to(device)  # Move model to detected device
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Early stopping parameters
patience = 10
best_val_loss = float('inf')
epochs_no_improve = 0
early_stop = False

# ## Train the Model
# Use the training dataset to optimize the model parameters.

# In[6]:


# Training loop
num_epochs = 200
for epoch in range(num_epochs):
    model.train()
    for features, targets in train_loader:
        features, targets = features.to(device), targets.to(device)  # Move data to GPU
        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs.squeeze(), targets)
        loss.backward()
        optimizer.step()

    # Validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for features, targets in val_loader:
            features, targets = features.to(device), targets.to(device)  # Move data to GPU
            outputs = model(features)
            val_loss += criterion(outputs.squeeze(), targets).item()

    val_loss /= len(val_loader)
    print(f'Epoch {epoch+1}/{num_epochs}, Validation Loss: {val_loss:.4f}')

    # Check early stopping criteria
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), f'../models/VERSION_{MODEL_VERSION}best_model.pth')
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= patience:
        print(f"Early stopping triggered at epoch {epoch+1}")
        early_stop = True
        break

# In[7]:


# Load the best model
model.load_state_dict(torch.load(f'../models/VERSION_{MODEL_VERSION}/best_model.pth', map_location=device))  # Load to appropriate device
model.to(device)  # Ensure model is on GPU or CPU as needed
print(f"Training complete. Best model loaded on {device}.")


# ## Evaluate the Model
# Calculate validation loss and analyze the model's performance.

# In[8]:


# Ensure model is in evaluation mode
model.eval()

# Store predictions
predictions = []
actual_sales = []

with torch.no_grad():
    for features, targets in val_loader:
        # Move data to appropriate device (GPU if available, else CPU)
        features, targets = features.to(device), targets.to(device)
        outputs = model(features)  # Forward pass

        # Move outputs to CPU before converting to numpy
        predictions.extend(outputs.squeeze().cpu().numpy())
        actual_sales.extend(targets.cpu().numpy())

# Convert predictions to DataFrame
predictions_df = pd.DataFrame({
    'Predicted Sales': predictions,
    'Actual Sales': actual_sales
})

# ## Include Extra Columns in Predictions
# Ensure that SKU, distributor_id, industry, and category are included in the final predictions dataframe.

# In[9]:


# Add extra identification columns back to the predictions DataFrame
predictions_df = pd.concat([extra_data_val, predictions_df], axis=1)

# Display first few rows
print(predictions_df.head())


# In[10]:


from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Switch to evaluation mode
model.eval()

# Collect predictions and actual values
y_true = []
y_pred = []

with torch.no_grad():
    for features, targets in val_loader:
        features, targets = features.to(device), targets.to(device)  # Move to GPU
        outputs = model(features).squeeze()

        # Append to lists (move to CPU for numpy calculations)
        y_true.extend(targets.cpu().numpy())
        y_pred.extend(outputs.cpu().numpy())

# Convert lists to numpy arrays
y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Compute metrics
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

# Print results
print("\n📊 Model Evaluation Metrics:")
print(f"MAE  = {mae:.4f}")
print(f"MSE  = {mse:.4f}")
print(f"RMSE = {rmse:.4f}")
print(f"R² Score = {r2:.4f}")


# In[ ]:




# ## Make Predictions
# Use the trained model to generate predictions on the validation set and compare with actual sales.

# In[11]:


import matplotlib.pyplot as plt
import seaborn as sns

# Scatter plot: Actual vs Predicted Sales
plt.figure(figsize=(8, 6))
sns.scatterplot(x=predictions_df['Actual Sales'], y=predictions_df['Predicted Sales'])
plt.plot([predictions_df['Actual Sales'].min(), predictions_df['Actual Sales'].max()],
         [predictions_df['Actual Sales'].min(), predictions_df['Actual Sales'].max()],
         color='red', linestyle='--', label="Perfect Prediction Line")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.legend()
plt.show()


# In[ ]:


# Residual Plot: Prediction Errors
residuals = predictions_df['Actual Sales'] - predictions_df['Predicted Sales']
plt.figure(figsize=(8, 6))
sns.histplot(residuals, bins=30, kde=True)
plt.xlabel("Residuals (Actual - Predicted)")
plt.ylabel("Frequency")
plt.title("Residual Distribution")
plt.show()

# In[ ]:


# If your sales data is time-based, visualize predictions over time
plt.figure(figsize=(40, 6))
plt.plot(predictions_df.index, predictions_df['Actual Sales'], label="Actual Sales", marker='o')
plt.plot(predictions_df.index, predictions_df['Predicted Sales'], label="Predicted Sales", marker='x')
plt.xlabel("Time (or Data Index)")
plt.ylabel("Sales")
plt.title("Actual vs. Predicted Sales Over Time")
plt.legend()
plt.show()

# ## Save and Analyze Predictions
# Store the results for further analysis and visualization.

# In[ ]:


predictions_df.to_json("../output/predictions.json", index=False)

# In[ ]:



