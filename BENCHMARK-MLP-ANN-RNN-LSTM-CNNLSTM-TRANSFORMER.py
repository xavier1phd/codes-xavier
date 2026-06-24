import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim

# ==============================================================================
# 1. LOAD AND PREPROCESS DATA
# ==============================================================================
print("Loading data from CONSOMMATION.xlsx...")
df = pd.read_excel('CONSOMMATION.xlsx', header=None, names=['Consumption'])

# 2. DATA SPLITTING (70% Training, 30% Inference/Testing)
split_idx = int(len(df) * 0.7)
train_data = df.iloc[:split_idx].values
test_data = df.iloc[split_idx:].values

# Save the entire raw dataset plot (Without any model predictions)
plt.figure(figsize=(12, 6))
plt.plot(range(0, split_idx), train_data, label='Train Data (70%)', color='#1f77b4', linewidth=2)
plt.plot(range(split_idx, len(df)), test_data, label='Test Data (30% Inference)', color='#2ca02c', linewidth=2)
plt.axvline(x=split_idx, color='red', linestyle='--', label='Train/Inference Split Line')
plt.title('Entire Energy Consumption Dataset (No Model)', fontsize=14, fontweight='bold')
plt.xlabel('Time Steps', fontsize=11)
plt.ylabel('Power Consumption (kW)', fontsize=11)
plt.legend(loc='upper right')
plt.grid(True, linestyle=':', alpha=0.6)
plt.tight_layout()
plt.savefig('entire_dataset_no_model.png', dpi=200)
plt.close()
print("Saved: 'entire_dataset_no_model.png'")

# 3. FEATURE SCALING
scaler = MinMaxScaler(feature_range=(0, 1))
train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

# 4. SLIDING WINDOW DATASET CREATION
def create_dataset(data, look_back=5):
    X, Y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:(i + look_back), 0])
        Y.append(data[i + look_back, 0])
    return torch.tensor(np.array(X), dtype=torch.float32), torch.tensor(np.array(Y), dtype=torch.float32)

look_back = 5
X_train, y_train = create_dataset(train_scaled, look_back)
X_test, y_test = create_dataset(test_scaled, look_back)

# ==============================================================================
# 2. MODEL ARCHITECTURES DEFINITIONS
# ==============================================================================

class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super(SimpleMLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 1)
        )
    def forward(self, x): return self.network(x).squeeze(-1)

class ANNModel(nn.Module):
    def __init__(self, input_dim):
        super(ANNModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )
    def forward(self, x): return self.network(x).squeeze(-1)

class RNNModel(nn.Module):
    def __init__(self, hidden_dim):
        super(RNNModel, self).__init__()
        self.rnn = nn.RNN(input_size=1, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        x = x.unsqueeze(-1)
        out, _ = self.rnn(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

class LSTMModel(nn.Module):
    def __init__(self, hidden_dim):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        x = x.unsqueeze(-1)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

class CNNLSTMModel(nn.Module):
    def __init__(self, hidden_dim):
        super(CNNLSTMModel, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1), nn.ReLU()
        )
        self.lstm = nn.LSTM(input_size=32, hidden_size=hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv(x).transpose(1, 2)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

class TransformerModel(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=2):
        super(TransformerModel, self).__init__()
        self.input_proj = nn.Linear(1, d_model)
        self.encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=128, batch_first=True)
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(d_model, 1)
    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.input_proj(x)
        out = self.transformer(x)
        return self.fc(out[:, -1, :]).squeeze(-1)

# ==============================================================================
# 3. INDEPENDENT TRAINING, EVALUATION AND GRAPH GENERATION
# ==============================================================================

models = {
    'Simple_MLP': SimpleMLP(look_back),
    'ANN': ANNModel(look_back),
    'RNN': RNNModel(hidden_dim=24),
    'LSTM': LSTMModel(hidden_dim=50),
    'CNN-LSTM': CNNLSTMModel(hidden_dim=50),
    'Transformer': TransformerModel()
}

hyperparams_text = {
    'Simple_MLP': "Layers: [5 -> 32 -> 1]\nActivation: ReLU\nBatch Size: 16\nOptimizer: Adam",
    'ANN': "Layers: [5 -> 64 -> 32 -> 1]\nActivation: ReLU\nBatch Size: 16\nOptimizer: Adam",
    'RNN': "Hidden Units: 24\nLayers: 1 Vanilla RNN\nSequence Window: 5\nOptimizer: Adam",
    'LSTM': "Hidden Units: 50\nLayers: 2 Stacked LSTM\nDropout rate: 0.2\nOptimizer: Adam",
    'CNN-LSTM': "Conv1D Filters: 32 (k=3)\nLSTM Units: 50\nFeature Layers: 1\nOptimizer: Adam",
    'Transformer': "d_model: 64\nHeads: 4\nEncoder Layers: 2\nFF Dimension: 128"
}

epochs = 40
batch_size = 16
lr = 0.001

train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
y_test_true = scaler.inverse_transform(y_test.numpy().reshape(-1, 1)).flatten()

for name, model in models.items():
    print(f"Training Model: {name}...")
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test).numpy()
    
    test_preds_actual = scaler.inverse_transform(test_preds.reshape(-1, 1)).flatten()
    
    # Extract weight metadata securely using .detach()
    all_weights = torch.cat([p.view(-1) for p in model.parameters() if p.requires_grad]).detach().numpy()
    w_mean = all_weights.mean()
    w_std = all_weights.std()
    
    # Compute metrics
    mse = mean_squared_error(y_test_true, test_preds_actual)
    mae = mean_absolute_error(y_test_true, test_preds_actual)
    r2 = r2_score(y_test_true, test_preds_actual)
    
    # --- GENERATE INDEPENDENT PLOT FOR THIS MODEL ---
    plt.figure(figsize=(10, 6))
    plt.plot(y_test_true, label='Actual Consumption', color='#1f77b4', linewidth=2)
    plt.plot(test_preds_actual, label=f'Predicted ({name})', color='#ff7f0e', linestyle='--')
    
    plt.title(f'{name.replace("_", " ")} - Power Forecasting Benchmark', fontsize=13, fontweight='bold')
    plt.ylabel('Power Consumption (MW)', fontsize=11)
    plt.xlabel('Inference Phase Time Steps', fontsize=11)
    plt.legend(loc='upper left', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    # Construct descriptive benchmark info box
    info_box = (
        f"Metrics:\n"
        f"- MSE: {mse:.2f}\n"
        f"- MAE: {mae:.2f}\n"
        f"- R2: {r2:.2f}\n\n"
        f"Hyperparameters:\n{hyperparams_text[name]}\n\n"
        f"Weights Info:\n"
        f"- Total Params: {len(all_weights)}\n"
        f"- Weight Mean: {w_mean:.4f}\n"
        f"- Weight Std Dev: {w_std:.4f}"
    )
    
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.gca().text(1.02, 0.95, info_box, transform=plt.gca().transAxes, fontsize=9.5,
                    verticalalignment='top', bbox=props)
    
    # Export each model chart to an individual file
    file_output_name = f"benchmark_{name.lower()}.png"
    plt.savefig(file_output_name, bbox_inches='tight', dpi=150)
    plt.close()
    print(f"Saved independent graphic plot: '{file_output_name}'")

print("\nAll tasks completed successfully!")