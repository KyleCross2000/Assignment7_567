import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

print("script started")
data = np.load("picking_time_data.npz")
X, y = data["X"], data["y"]
feature_names = list(data["feature_names"])

# Shuffle data randomly
np.random.seed(42)
indices = np.random.permutation(len(X))
X_shuffled = X[indices]
y_shuffled = y[indices]

# Split 20% for test, 80% for cross-validation
test_size = int(0.2 * len(X_shuffled))
X_test = X_shuffled[:test_size]
y_test = y_shuffled[:test_size]
X_train = X_shuffled[test_size:]
y_train = y_shuffled[test_size:]

# Create 5 folds from training data
fold_size = len(X_train) // 5
folds = []
for i in range(5):
    val_start = i * fold_size
    val_end = val_start + fold_size if i < 4 else len(X_train)
    train_idx = np.concatenate([np.arange(0, val_start), np.arange(val_end, len(X_train))])
    val_idx = np.arange(val_start, val_end)
    folds.append((train_idx, val_idx))

# Normalize features and targets for each fold using training fold statistics
normalized_folds = []
for train_idx, val_idx in folds:
    # Get training fold data
    X_fold_train = X_train[train_idx]
    y_fold_train = y_train[train_idx]
    
    # Compute mean and std from training fold
    X_mean = X_fold_train.mean(axis=0)
    X_std = X_fold_train.std(axis=0)
    y_mean = y_fold_train.mean()
    y_std = y_fold_train.std()
    
    # Normalize training fold
    X_fold_train_norm = (X_fold_train - X_mean) / (X_std + 1e-8)
    y_fold_train_norm = (y_fold_train - y_mean) / (y_std + 1e-8)
    
    # Apply same transformation to validation fold
    X_fold_val = X_train[val_idx]
    y_fold_val = y_train[val_idx]
    X_fold_val_norm = (X_fold_val - X_mean) / (X_std + 1e-8)
    y_fold_val_norm = (y_fold_val - y_mean) / (y_std + 1e-8)
    
    normalized_folds.append({
        'X_train': X_fold_train_norm,
        'y_train': y_fold_train_norm,
        'X_val': X_fold_val_norm,
        'y_val': y_fold_val_norm,
        'X_mean': X_mean,
        'X_std': X_std,
        'y_mean': y_mean,
        'y_std': y_std
    })

# Convert normalized folds to PyTorch tensors
tensor_folds = []
for fold_data in normalized_folds:
    tensor_folds.append({
        'X_train': torch.tensor(fold_data['X_train'], dtype=torch.float32),
        'y_train': torch.tensor(fold_data['y_train'], dtype=torch.float32).unsqueeze(1),
        'X_val': torch.tensor(fold_data['X_val'], dtype=torch.float32),
        'y_val': torch.tensor(fold_data['y_val'], dtype=torch.float32).unsqueeze(1),
        'X_mean': fold_data['X_mean'],
        'X_std': fold_data['X_std'],
        'y_mean': fold_data['y_mean'],
        'y_std': fold_data['y_std']
    })

print("X_train shape:", tensor_folds[0]['X_train'].shape, "y_train shape:", tensor_folds[0]['y_train'].shape)

# Create DataLoaders for each fold with batch size of 32
dataloaders_folds = []
batch_size = 32
for fold_data in tensor_folds:
    # Create TensorDatasets for training and validation
    train_dataset = TensorDataset(fold_data['X_train'], fold_data['y_train'])
    val_dataset = TensorDataset(fold_data['X_val'], fold_data['y_val'])
    
    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    dataloaders_folds.append({
        'train_loader': train_loader,
        'val_loader': val_loader,
        'X_mean': fold_data['X_mean'],
        'X_std': fold_data['X_std'],
        'y_mean': fold_data['y_mean'],
        'y_std': fold_data['y_std']
    })

def create_network(input_size, hidden_layers):
    """Create a neural network with variable number of hidden layers.
    
    Args:
        input_size: Number of input features
        hidden_layers: List of hidden layer widths, e.g., [32], [32, 16], [32, 16, 8]
    
    Returns:
        nn.Sequential model
    """
    layers = []
    prev_size = input_size
    
    for hidden_size in hidden_layers:
        layers.append(nn.Linear(prev_size, hidden_size))
        layers.append(nn.ReLU())
        prev_size = hidden_size
    
    layers.append(nn.Linear(prev_size, 1))
    return nn.Sequential(*layers)


class PickingTimeNN(nn.Module):
    def __init__(self, input_size, hidden_layers=[32, 16, 8]):
        super(PickingTimeNN, self).__init__()
        self.model = create_network(input_size, hidden_layers)

    def forward(self, x):
        return self.model(x)


# Training loop
num_epochs = 200
input_size = X_train.shape[1]

# Store all fold results for cross-validation analysis
all_fold_data = []

for fold_idx, fold_loaders in enumerate(dataloaders_folds):
    print(f"\n--- Fold {fold_idx + 1}/5 ---")
    
    # Initialize model, optimizer, and loss function
    model = PickingTimeNN(input_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()
    
    train_loader = fold_loaders['train_loader']
    val_loader = fold_loaders['val_loader']
    y_mean = fold_loaders['y_mean']
    y_std = fold_loaders['y_std']
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = loss_fn(y_pred, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_batch.size(0)
        
        train_loss /= len(train_loader.dataset)
        train_losses.append(train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                y_pred = model(X_batch)
                loss = loss_fn(y_pred, y_batch)
                val_loss += loss.item() * X_batch.size(0)
        
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
    
    # Compute validation RMSE in original units (seconds)
    model.eval()
    all_y_true = []
    all_y_pred = []
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            y_pred = model(X_batch)
            all_y_true.append(y_batch.numpy())
            all_y_pred.append(y_pred.numpy())
    
    y_true_norm = np.concatenate(all_y_true)
    y_pred_norm = np.concatenate(all_y_pred)
    
    # Denormalize to original units
    y_true_original = y_true_norm * y_std + y_mean
    y_pred_original = y_pred_norm * y_std + y_mean
    
    # Calculate RMSE in original units
    rmse = np.sqrt(np.mean((y_true_original - y_pred_original) ** 2))
    
    print(f"Fold {fold_idx + 1} completed - Final Train Loss: {train_losses[-1]:.6f}, Final Val Loss: {val_losses[-1]:.6f}")
    print(f"Validation RMSE (original units): {rmse:.6f} seconds")
    
    all_fold_data.append({
        'train_losses': np.array(train_losses),
        'val_losses': np.array(val_losses),
        'rmse': rmse,
        'y_mean': y_mean,
        'y_std': y_std
    })

# Compute cross-validation statistics
fold_rmses = np.array([fold['rmse'] for fold in all_fold_data])
cv_mean_rmse = np.mean(fold_rmses)
cv_std_rmse = np.std(fold_rmses)

print(f"\n=== Cross-Validation Results ===")
print(f"CV RMSE: {cv_mean_rmse:.6f} ± {cv_std_rmse:.6f} seconds")

# Plot per-fold validation curves and mean training/validation curves
fig, ax = plt.subplots(figsize=(10, 6))

# Small epsilon to ensure all values are positive for log scale
epsilon = 1e-10

# Plot per-fold validation curves
for fold_idx, fold_data in enumerate(all_fold_data):
    val_losses = np.clip(fold_data['val_losses'], epsilon, None)  # Ensure positive values
    ax.plot(val_losses, label=f'Fold {fold_idx + 1} Val', alpha=0.7, linestyle='--')

# Compute mean training and validation losses across folds
mean_train_losses = np.mean([fold['train_losses'] for fold in all_fold_data], axis=0)
mean_val_losses = np.mean([fold['val_losses'] for fold in all_fold_data], axis=0)

# Ensure positive values for log scale
mean_train_losses = np.clip(mean_train_losses, epsilon, None)
mean_val_losses = np.clip(mean_val_losses, epsilon, None)

# Plot mean curves
ax.plot(mean_train_losses, label='Mean Train', linewidth=2, color='blue')
ax.plot(mean_val_losses, label='Mean Val', linewidth=2, color='red')

ax.set_yscale('log')
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss (log scale)')
ax.set_title('Training and Validation Loss per Fold (Log Scale)')
ax.legend()
ax.grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.savefig('training_curves.png')
plt.show()
print("\nPlot saved as 'training_curves.png'")

# ============================================================================
# Retrain on full CV pool with the same hyperparameters
# ============================================================================
print("\n" + "="*60)
print("Retraining on full CV pool (all 5 folds combined)...")
print("="*60)

# Normalize full CV pool
X_cv_mean = X_train.mean(axis=0)
X_cv_std = X_train.std(axis=0)
y_cv_mean = y_train.mean()
y_cv_std = y_train.std()

X_train_norm = (X_train - X_cv_mean) / (X_cv_std + 1e-8)
y_train_norm = (y_train - y_cv_mean) / (y_cv_std + 1e-8)

# Convert to PyTorch tensors
X_train_tensor = torch.tensor(X_train_norm, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train_norm, dtype=torch.float32).unsqueeze(1)

# Create DataLoader for full CV pool
train_dataset_full = TensorDataset(X_train_tensor, y_train_tensor)
train_loader_full = DataLoader(train_dataset_full, batch_size=batch_size, shuffle=True)

# Initialize model with same hyperparameters
final_model = PickingTimeNN(input_size)
optimizer_final = torch.optim.Adam(final_model.parameters(), lr=0.001)
loss_fn_final = nn.MSELoss()

# Train on full CV pool for same number of epochs
print(f"Training on {len(X_train)} samples for {num_epochs} epochs...")
final_train_losses = []

for epoch in range(num_epochs):
    final_model.train()
    train_loss = 0.0
    for X_batch, y_batch in train_loader_full:
        optimizer_final.zero_grad()
        y_pred = final_model(X_batch)
        loss = loss_fn_final(y_pred, y_batch)
        loss.backward()
        optimizer_final.step()
        train_loss += loss.item() * X_batch.size(0)
    
    train_loss /= len(train_loader_full.dataset)
    final_train_losses.append(train_loss)
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.6f}")

print(f"Final training complete - Loss: {final_train_losses[-1]:.6f}")

# Evaluate on test set
print("\n" + "="*60)
print("Evaluating on test set...")
print("="*60)

# Normalize test set using CV pool statistics
X_test_norm = (X_test - X_cv_mean) / (X_cv_std + 1e-8)
y_test_norm = (y_test - y_cv_mean) / (y_cv_std + 1e-8)

X_test_tensor = torch.tensor(X_test_norm, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test_norm, dtype=torch.float32).unsqueeze(1)

test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Evaluate on test set
final_model.eval()
test_loss = 0.0
all_y_test_true = []
all_y_test_pred = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        y_pred = final_model(X_batch)
        loss = loss_fn_final(y_pred, y_batch)
        test_loss += loss.item() * X_batch.size(0)
        all_y_test_true.append(y_batch.numpy())
        all_y_test_pred.append(y_pred.numpy())

test_loss /= len(test_loader.dataset)

# Denormalize predictions to original units
y_test_true_norm = np.concatenate(all_y_test_true)
y_test_pred_norm = np.concatenate(all_y_test_pred)

y_test_true_original = y_test_true_norm * y_cv_std + y_cv_mean
y_test_pred_original = y_test_pred_norm * y_cv_std + y_cv_mean

# Calculate RMSE on test set
test_rmse = np.sqrt(np.mean((y_test_true_original - y_test_pred_original) ** 2))

print(f"Test Set Loss (normalized): {test_loss:.6f}")
print(f"Test Set RMSE (original units): {test_rmse:.6f} seconds")

# ============================================================================
# Linear Baseline: Ordinary Least Squares (OLS)
# ============================================================================
print("\n" + "="*60)
print("Training linear baseline (OLS)...")
print("="*60)

# Fit OLS on full CV pool (normalized data)
# Using np.linalg.lstsq: solves X*w = y for w
coefficients, residuals, rank, s = np.linalg.lstsq(X_train_norm, y_train_norm, rcond=None)

# Add intercept term by including a column of ones
X_train_with_intercept = np.column_stack([np.ones(len(X_train_norm)), X_train_norm])
coefficients_with_intercept, residuals, rank, s = np.linalg.lstsq(X_train_with_intercept, y_train_norm, rcond=None)

# Evaluate OLS on test set
X_test_with_intercept = np.column_stack([np.ones(len(X_test_norm)), X_test_norm])
y_test_pred_ols_norm = X_test_with_intercept @ coefficients_with_intercept

# Denormalize OLS predictions to original units
y_test_pred_ols_original = y_test_pred_ols_norm * y_cv_std + y_cv_mean

# Calculate OLS RMSE on test set
ols_rmse = np.sqrt(np.mean((y_test_true_original - y_test_pred_ols_original) ** 2))

print(f"OLS Test Set RMSE (original units): {ols_rmse:.6f} seconds")

# Print summary
print("\n" + "="*60)
print("FINAL RESULTS")
print("="*60)
print(f"Cross-Validation RMSE: {cv_mean_rmse:.6f} ± {cv_std_rmse:.6f} seconds")
print(f"Neural Network Test RMSE: {test_rmse:.6f} seconds")
print(f"Linear Baseline (OLS) Test RMSE: {ols_rmse:.6f} seconds")
print(f"\nImprovement over baseline: {((ols_rmse - test_rmse) / ols_rmse * 100):.2f}%")
print("="*60)

# ============================================================================
# Scatter plots: Predicted vs. Actual picking time
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Determine axis limits for consistency and perfect prediction diagonal
y_min = min(y_test_true_original.min(), y_test_pred_original.min(), y_test_pred_ols_original.min())
y_max = max(y_test_true_original.max(), y_test_pred_original.max(), y_test_pred_ols_original.max())
limits = [y_min, y_max]

# Neural Network scatter plot
axes[0].scatter(y_test_true_original, y_test_pred_original, alpha=0.6, s=50, edgecolors='black', linewidth=0.5)
axes[0].plot(limits, limits, 'r--', linewidth=2, label='Perfect Prediction')
axes[0].set_xlabel('Actual Picking Time (seconds)')
axes[0].set_ylabel('Predicted Picking Time (seconds)')
axes[0].set_title(f'Neural Network\nRMSE: {test_rmse:.4f} seconds')
axes[0].legend()
axes[0].grid(True, alpha=0.3)
axes[0].set_xlim(limits)
axes[0].set_ylim(limits)
axes[0].set_aspect('equal')

# Linear Baseline (OLS) scatter plot
axes[1].scatter(y_test_true_original, y_test_pred_ols_original, alpha=0.6, s=50, color='orange', edgecolors='black', linewidth=0.5)
axes[1].plot(limits, limits, 'r--', linewidth=2, label='Perfect Prediction')
axes[1].set_xlabel('Actual Picking Time (seconds)')
axes[1].set_ylabel('Predicted Picking Time (seconds)')
axes[1].set_title(f'Linear Baseline (OLS)\nRMSE: {ols_rmse:.4f} seconds')
axes[1].legend()
axes[1].grid(True, alpha=0.3)
axes[1].set_xlim(limits)
axes[1].set_ylim(limits)
axes[1].set_aspect('equal')

plt.tight_layout()
plt.savefig('predictions_vs_actual.png', dpi=300)
plt.show()
print("\nPredictions vs. actual plot saved as 'predictions_vs_actual.png'")

# ============================================================================
# Architecture Comparison: Compare networks with different depths via CV
# ============================================================================
print("\n" + "="*60)
print("ARCHITECTURE COMPARISON - CROSS-VALIDATION")
print("="*60)

# Define architectures to compare
architectures_to_compare = {
    '1 layer (32)': [32],
    '2 layers (32, 16)': [32, 16],
    '3 layers (32, 16, 8)': [32, 16, 8],
    '4 layers (32, 16, 8, 4)': [32, 16, 8, 4]
}

architecture_cv_results = {}

for arch_name, hidden_layers in architectures_to_compare.items():
    print(f"\n--- Testing: {arch_name} ---")
    
    fold_final_val_losses = []
    fold_mean_val_loss_curves = []
    
    for fold_idx, fold_loaders in enumerate(dataloaders_folds):
        # Initialize model with specified architecture
        model = PickingTimeNN(input_size, hidden_layers=hidden_layers)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()
        
        train_loader = fold_loaders['train_loader']
        val_loader = fold_loaders['val_loader']
        
        val_losses_fold = []
        
        for epoch in range(num_epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                y_pred = model(X_batch)
                loss = loss_fn(y_pred, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * X_batch.size(0)
            
            train_loss /= len(train_loader.dataset)
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    y_pred = model(X_batch)
                    loss = loss_fn(y_pred, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
            
            val_loss /= len(val_loader.dataset)
            val_losses_fold.append(val_loss)
        
        fold_final_val_losses.append(val_losses_fold[-1])
        fold_mean_val_loss_curves.append(np.array(val_losses_fold))
    
    # Compute cross-validation statistics
    mean_val_loss_curve = np.mean(fold_mean_val_loss_curves, axis=0)
    std_val_loss_curve = np.std(fold_mean_val_loss_curves, axis=0)
    cv_final_loss = np.mean(fold_final_val_losses)
    cv_std_loss = np.std(fold_final_val_losses)
    
    architecture_cv_results[arch_name] = {
        'mean_val_loss_curve': mean_val_loss_curve,
        'std_val_loss_curve': std_val_loss_curve,
        'cv_final_loss': cv_final_loss,
        'cv_std_loss': cv_std_loss
    }
    
    print(f"Fold losses: {[f'{x:.6f}' for x in fold_final_val_losses]}")
    print(f"Mean CV Final Validation Loss: {cv_final_loss:.6f} ± {cv_std_loss:.6f}")

# Plot mean validation loss curves for all architectures
fig, ax = plt.subplots(figsize=(12, 7))

colors = ['blue', 'green', 'red', 'purple']
for (arch_name, results), color in zip(architecture_cv_results.items(), colors):
    mean_loss = results['mean_val_loss_curve']
    std_loss = results['std_val_loss_curve']
    
    # Apply epsilon for log scale
    epsilon = 1e-10
    mean_loss = np.clip(mean_loss, epsilon, None)
    std_loss_lower = np.clip(mean_loss - std_loss, epsilon, None)
    std_loss_upper = np.clip(mean_loss + std_loss, epsilon, None)
    
    ax.plot(mean_loss, label=arch_name, linewidth=2.5, color=color)
    ax.fill_between(range(len(mean_loss)), std_loss_lower, std_loss_upper,
                     alpha=0.15, color=color)

ax.set_yscale('log')
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Validation Loss (log scale)', fontsize=12)
ax.set_title('Architecture Comparison: Mean CV Validation Loss Curves', fontsize=13)
ax.legend(fontsize=11, loc='best')
ax.grid(True, alpha=0.3, which='both')
plt.tight_layout()
plt.savefig('architecture_comparison_cv.png', dpi=300)
plt.show()
print("\nArchitecture comparison plot saved as 'architecture_comparison_cv.png'")

# Print architecture comparison summary
print("\n" + "="*60)
print("ARCHITECTURE COMPARISON SUMMARY")
print("="*60)
for arch_name, results in sorted(architecture_cv_results.items(), key=lambda x: x[1]['cv_final_loss']):
    print(f"{arch_name}: CV Loss = {results['cv_final_loss']:.6f} ± {results['cv_std_loss']:.6f}")
print("="*60)