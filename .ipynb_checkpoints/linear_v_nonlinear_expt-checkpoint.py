import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances
from collections import defaultdict
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')

# Import data generation function
from src.data_generation import generate_and_save_data

# ----------------------------
# CONFIG
# ----------------------------
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
NUM_PROMPTS = 1_000  # Changed from 50,000 to 200,000
SEED = 42
USE_PYTORCH_NORMALIZATION = True

if MODEL_NAME == "Qwen/Qwen2.5-7B-Instruct":
    temp_save_model_name = 'qwen_7b_it'
elif MODEL_NAME == "Qwen/Qwen2.5-14B-Instruct":
    temp_save_model_name = 'qwen_14b_it'
elif MODEL_NAME == "Qwen/Qwen2.5-32B-Instruct":
    temp_save_model_name = 'qwen_32b_it'
else:
    raise NameError('Model Not supported, update main script')
    
EXPERIMENT_NAME = f"{temp_save_model_name}_{NUM_PROMPTS}_balanced"
OUTPUT_DIR = f"data/math/{EXPERIMENT_NAME}"
PLOTS_DIR = f"plots/{EXPERIMENT_NAME}"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(PLOTS_DIR, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

# ----------------------------
# PYTORCH MODELS
# ----------------------------
def z_score_normalize_pytorch(X_train, X_test):
    """PyTorch implementation of z-score normalization"""
    X_train_tensor = torch.FloatTensor(X_train)
    X_test_tensor = torch.FloatTensor(X_test)
    
    train_mean = torch.mean(X_train_tensor, dim=0, keepdim=True)
    train_std = torch.std(X_train_tensor, dim=0, keepdim=True)
    
    X_train_normalized = (X_train_tensor - train_mean) / (train_std + 1e-8)
    X_test_normalized = (X_test_tensor - train_mean) / (train_std + 1e-8)
    
    return X_train_normalized.numpy(), X_test_normalized.numpy()

class LogisticRegressionPyTorch(nn.Module):
    def __init__(self, input_dim, num_classes=9):
        super(LogisticRegressionPyTorch, self).__init__()
        self.linear = nn.Linear(input_dim, num_classes)
        
    def forward(self, x):
        return self.linear(x)

class MLPPyTorch(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=9):
        super(MLPPyTorch, self).__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x):
        return self.layers(x)

class ClassificationDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor([label - 1 for label in y])  # Convert 1-9 to 0-8
        
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def train_pytorch_model(model, train_loader, val_loader, test_loader, epochs=100, lr=0.001, task_name="", layer_idx=0):
    """Train PyTorch model with standard cross-entropy loss."""
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    best_val_acc = 0
    patience = 15
    patience_counter = 0
    best_model_state = None
    
    train_accs = []
    val_accs = []
    train_losses = []
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += batch_y.size(0)
            train_correct += predicted.eq(batch_y).sum().item()
        
        train_acc = 100. * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                _, predicted = outputs.max(1)
                val_total += batch_y.size(0)
                val_correct += predicted.eq(batch_y).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        train_accs.append(train_acc)
        val_accs.append(val_acc)
        train_losses.append(avg_train_loss)
        
        if epoch > 10 and train_acc > val_acc + 30:
            print(f"    Warning: Potential overfitting detected at epoch {epoch+1} (Train: {train_acc:.1f}%, Val: {val_acc:.1f}%)")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"    Early stopping at epoch {epoch+1}")
            break
    
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # Final test evaluation
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            outputs = model(batch_X)
            _, predicted = outputs.max(1)
            test_total += batch_y.size(0)
            test_correct += predicted.eq(batch_y).sum().item()
    
    test_acc = 100. * test_correct / test_total
    
    plot_training_curves(train_accs, val_accs, train_losses, test_acc, task_name, layer_idx, type(model).__name__)
    
    return model, test_acc / 100.0, {'train_accs': train_accs, 'val_accs': val_accs, 'train_losses': train_losses}

def plot_training_curves(train_accs, val_accs, train_losses, test_acc, task_name, layer_idx, model_type):
    """Plot training and validation curves to detect overfitting."""
    if len(train_accs) < 2:
        return
        
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    epochs = range(1, len(train_accs) + 1)
    
    # Accuracy plot
    ax1.plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2)
    ax1.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
    ax1.axhline(y=test_acc, color='green', linestyle='--', label=f'Test Accuracy ({test_acc:.1f}%)', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_title(f'{task_name} Layer {layer_idx} - {model_type}\nAccuracy Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    if len(train_accs) > 10:
        final_gap = train_accs[-1] - val_accs[-1]
        if final_gap > 20:
            ax1.text(0.7, 0.1, f'Overfitting Alert!\nGap: {final_gap:.1f}%', 
                    transform=ax1.transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.7))
    
    # Loss plot
    ax2.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title(f'{task_name} Layer {layer_idx} - {model_type}\nTraining Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    filename = f"{PLOTS_DIR}/{task_name.lower()}_layer_{layer_idx}_{model_type.lower()}_training_curves.pdf"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()

# ----------------------------
# CLUSTERING AND ANALYSIS
# ----------------------------
def analyze_clusters_and_distances(X_test, y_test_llm, y_pred_log, y_pred_mlp, task_name, layer_idx):
    """Analyze clustering of linearly vs non-linearly encoded data."""
    log_correct = (y_pred_log == y_test_llm)
    mlp_correct = (y_pred_mlp == y_test_llm)
    
    linearly_encoded_mask = log_correct
    nonlinearly_encoded_mask = (~log_correct) & mlp_correct
    both_wrong_mask = (~log_correct) & (~mlp_correct)
    
    linearly_encoded_data = X_test[linearly_encoded_mask]
    nonlinearly_encoded_data = X_test[nonlinearly_encoded_mask]
    both_wrong_data = X_test[both_wrong_mask]
    
    print(f"\n{task_name} Layer {layer_idx} Clustering Analysis:")
    print(f"  Linearly encoded (Log correct): {len(linearly_encoded_data)} samples")
    print(f"  Non-linearly encoded (Log wrong, MLP correct): {len(nonlinearly_encoded_data)} samples")
    print(f"  Both wrong: {len(both_wrong_data)} samples")
    
    distance_results = {}
    
    if len(linearly_encoded_data) > 0 and len(nonlinearly_encoded_data) > 0 and len(both_wrong_data) > 0:
        linear_centroid = np.mean(linearly_encoded_data, axis=0)
        nonlinear_centroid = np.mean(nonlinearly_encoded_data, axis=0)
        
        distances_to_linear = euclidean_distances(both_wrong_data, linear_centroid.reshape(1, -1))
        distances_to_nonlinear = euclidean_distances(both_wrong_data, nonlinear_centroid.reshape(1, -1))
        
        distance_results = {
            'mean_dist_to_linear': np.mean(distances_to_linear),
            'mean_dist_to_nonlinear': np.mean(distances_to_nonlinear),
            'std_dist_to_linear': np.std(distances_to_linear),
            'std_dist_to_nonlinear': np.std(distances_to_nonlinear),
            'closer_to_linear_count': np.sum(distances_to_linear < distances_to_nonlinear),
            'closer_to_nonlinear_count': np.sum(distances_to_nonlinear < distances_to_linear),
            'total_both_wrong': len(both_wrong_data)
        }
        
        print(f"  Distance Analysis:")
        print(f"    Mean distance to linear centroid: {distance_results['mean_dist_to_linear']:.3f}")
        print(f"    Mean distance to non-linear centroid: {distance_results['mean_dist_to_nonlinear']:.3f}")
        print(f"    Both-wrong examples closer to linear: {distance_results['closer_to_linear_count']}")
        print(f"    Both-wrong examples closer to non-linear: {distance_results['closer_to_nonlinear_count']}")
    
    return distance_results, (linearly_encoded_mask, nonlinearly_encoded_mask, both_wrong_mask)

def create_pca_visualization(X_test, y_test_llm, y_pred_log, y_pred_mlp, task_name, layer_idx):
    """Create PCA plot showing different prediction categories."""
    log_correct = (y_pred_log == y_test_llm)
    mlp_correct = (y_pred_mlp == y_test_llm)
    
    linearly_encoded_mask = log_correct
    nonlinearly_encoded_mask = (~log_correct) & mlp_correct
    both_wrong_mask = (~log_correct) & (~mlp_correct)
    
    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(X_test)
    
    plt.figure(figsize=(12, 8))
    
    if np.any(linearly_encoded_mask):
        plt.scatter(X_pca[linearly_encoded_mask, 0], X_pca[linearly_encoded_mask, 1], 
                   c='blue', alpha=0.6, label=f'Linearly encoded ({np.sum(linearly_encoded_mask)})', 
                   marker='o', s=20)
    
    if np.any(nonlinearly_encoded_mask):
        plt.scatter(X_pca[nonlinearly_encoded_mask, 0], X_pca[nonlinearly_encoded_mask, 1], 
                   c='red', alpha=0.6, label=f'Non-linearly encoded ({np.sum(nonlinearly_encoded_mask)})', 
                   marker='s', s=20)
    
    if np.any(both_wrong_mask):
        plt.scatter(X_pca[both_wrong_mask, 0], X_pca[both_wrong_mask, 1], 
                   c='gray', alpha=0.6, label=f'Both wrong ({np.sum(both_wrong_mask)})', 
                   marker='^', s=20)
    
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
    plt.title(f'{task_name} Layer {layer_idx}: PCA of Prediction Categories\n'
              f'(Test Set, Total Variance: {pca.explained_variance_ratio_.sum():.1%})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/{task_name.lower()}_layer_{layer_idx}_pca_clusters.pdf", 
                dpi=300, bbox_inches='tight')
    plt.close()

def analyze_class_distribution(labels, task_name):
    """Analyze and print class distribution statistics."""
    class_counts = {i: labels.count(i) for i in range(1, 10)}
    total = len(labels)
    
    print(f"\n{task_name} Class Distribution Analysis:")
    print("=" * 40)
    print("Class | Count | Percentage | Imbalance Ratio")
    print("-" * 40)
    
    max_count = max(class_counts.values()) if class_counts.values() else 1
    
    for cls in range(1, 10):
        count = class_counts[cls]
        percentage = (count / total) * 100 if total > 0 else 0
        imbalance_ratio = max_count / count if count > 0 else float('inf')
        print(f"  {cls}   | {count:5d} | {percentage:8.2f}% | {imbalance_ratio:8.2f}x")
    
    if class_counts.values():
        min_count = min(count for count in class_counts.values() if count > 0)
        max_imbalance = max_count / min_count if min_count > 0 else float('inf')
        print(f"\nMax Imbalance Ratio: {max_imbalance:.2f}x")
        
        probs = [count/total for count in class_counts.values() if count > 0]
        entropy = -sum(p * np.log2(p) for p in probs if p > 0)
        max_entropy = np.log2(len([c for c in class_counts.values() if c > 0]))
        balance_score = entropy / max_entropy if max_entropy > 0 else 0
        print(f"Balance Score: {balance_score:.3f} (1.0 = perfectly balanced)")
    
    return class_counts

# ----------------------------
# DATA LOADING
# ----------------------------
def load_cached_data():
    """Load existing experiment data"""
    linear_data = {}
    linear_labels = np.load(f"{OUTPUT_DIR}/linear/labels.npy")
    linear_gt_labels = np.load(f"{OUTPUT_DIR}/linear/gt_labels.npy")
    linear_correctness = np.load(f"{OUTPUT_DIR}/linear/correctness.npy")
    
    layer_files = [f for f in os.listdir(f"{OUTPUT_DIR}/linear") if f.startswith('X_layer_')]
    for layer_file in layer_files:
        layer_idx = int(layer_file.split('_')[2].split('.')[0])
        linear_data[layer_idx] = np.load(f"{OUTPUT_DIR}/linear/{layer_file}")
    
    nonlinear_data = {}
    nonlinear_labels = np.load(f"{OUTPUT_DIR}/nonlinear/labels.npy")
    nonlinear_gt_labels = np.load(f"{OUTPUT_DIR}/nonlinear/gt_labels.npy")
    nonlinear_correctness = np.load(f"{OUTPUT_DIR}/nonlinear/correctness.npy")
    
    layer_files = [f for f in os.listdir(f"{OUTPUT_DIR}/nonlinear") if f.startswith('X_layer_')]
    for layer_file in layer_files:
        layer_idx = int(layer_file.split('_')[2].split('.')[0])
        nonlinear_data[layer_idx] = np.load(f"{OUTPUT_DIR}/nonlinear/{layer_file}")
    
    return (linear_data, linear_labels, linear_gt_labels, linear_correctness,
            nonlinear_data, nonlinear_labels, nonlinear_gt_labels, nonlinear_correctness)

# ----------------------------
# MAIN TRAINING FUNCTION
# ----------------------------
def train_and_eval_with_clustering(layer_data, labels, task_name, use_pytorch_normalization=False):
    print(f"\nTraining PyTorch classifiers for {task_name}...")
    print(f"Using {'PyTorch' if use_pytorch_normalization else 'sklearn'} z-score normalization")
    
    acc_logistic = []
    acc_mlp = []
    all_distance_results = {}

    for layer_idx in tqdm(sorted(layer_data.keys()), desc=f"Training {task_name}"):
        X = np.array(layer_data[layer_idx])
        y = np.array(labels)
        
        if len(X) < 20:
            acc_logistic.append(1/9)
            acc_mlp.append(1/9)
            continue
            
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.2, random_state=SEED, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.25, random_state=SEED, stratify=y_temp
        )
        
        if use_pytorch_normalization:
            X_train_scaled, X_val_scaled = z_score_normalize_pytorch(X_train, X_val)
            _, X_test_scaled = z_score_normalize_pytorch(X_train, X_test)
        else:
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            X_test_scaled = scaler.transform(X_test)
        
        train_dataset = ClassificationDataset(X_train_scaled, y_train)
        val_dataset = ClassificationDataset(X_val_scaled, y_val)
        test_dataset = ClassificationDataset(X_test_scaled, y_test)
        
        batch_size = min(16, len(train_dataset) // 4)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        input_dim = X_train_scaled.shape[1]
        
        # Train logistic regression
        try:
            log_model = LogisticRegressionPyTorch(input_dim, num_classes=9)
            log_model, log_acc, _ = train_pytorch_model(
                log_model, train_loader, val_loader, test_loader, 
                epochs=5, lr=0.01, task_name=task_name, layer_idx=layer_idx
            )
            acc_logistic.append(log_acc)
        except Exception as e:
            print(f"Logistic regression failed for layer {layer_idx}: {e}")
            acc_logistic.append(1/9)
            log_model = None

        # Train MLP
        try:
            mlp_model = MLPPyTorch(input_dim, hidden_dim=128, num_classes=9)
            mlp_model, mlp_acc, _ = train_pytorch_model(
                mlp_model, train_loader, val_loader, test_loader, 
                epochs=5, lr=0.001, task_name=task_name, layer_idx=layer_idx
            )
            acc_mlp.append(mlp_acc)
        except Exception as e:
            print(f"MLP failed for layer {layer_idx}: {e}")
            acc_mlp.append(1/9)
            mlp_model = None

        # Perform clustering analysis on test set
        if log_model is not None and mlp_model is not None:
            log_model.eval()
            mlp_model.eval()
            
            with torch.no_grad():
                X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
                
                log_outputs = log_model(X_test_tensor)
                y_pred_log_raw = log_outputs.argmax(dim=1).cpu().numpy()
                y_pred_log = y_pred_log_raw + 1  # Convert back to 1-9 labels
                
                mlp_outputs = mlp_model(X_test_tensor)
                y_pred_mlp_raw = mlp_outputs.argmax(dim=1).cpu().numpy()
                y_pred_mlp = y_pred_mlp_raw + 1  # Convert back to 1-9 labels
            
            distance_results, masks = analyze_clusters_and_distances(
                X_test_scaled, y_test, y_pred_log, y_pred_mlp, task_name, layer_idx
            )
            all_distance_results[layer_idx] = distance_results
            
            create_pca_visualization(
                X_test_scaled, y_test, y_pred_log, y_pred_mlp, task_name, layer_idx
            )

    print(f"{task_name} - Best Logistic Accuracy: {max(acc_logistic):.3f} at layer {acc_logistic.index(max(acc_logistic))}")
    print(f"{task_name} - Best MLP Accuracy: {max(acc_mlp):.3f} at layer {acc_mlp.index(max(acc_mlp))}")
    
    return acc_logistic, acc_mlp, all_distance_results

def main():
    """Main training function."""
    print("="*50)
    print("MATHEMATICAL INTERPRETABILITY TRAINING")
    print(f"EXPERIMENT: {EXPERIMENT_NAME}")
    print("="*50)
    
    # Generate data if it doesn't exist - with explicit parameters including batch_size=64
    if not os.path.exists(OUTPUT_DIR):
        print(f"\nGenerating data with {NUM_PROMPTS:,} examples using batch size 64...")
        generate_and_save_data(
            model_name=MODEL_NAME,
            num_prompts=NUM_PROMPTS,
            output_dir=OUTPUT_DIR,
            batch_size=64,  # Use batch size 64 as requested
            verbose=True,
            overwrite=False
        )
    else:
        print(f"\nData already exists at {OUTPUT_DIR}, loading cached data...")
    
    # Load data
    print("\nLoading data...")
    (linear_data, linear_labels, linear_gt_labels, linear_correctness,
     nonlinear_data, nonlinear_labels, nonlinear_gt_labels, nonlinear_correctness) = load_cached_data()
    
    # Convert to lists for analysis
    linear_labels = linear_labels.tolist() if hasattr(linear_labels, 'tolist') else linear_labels
    nonlinear_labels = nonlinear_labels.tolist() if hasattr(nonlinear_labels, 'tolist') else nonlinear_labels
    
    # Analyze class distributions
    analyze_class_distribution(linear_labels, "Linear Task (LLM Predictions)")
    analyze_class_distribution(nonlinear_labels, "Non-linear Task (LLM Predictions)")
    
    # Train models and perform clustering analysis
    print(f"\nTraining with Configuration:")
    print(f"  Experiment: {EXPERIMENT_NAME}")
    print(f"  Classes: 1-9 (excluding 0)")
    print(f"  Total Examples: {NUM_PROMPTS:,}")
    
    linear_acc_log, linear_acc_mlp, linear_distances = train_and_eval_with_clustering(
        linear_data, linear_labels, "Linear", use_pytorch_normalization=USE_PYTORCH_NORMALIZATION
    )
    
    nl_acc_log, nl_acc_mlp, nl_distances = train_and_eval_with_clustering(
        nonlinear_data, nonlinear_labels, "Non-linear", use_pytorch_normalization=USE_PYTORCH_NORMALIZATION
    )
    
    # Generate final plots
    print("\nGenerating plots...")
    
    # Main accuracy plot
    plt.figure(figsize=(12, 8))
    layer_indices = range(len(linear_acc_log))

    plt.plot(layer_indices, linear_acc_log, label="Linear (Add/Sub) - Logistic", marker='o', linewidth=2, markersize=4)
    plt.plot(layer_indices, linear_acc_mlp, label="Linear (Add/Sub) - MLP", marker='s', linewidth=2, markersize=4)
    plt.plot(layer_indices, nl_acc_log, label="Non-linear (Powers/Logs/etc) - Logistic", marker='^', linewidth=2, markersize=4)
    plt.plot(layer_indices, nl_acc_mlp, label="Non-linear (Powers/Logs/etc) - MLP", marker='d', linewidth=2, markersize=4)
    plt.axhline(y=1/9, color='red', linestyle='--', alpha=0.7, label='Random chance (11.1%)')

    plt.xlabel("Layer Index", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.title(f"First Digit Prediction Accuracy Across Layers\n(Experiment: {EXPERIMENT_NAME}, Classes: 1-9)", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)

    normalization_info = "PyTorch" if USE_PYTORCH_NORMALIZATION else "sklearn StandardScaler"
    textstr = f'Experiment: {EXPERIMENT_NAME}\nDataset Size: {NUM_PROMPTS:,} per task\nDevice: {device}\nNormalization: Z-score ({normalization_info})\nLoss: Cross Entropy\nBalanced Generation: YES\nClasses: 1-9 (excluding 0)'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.gca().text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=9,
                   verticalalignment='top', bbox=props)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/layerwise_accuracy_{EXPERIMENT_NAME}.pdf", dpi=300, bbox_inches='tight')
    plt.close()

    # Distance analysis summary plot
    if linear_distances or nl_distances:
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # Linear distance analysis
        if linear_distances:
            layers = sorted(linear_distances.keys())
            distances_to_linear = [linear_distances[l].get('mean_dist_to_linear', 0) for l in layers]
            distances_to_nonlinear = [linear_distances[l].get('mean_dist_to_nonlinear', 0) for l in layers]
            
            ax1.plot(layers, distances_to_linear, 'b-o', label='To Linear Centroid')
            ax1.plot(layers, distances_to_nonlinear, 'r-s', label='To Non-linear Centroid')
            ax1.set_title('Linear (Add/Sub): Mean Distances from "Both Wrong" Examples')
            ax1.set_xlabel('Layer')
            ax1.set_ylabel('Mean Distance')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            closer_to_linear = [linear_distances[l].get('closer_to_linear_count', 0) for l in layers]
            closer_to_nonlinear = [linear_distances[l].get('closer_to_nonlinear_count', 0) for l in layers]
            
            ax2.plot(layers, closer_to_linear, 'b-o', label='Closer to Linear')
            ax2.plot(layers, closer_to_nonlinear, 'r-s', label='Closer to Non-linear')
            ax2.set_title('Linear (Add/Sub): "Both Wrong" Examples Proximity')
            ax2.set_xlabel('Layer')
            ax2.set_ylabel('Count')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # Non-linear distance analysis
        if nl_distances:
            layers = sorted(nl_distances.keys())
            distances_to_linear = [nl_distances[l].get('mean_dist_to_linear', 0) for l in layers]
            distances_to_nonlinear = [nl_distances[l].get('mean_dist_to_nonlinear', 0) for l in layers]
            
            ax3.plot(layers, distances_to_linear, 'b-o', label='To Linear Centroid')
            ax3.plot(layers, distances_to_nonlinear, 'r-s', label='To Non-linear Centroid')
            ax3.set_title('Non-linear (Powers/Logs/etc): Mean Distances from "Both Wrong" Examples')
            ax3.set_xlabel('Layer')
            ax3.set_ylabel('Mean Distance')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            closer_to_linear = [nl_distances[l].get('closer_to_linear_count', 0) for l in layers]
            closer_to_nonlinear = [nl_distances[l].get('closer_to_nonlinear_count', 0) for l in layers]
            
            ax4.plot(layers, closer_to_linear, 'b-o', label='Closer to Linear')
            ax4.plot(layers, closer_to_nonlinear, 'r-s', label='Closer to Non-linear')
            ax4.set_title('Non-linear (Powers/Logs/etc): "Both Wrong" Examples Proximity')
            ax4.set_xlabel('Layer')
            ax4.set_ylabel('Count')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{PLOTS_DIR}/distance_analysis_{EXPERIMENT_NAME}.pdf", dpi=300, bbox_inches='tight')
        plt.close()

    print(f"\nAnalysis complete for experiment: {EXPERIMENT_NAME}")
    print(f"Results saved to {OUTPUT_DIR}")
    print(f"Plots saved to {PLOTS_DIR}")

if __name__ == "__main__":
    main()