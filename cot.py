import os
import json
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import euclidean_distances
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# === Consolidated generator ===
# It exposes evaluate_model_on_problems(model_name, num_problems, num_gpus, seed, verbose)
from src.data_generation_cot import evaluate_model_on_problems


# ----------------------------
# CONFIG
# ----------------------------
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
NUM_PROBLEMS = 100  # If you change this, a NEW data folder will be made
NUM_GPUS = max(1, torch.cuda.device_count())
SEED = 42
USE_PYTORCH_NORMALIZATION = True  # toggle between PyTorch or sklearn z-scoring
VERBOSE_GEN = True

# Stable experiment naming that bakes in num_problems so we never overwrite base data
if MODEL_NAME == "Qwen/Qwen2.5-7B-Instruct":
    temp_save_model_name = "qwen_7b_it"
elif MODEL_NAME == "Qwen/Qwen2.5-14B-Instruct":
    temp_save_model_name = "qwen_14b_it"
elif MODEL_NAME == "Qwen/Qwen2.5-32B-Instruct":
    temp_save_model_name = "qwen_32b_it"
else:
    temp_save_model_name = MODEL_NAME.replace("/", "_")

EXPERIMENT_NAME = f"{temp_save_model_name}_{NUM_PROBLEMS}_cot_comparison"
OUTPUT_DIR = f"data/cot/{EXPERIMENT_NAME}"
PLOTS_DIR = f"plots/{EXPERIMENT_NAME}"
META_PATH = os.path.join(OUTPUT_DIR, "meta.json")


def set_seeds(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ensure plot dir exists; plots should ALWAYS overwrite for quick iteration
os.makedirs(PLOTS_DIR, exist_ok=True)
set_seeds(SEED)


# ----------------------------
# PyTorch models (fixed for 9-way classification)
# ----------------------------
class LogisticRegressionPyTorch(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        # 9 classes → output size 9
        self.linear = nn.Linear(in_dim, 9)

    def forward(self, x):
        # Return logits with shape (N, 9)
        return self.linear(x)


class MLPPyTorch(nn.Module):
    def __init__(self, in_dim, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 9),
        )

    def forward(self, x):
        return self.net(x)


class ClassificationDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        # labels are 1..9 → 0..8
        self.y = torch.LongTensor([int(lbl) - 1 for lbl in y])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# ----------------------------
# Helpers: (de)normalization, training, plotting
# ----------------------------

def z_score_normalize_pytorch(X_train, X_other):
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_other_t = torch.tensor(X_other, dtype=torch.float32)
    mean = X_train_t.mean(dim=0, keepdim=True)
    std = X_train_t.std(dim=0, keepdim=True)
    X_train_n = (X_train_t - mean) / (std + 1e-8)
    X_other_n = (X_other_t - mean) / (std + 1e-8)
    return X_train_n.numpy(), X_other_n.numpy()


def train_torch_model(model, train_loader, val_loader, test_loader, *, epochs=30, lr=1e-3, task_name="", layer_idx=0):
    # Move whole model AFTER construction to a real device
    model = model.to(DEVICE)

    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_state = None
    best_val = -1.0
    patience = 10
    bad = 0

    train_accs, val_accs, train_losses = [], [], []

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        right = total = 0
        for xb, yb in train_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)

            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

            ep_loss += float(loss)
            pred = logits.argmax(1)
            right += (pred == yb).sum().item()
            total += yb.numel()
        tr_acc = (100.0 * right / max(1, total))
        tr_loss = ep_loss / max(1, len(train_loader))

        model.eval()
        vr = vt = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE, non_blocking=True)
                yb = yb.to(DEVICE, non_blocking=True)
                pred = model(xb).argmax(1)
                vr += (pred == yb).sum().item()
                vt += yb.numel()
        v_acc = (100.0 * vr / max(1, vt))

        train_accs.append(tr_acc)
        val_accs.append(v_acc)
        train_losses.append(tr_loss)

        if v_acc > best_val:
            best_val = v_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # test
    model.eval()
    ts_right = ts_total = 0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            pred = model(xb).argmax(1)
            ts_right += (pred == yb).sum().item()
            ts_total += yb.numel()
    test_acc = 100.0 * ts_right / max(1, ts_total)

    plot_training_curves(train_accs, val_accs, train_losses, test_acc, task_name, layer_idx, type(model).__name__)
    return model, test_acc / 100.0


def plot_training_curves(train_accs, val_accs, train_losses, test_acc, task, layer_idx, model_name):
    if len(train_accs) < 2:
        return
    plt.figure(figsize=(12, 4))
    xs = range(1, len(train_accs) + 1)
    # acc
    plt.subplot(1, 2, 1)
    plt.plot(xs, train_accs, label="Train Acc")
    plt.plot(xs, val_accs, label="Val Acc")
    plt.axhline(test_acc, linestyle="--", label=f"Test Acc {test_acc:.1f}%")
    plt.xlabel("Epoch"); plt.ylabel("Acc (%)"); plt.title(f"{task} L{layer_idx} {model_name}")
    plt.legend(); plt.grid(True, alpha=.3)
    # loss
    plt.subplot(1, 2, 2)
    plt.plot(xs, train_losses, label="Train Loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training Loss")
    plt.legend(); plt.grid(True, alpha=.3)
    out = os.path.join(PLOTS_DIR, f"{task.lower().replace(' ', '_')}_layer_{layer_idx}_{model_name.lower()}_curves.pdf")
    plt.tight_layout(); plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close()


# ----------------------------
# DATA CACHE (never overwrite generated data)
# ----------------------------

def have_full_cache(base_dir: str) -> bool:
    # minimally require labels & at least one layer file for both tasks
    needed = [
        os.path.join(base_dir, "direct", "labels.npy"),
        os.path.join(base_dir, "direct", "gt_labels.npy"),
        os.path.join(base_dir, "direct", "correctness.npy"),
        os.path.join(base_dir, "cot", "labels.npy"),
        os.path.join(base_dir, "cot", "gt_labels.npy"),
        os.path.join(base_dir, "cot", "correctness.npy"),
    ]
    if not all(os.path.exists(p) for p in needed):
        return False
    # check at least one X_layer exists in each
    def any_layer(d):
        return any(fn.startswith("X_layer_") for fn in os.listdir(d)) if os.path.exists(d) else False
    return any_layer(os.path.join(base_dir, "direct")) and any_layer(os.path.join(base_dir, "cot"))


def save_results_to_disk(results: dict, base_dir: str):
    os.makedirs(os.path.join(base_dir, "direct"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, "cot"), exist_ok=True)

    # meta
    meta = {
        "model_name": results.get("model_name"),
        "num_problems": results.get("num_problems"),
        "seed": SEED,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(base_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    for split in ("direct", "cot"):
        sect = results[split]
        np.save(os.path.join(base_dir, split, "labels.npy"), np.array(sect["predicted_labels"], dtype=np.int32))
        np.save(os.path.join(base_dir, split, "gt_labels.npy"), np.array(sect["ground_truth_labels"], dtype=np.int32))
        np.save(os.path.join(base_dir, split, "correctness.npy"), np.array(sect["correctness"], dtype=np.bool_))
        # layer reps
        for layer_idx, vecs in sect["layer_reps"].items():
            np.save(os.path.join(base_dir, split, f"X_layer_{int(layer_idx)}.npy"), np.array(vecs, dtype=np.float32))


def load_results_from_disk(base_dir: str):
    def load_split(split):
        labels = np.load(os.path.join(base_dir, split, "labels.npy"))
        gt = np.load(os.path.join(base_dir, split, "gt_labels.npy"))
        corr = np.load(os.path.join(base_dir, split, "correctness.npy"))
        X = {}
        for fn in os.listdir(os.path.join(base_dir, split)):
            if fn.startswith("X_layer_"):
                idx = int(fn.split("_")[2].split(".")[0])
                X[idx] = np.load(os.path.join(base_dir, split, fn))
        return X, labels, gt, corr
    dX, dlab, dgt, dc = load_split("direct")
    cX, clab, cgt, cc = load_split("cot")
    return (dX, dlab, dgt, dc, cX, clab, cgt, cc)


# ----------------------------
# ANALYSIS
# ----------------------------

def analyze_class_distribution(labels, task_name):
    labels = list(map(int, labels))
    total = len(labels)
    print(f"\n{task_name} Class Distribution (n={total})")
    counts = {i: labels.count(i) for i in range(1, 10)}
    for k in range(1, 10):
        pct = 100.0 * counts[k] / total if total else 0.0
        print(f"  {k}: {counts[k]:5d}  ({pct:5.1f}%)")
    return counts


def analyze_clusters_and_distances(X_test, y_test_llm, y_pred_log, y_pred_mlp, task_name, layer_idx):
    log_ok = (y_pred_log == y_test_llm)
    mlp_ok = (y_pred_mlp == y_test_llm)

    mask_lin = log_ok
    mask_nonlin = (~log_ok) & mlp_ok
    mask_both_wrong = (~log_ok) & (~mlp_ok)

    X_lin = X_test[mask_lin]
    X_nonlin = X_test[mask_nonlin]
    X_both = X_test[mask_both_wrong]

    res = {}
    if len(X_both) and len(X_lin):
        dists = euclidean_distances(X_both, X_lin)
        res['mean_dist_to_linear'] = float(dists.mean())
    if len(X_both) and len(X_nonlin):
        dists = euclidean_distances(X_both, X_nonlin)
        res['mean_dist_to_nonlinear'] = float(dists.mean())

    return res


def create_pca_visualization(X_test, y_test_llm, y_pred_log, y_pred_mlp, task_name, layer_idx):
    log_ok = (y_pred_log == y_test_llm)
    mlp_ok = (y_pred_mlp == y_test_llm)

    mask_lin = log_ok
    mask_nonlin = (~log_ok) & mlp_ok
    mask_both_wrong = (~log_ok) & (~mlp_ok)

    pca = PCA(n_components=2, random_state=SEED)
    X2 = pca.fit_transform(X_test)

    plt.figure(figsize=(10, 7))
    if np.any(mask_lin):
        plt.scatter(X2[mask_lin, 0], X2[mask_lin, 1], label=f"Linear ({mask_lin.sum()})", s=12)
    if np.any(mask_nonlin):
        plt.scatter(X2[mask_nonlin, 0], X2[mask_nonlin, 1], label=f"Non-linear ({mask_nonlin.sum()})", marker='s', s=12)
    if np.any(mask_both_wrong):
        plt.scatter(X2[mask_both_wrong, 0], X2[mask_both_wrong, 1], label=f"Both wrong ({mask_both_wrong.sum()})", marker='^', s=12)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    plt.title(f"{task_name} L{layer_idx} — PCA of categories")
    plt.legend(); plt.grid(True, alpha=.3)
    out = os.path.join(PLOTS_DIR, f"{task_name.lower().replace(' ', '_')}_layer_{layer_idx}_pca.pdf")
    plt.tight_layout(); plt.savefig(out, dpi=300, bbox_inches="tight"); plt.close()


# ----------------------------
# TRAINING LOOP PER LAYER
# ----------------------------

def train_and_eval_per_layer(layer_data: dict, labels, task_name: str):
    if not layer_data or len(labels) == 0:
        print(f"WARNING: No data for {task_name}; skipping.")
        return [], []

    labels = np.array(labels)
    acc_log, acc_mlp = [], []

    for layer_idx in tqdm(sorted(layer_data.keys()), desc=f"{task_name} layers"):
        X = np.array(layer_data[layer_idx])
        y = labels
        if len(X) < 32:
            acc_log.append(1/9)
            acc_mlp.append(1/9)
            continue

        try:
            X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
            X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=y_tmp)
        except ValueError:
            # fallback without stratify
            X_tmp, X_test, y_tmp, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
            X_train, X_val, y_train, y_val = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED)

        if USE_PYTORCH_NORMALIZATION:
            Xtr, Xv = z_score_normalize_pytorch(X_train, X_val)
            _, Xt = z_score_normalize_pytorch(X_train, X_test)
        else:
            sc = StandardScaler()
            Xtr = sc.fit_transform(X_train)
            Xv = sc.transform(X_val)
            Xt = sc.transform(X_test)

        ds_tr = ClassificationDataset(Xtr, y_train)
        ds_va = ClassificationDataset(Xv, y_val)
        ds_te = ClassificationDataset(Xt, y_test)

        pin = torch.cuda.is_available()
        bs = max(1, min(64, len(ds_tr)//4 or 16))
        tr = DataLoader(ds_tr, batch_size=bs, shuffle=True, pin_memory=pin)
        va = DataLoader(ds_va, batch_size=bs, shuffle=False, pin_memory=pin)
        te = DataLoader(ds_te, batch_size=bs, shuffle=False, pin_memory=pin)

        # Logistic (linear)
        logm = LogisticRegressionPyTorch(Xtr.shape[1])
        _, a_log = train_torch_model(logm, tr, va, te, epochs=12, lr=1e-2, task_name=task_name, layer_idx=layer_idx)
        acc_log.append(a_log)

        # MLP
        mlpm = MLPPyTorch(Xtr.shape[1], hidden_dim=128)
        _, a_mlp = train_torch_model(mlpm, tr, va, te, epochs=20, lr=1e-3, task_name=task_name, layer_idx=layer_idx)
        acc_mlp.append(a_mlp)

        # Cluster & PCA diagnostics on the test split
        with torch.no_grad():
            Xt_t = torch.tensor(Xt, dtype=torch.float32, device=DEVICE)
            y_log = logm(Xt_t).argmax(1).cpu().numpy() + 1
            y_mlp = mlpm(Xt_t).argmax(1).cpu().numpy() + 1
        _ = analyze_clusters_and_distances(Xt, y_test, y_log, y_mlp, task_name, layer_idx)
        create_pca_visualization(Xt, y_test, y_log, y_mlp, task_name, layer_idx)

    if acc_log:
        print(f"{task_name} — best Logistic: {max(acc_log):.3f} @ layer {int(np.argmax(acc_log))}")
    if acc_mlp:
        print(f"{task_name} — best MLP:      {max(acc_mlp):.3f} @ layer {int(np.argmax(acc_mlp))}")
    return acc_log, acc_mlp


# ----------------------------
# MAIN
# ----------------------------

def main():
    print("="*60)
    print("CoT vs Direct — linear vs nonlinear decoding")
    print(f"Model: {MODEL_NAME}")
    print(f"Problems: {NUM_PROBLEMS}")
    print(f"GPUs: {NUM_GPUS}")
    print("="*60)

    # 1) DATA: never overwrite base generations
    if have_full_cache(OUTPUT_DIR):
        print(f"Found cached data at {OUTPUT_DIR}; using it (will NOT overwrite).")
        (dX, dlab, dgt, dcorr, cX, clab, cgt, ccorr) = load_results_from_disk(OUTPUT_DIR)
    else:
        if os.path.exists(OUTPUT_DIR):
            # Folder exists but incomplete; to respect the 'do not overwrite' rule for generated data,
            # write into a NEW timestamped subfolder.
            stamp = time.strftime("%Y%m%d_%H%M%S")
            new_dir = f"{OUTPUT_DIR}__regen_{stamp}"
            print(f"Incomplete cache at {OUTPUT_DIR}. Writing NEW data to {new_dir}.")
            base_dir = new_dir
        else:
            base_dir = OUTPUT_DIR
        os.makedirs(base_dir, exist_ok=True)
        print("Generating new base data via evaluate_model_on_problems()…")
        results = evaluate_model_on_problems(
            model_name=MODEL_NAME,
            num_problems=NUM_PROBLEMS,
            num_gpus=NUM_GPUS,
            seed=SEED,
            verbose=VERBOSE_GEN,
        )
        breakpoint()
        save_results_to_disk(results, base_dir)
        (dX, dlab, dgt, dcorr, cX, clab, cgt, ccorr) = load_results_from_disk(base_dir)

    # 2) Quick sanity print
    print(f"Direct: layers={sorted(dX.keys())[:5]}…  n={len(dlab)}  exact_acc={results['direct']['exact_accuracy'] if 'results' in locals() else 'n/a'}")
    print(f"CoT:    layers={sorted(cX.keys())[:5]}…  n={len(clab)}  exact_acc={results['cot']['exact_accuracy'] if 'results' in locals() else 'n/a'}")

    # 3) Analyses
    analyze_class_distribution(dlab, "Direct (LLM first-digit)")
    analyze_class_distribution(clab, "CoT (LLM first-digit)")

    # 4) Train per layer (always overwrite plots)
    acc_log_direct, acc_mlp_direct = train_and_eval_per_layer(dX, dlab, "Direct")
    acc_log_cot, acc_mlp_cot = train_and_eval_per_layer(cX, clab, "Chain of Thought")

    # 5) Summary plot (always overwrite)
    if acc_log_direct and acc_log_cot:
        L = min(len(acc_log_direct), len(acc_log_cot))
        xs = np.arange(L)
        plt.figure(figsize=(12, 7))
        plt.plot(xs, acc_log_direct[:L], marker='o', label='Direct — Logistic')
        plt.plot(xs, acc_mlp_direct[:L], marker='s', label='Direct — MLP')
        plt.plot(xs, acc_log_cot[:L], marker='^', label='CoT — Logistic')
        plt.plot(xs, acc_mlp_cot[:L], marker='d', label='CoT — MLP')
        plt.axhline(1/9, linestyle='--', alpha=.6, label='Chance (11.1%)')
        plt.xlabel('Layer'); plt.ylabel('Accuracy'); plt.ylim(0, 1)
        plt.title(f"First-digit decoding across layers — {EXPERIMENT_NAME}")
        info = (
            f"Model: {MODEL_NAME}\n"
            f"Problems per condition: {NUM_PROBLEMS}\n"
            f"Device: {DEVICE}\n"
            f"Norm: {'PyTorch' if USE_PYTORCH_NORMALIZATION else 'sklearn'}\n"
            f"Seed: {SEED}"
        )
        plt.gca().text(0.02, 0.98, info, transform=plt.gca().transAxes, va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=.5))
        os.makedirs(PLOTS_DIR, exist_ok=True)
        plt.tight_layout(); plt.savefig(os.path.join(PLOTS_DIR, f"layerwise_accuracy_{EXPERIMENT_NAME}.pdf"), dpi=300, bbox_inches='tight'); plt.close()

    print("\nDone. Plots were overwritten as requested. Base data was preserved.")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print("Time taken:", time.time() - t0)





