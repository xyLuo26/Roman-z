import os
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler
from scipy.special import logsumexp

# ===================== Module-level Constants =====================
_LOG_2PI = 0.5 * math.log(2 * math.pi)

# ===================== Hyperparameters =====================
DATA_DIR = "./data"
TRAIN_FILE = os.path.join(DATA_DIR, "roman_train.dat")
VAL_FILE = os.path.join(DATA_DIR, "roman_validation.dat")
TEST_FILE = os.path.join(DATA_DIR, "roman_test25.dat")

out_path = "./roman_test25_lstm7.csv"
val_gmm_path = "./roman_val25_lstm7.csv"

FEATURE_COLS = [
    'flux_0', 'flux_err_0', 
    'flux_1', 'flux_err_1',
    'flux_2', 'flux_err_2',
    'flux_3', 'flux_err_3',
]

LABEL_COL = 'redshifts'
FEAT_DIM = 2

# LSTM Input: Each feature is a step in the sequence -> seq_len = num_features, feat_dim = 1
INPUT_DIM = len(FEATURE_COLS)   
SEQ_LEN = INPUT_DIM // FEAT_DIM
OUTPUT_DIM = 1  

# LSTM structure parameters
LSTM_HIDDEN_1 = 128
LSTM_HIDDEN_2 = 64
DENSE_1 = 256
DENSE_2 = 128

# MDN Parameters
N_COMPONENTS = 5  
LR = 1e-3
BATCH_SIZE = 128
EPOCHS = 1000
N_MODELS = 5  
DROPOUT_RATE = 0.15
EARLY_STOP_PATIENCE = 200
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GRAD_CLIP_NORM = 1.0  

# Record training statistics for each model
model_run_stats = [] 

# ===================== Data Loading & Preprocessing =====================
def load_data(file_path):
    df = pd.read_csv(file_path, sep=",")
    df = df.dropna(subset=FEATURE_COLS + [LABEL_COL]).reset_index(drop=True)
    X = df[FEATURE_COLS].values
    y = df[LABEL_COL].values
    obj_id = df['custom_ids'].values if 'custom_ids' in df.columns else None
    return X, y, obj_id

X_train, y_train, _ = load_data(TRAIN_FILE)
X_val, y_val, _ = load_data(VAL_FILE)
X_test, y_test, obj_id_test = load_data(TEST_FILE)

if obj_id_test is None:
    obj_id_test = np.arange(len(y_test))

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# ===================== Dataset Definition =====================
class RedshiftDataset(Dataset):
    def __init__(self, X, y):
        # Reshape 2D features [N, Features] into sequence format [N, Seq_Len, Feat_Dim]
        self.X = torch.tensor(X, dtype=torch.float32).reshape(-1, SEQ_LEN, FEAT_DIM)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

train_dataset = RedshiftDataset(X_train, y_train)
val_dataset = RedshiftDataset(X_val, y_val)
test_dataset = RedshiftDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                          num_workers=0, drop_last=False, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                        num_workers=0, pin_memory=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                         num_workers=0, pin_memory=True)

# ===================== LSTM + MDN Model =====================
class LSTMMDNRedshift(nn.Module):
    """
    LSTM-MDN Architecture:
      Input (seq_len, feat) -> BiLSTM(128) -> LayerNorm -> Dropout 
      -> BiLSTM(64) -> LayerNorm -> Dropout -> Flatten 
      -> Dense(256) -> LayerNorm -> Dropout -> Dense(128) -> LayerNorm -> Dropout 
      -> MDN Heads: pi (Softmax), mu (Linear), sigma (Exp)
    """
    def __init__(self, seq_len, feat_dim, n_components, output_dim=1,
                 lstm_hidden_1=128, lstm_hidden_2=64,
                 dense_1=256, dense_2=128, dropout_rate=0.15):
        super().__init__()
        self.n_components = n_components
        self.output_dim = output_dim
        self.seq_len = seq_len
        self.feat_dim = feat_dim

        # BiLSTM Layer 1
        self.lstm1 = nn.LSTM(
            input_size=feat_dim,
            hidden_size=lstm_hidden_1,
            batch_first=True,
            bidirectional=True,
        )
        self.ln1 = nn.LayerNorm(2 * lstm_hidden_1)
        self.drop1 = nn.Dropout(dropout_rate)

        # BiLSTM Layer 2
        self.lstm2 = nn.LSTM(
            input_size=2 * lstm_hidden_1,
            hidden_size=lstm_hidden_2,
            batch_first=True,
            bidirectional=True,
        )
        self.ln2 = nn.LayerNorm(2 * lstm_hidden_2)
        self.drop2 = nn.Dropout(dropout_rate)

        # Flatten dimension
        flat_dim = seq_len * 2 * lstm_hidden_2

        # Dense Layer 1
        self.fc1 = nn.Linear(flat_dim, dense_1)
        self.ln3 = nn.LayerNorm(dense_1)
        self.drop3 = nn.Dropout(dropout_rate)

        # Dense Layer 2
        self.fc2 = nn.Linear(dense_1, dense_2)
        self.ln4 = nn.LayerNorm(dense_2)
        self.drop4 = nn.Dropout(dropout_rate)

        # MDN Heads
        self.pi_head = nn.Linear(dense_2, n_components)
        self.mu_head = nn.Linear(dense_2, n_components * output_dim)
        self.sigma_head = nn.Linear(dense_2, n_components * output_dim)

    def forward(self, x):
        out, _ = self.lstm1(x)              
        out = self.ln1(out)
        out = self.drop1(out)

        out, _ = self.lstm2(out)            
        out = self.ln2(out)
        out = self.drop2(out)

        out = out.reshape(out.size(0), -1)  

        out = self.fc1(out)
        out = self.ln3(out)
        out = torch.relu(out)
        out = self.drop3(out)

        out = self.fc2(out)
        out = self.ln4(out)
        out = torch.relu(out)
        out = self.drop4(out)

        # MDN Outputs
        pi = torch.softmax(self.pi_head(out), dim=-1)  
        mu = self.mu_head(out).view(-1, self.n_components, self.output_dim)
        sigma = torch.exp(self.sigma_head(out)).view(-1, self.n_components, self.output_dim)
        sigma = torch.clamp(sigma, min=1e-6)  # Prevent sigma from becoming too small

        return pi, mu, sigma

# ===================== MDN Negative Log-Likelihood Loss =====================
class MDNLoss(nn.Module):
    def __init__(self, n_components, output_dim=1):
        super().__init__()
        self.n_components = n_components
        self.output_dim = output_dim
        
    def forward(self, pi, mu, sigma, y_true):
        # Expand y_true to compute against each Gaussian component
        y_true_exp = y_true.unsqueeze(1)  # [batch, 1, output_dim]
        
        eps = 1e-8
        sigma_safe = sigma + eps
        
        # Calculate log Gaussian probability
        log_gaussian = -_LOG_2PI - torch.log(sigma_safe) - 0.5 * ((y_true_exp - mu) / sigma_safe) ** 2
        
        if self.output_dim > 1:
            log_gaussian = log_gaussian.sum(dim=-1)  
        else:
            log_gaussian = log_gaussian.squeeze(-1)  
        
        log_pi = torch.log(pi.clamp(min=1e-8))
        
        # Log mixture probability using log-sum-exp trick for numerical stability
        log_mixture = torch.logsumexp(log_pi + log_gaussian, dim=-1)  
        
        nll = -log_mixture.mean()
        return nll

# ===================== Learning Rate Scheduler =====================
def get_scheduler(optimizer):
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=8, min_lr=1e-5
    )

# ===================== Single Model Training =====================
def train_single_model(train_loader, val_loader, model_idx):
    torch.manual_seed(42 + model_idx)
    np.random.seed(42 + model_idx)

    start_time = time.time()

    model = LSTMMDNRedshift(
        seq_len=SEQ_LEN,
        feat_dim=FEAT_DIM,
        n_components=N_COMPONENTS,
        output_dim=OUTPUT_DIM,
        lstm_hidden_1=LSTM_HIDDEN_1,
        lstm_hidden_2=LSTM_HIDDEN_2,
        dense_1=DENSE_1,
        dense_2=DENSE_2,
        dropout_rate=DROPOUT_RATE,
    ).to(DEVICE)
    
    criterion = MDNLoss(N_COMPONENTS, OUTPUT_DIM)  
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-6)
    scheduler = get_scheduler(optimizer)

    early_stop_counter = 0
    best_val_loss = float('inf')
    best_state = None
    actual_epochs = 0

    print(f"\n===== Training Model {model_idx+1}/{N_MODELS} (K={N_COMPONENTS}) =====")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for X, y in pbar:
            X, y = X.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            pi, mu, sigma = model(X)
            loss = criterion(pi, mu, sigma, y)  
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)
            optimizer.step()
            train_loss += loss.item() * X.size(0)
            pbar.set_postfix({"loss": f"{loss.item():.5f}"})

        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
                pi, mu, sigma = model(X)
                val_loss += criterion(pi, mu, sigma, y).item() * X.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = model.state_dict()
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            if early_stop_counter >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                actual_epochs = epoch + 1
                break

        actual_epochs = epoch + 1
        print(f"[{epoch+1}] train={train_loss:.5f} | val={val_loss:.5f} | best={best_val_loss:.5f}")

    end_time = time.time()
    elapsed_time = end_time - start_time
    minutes = int(elapsed_time // 60)
    seconds = int(elapsed_time % 60)

    model.load_state_dict(best_state)

    print(f"--- Model {model_idx+1} Completed ---")
    print(f"Time: {minutes} min {seconds} sec (Total {elapsed_time:.2f}s)")
    print(f"Actual Epochs: {actual_epochs}")
    print(f"Best Val Loss: {best_val_loss:.6f}")
    print("-" * 30)

    model_run_stats.append({
        "model_idx": model_idx + 1,
        "seed": 42 + model_idx,
        "elapsed_time": elapsed_time,
        "epochs": actual_epochs,
        "best_val_loss": best_val_loss
    })

    return model, best_val_loss

# ===================== Ensemble MDN Model =====================
class EnsembleMDN:
    def __init__(self, n_models):
        self.n_models = n_models
        self.models = []

    def fit(self):
        for i in range(self.n_models):
            m, loss = train_single_model(train_loader, val_loader, i)
            self.models.append(m)

    def get_distribution_params(self, X):
        """
        Get MDN distribution parameters.
        If multiple models exist, perform probability density space ensembling (Mixture of Mixtures).
        """
        X = torch.tensor(X, dtype=torch.float32).reshape(-1, SEQ_LEN, FEAT_DIM).to(DEVICE)
        
        all_pi = []
        all_mu = []
        all_sigma = []
        
        with torch.no_grad():
            for m in self.models:
                m.eval()
                pi, mu, sigma = m(X)
                all_pi.append(pi.cpu().numpy())
                all_mu.append(mu.squeeze(-1).cpu().numpy())
                all_sigma.append(sigma.squeeze(-1).cpu().numpy())
        
        if self.n_models > 1:
            N_samples = all_pi[0].shape[0]
            
            # Ensemble in probability density space (Mixture of Mixtures)
            # 1. Weights: divide by number of models
            pi_ens = np.stack(all_pi, axis=1) / self.n_models 
            pi_ens = pi_ens.reshape(N_samples, -1)            
            
            # 2. Means: flatten
            mu_ens = np.stack(all_mu, axis=1).reshape(N_samples, -1) 
            
            # 3. Standard deviations: flatten
            sigma_ens = np.stack(all_sigma, axis=1).reshape(N_samples, -1) 
            
            return pi_ens, mu_ens, sigma_ens
        else:
            return all_pi[0], all_mu[0], all_sigma[0]

# ===================== Vectorized Log-Likelihood =====================
def compute_log_likelihood(y_true, pi, mu, sigma):
    y = y_true[:, np.newaxis]          
    eps = 1e-8
    sigma_safe = sigma + eps
    
    log_gaussian = (-_LOG_2PI - np.log(sigma_safe) - 0.5 * ((y - mu) / sigma_safe) ** 2)
    log_pi = np.log(pi + eps)
    
    log_mixture = logsumexp(log_pi + log_gaussian, axis=1)
    return np.mean(log_mixture)

# ===================== Main Execution =====================
if __name__ == "__main__":
    print(f"Starting LSTM-MDN training (K={N_COMPONENTS} components)...")
    model = EnsembleMDN(N_MODELS)
    model.fit()

    # ================== Validation ==================
    print("\nEvaluating on validation set...")
    val_pi, val_mu, val_sigma = model.get_distribution_params(X_val)
    val_log_likelihood = compute_log_likelihood(y_val, val_pi, val_mu, val_sigma)
    print(f"Validation Average Log-Likelihood: {val_log_likelihood:.6f} (higher is better)")
    
    df_val_out = pd.DataFrame({"true_redshift": y_val})
    total_components = val_pi.shape[1] 
    
    for k in range(total_components):
        df_val_out[f"pi_{k}"] = val_pi[:, k]
        df_val_out[f"mu_{k}"] = val_mu[:, k]
        df_val_out[f"sigma_{k}"] = val_sigma[:, k]
        
    df_val_out.to_csv(val_gmm_path, index=False)
    print(f"Validation GMM parameters saved to {val_gmm_path} with {total_components} components.")

    # ================== Testing ==================
    print("\nGenerating test set predictions...")
    test_pi, test_mu, test_sigma = model.get_distribution_params(X_test)
    
    df_out = pd.DataFrame({
        "object_id": obj_id_test,
        "true_redshift": y_test
    })
    
    for k in range(total_components):
        df_out[f"pi_{k}"] = test_pi[:, k]
        df_out[f"mu_{k}"] = test_mu[:, k]
        df_out[f"sigma_{k}"] = test_sigma[:, k]
    
    df_out.to_csv(out_path, index=False)
    print(f"Training complete! Results saved to: {out_path}")
    print(f"Output file contains {len(df_out)} samples.")
    print(f"Each row includes: object_id, true_redshift, and {total_components} sets of Gaussian parameters (pi, mu, sigma).")

    # ================== Training Time Summary ==================
    print("\n" + "="*50)
    print("Model Training Time & Epoch Summary")
    print("="*50)
    
    total_time = 0
    total_epochs = 0
    
    model_run_stats.sort(key=lambda x: x["model_idx"])
    
    print(f"{'Model':<6} | {'Seed':<6} | {'Time (s)':<10} | {'Epochs':<10}")
    print("-" * 50)
    for stat in model_run_stats:
        print(f"{stat['model_idx']:<6} | {stat['seed']:<6} | {stat['elapsed_time']:<10.2f} | {stat['epochs']:<10}")
        total_time += stat["elapsed_time"]
        total_epochs += stat["epochs"]
    
    print("-" * 50)
    print(f"Total Training Time: {total_time/60:.2f} min ({total_time:.2f} s)")
    print(f"Total Epochs: {total_epochs}")
    print(f"Avg Time per Model: {total_time / len(model_run_stats):.2f} s")
    print(f"Avg Epochs per Model: {total_epochs / len(model_run_stats):.1f}")
    print("="*50)
