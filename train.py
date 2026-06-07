import os
import shutil
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from model import TrafficPredictorModel
from preprocess import get_features_and_target

# Define paths
DATA_PATH = os.path.join("dataset", "traffic_dataset.csv")
OUTPUT_DIR = "output"
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

def setup_directories():
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(PLOTS_DIR)
    os.makedirs(MODEL_DIR)
    os.makedirs(RESULTS_DIR)

def train_model():
    setup_directories()
    
    # 1. Load Data
    print("Loading data...")
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Please run generate_dataset.py first.")
    
    df = pd.read_csv(DATA_PATH)
    features, target_col = get_features_and_target()
    
    X = df[features].values
    y = df[target_col].values.reshape(-1, 1)

    # 2. Scaling
    print("Scaling features and target...")
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    
    X_scaled = feature_scaler.fit_transform(X)
    y_scaled = target_scaler.fit_transform(y)
    
    joblib.dump(feature_scaler, os.path.join(MODEL_DIR, "feature_scaler.pkl"))
    joblib.dump(target_scaler, os.path.join(MODEL_DIR, "target_scaler.pkl"))

    # 3. Data Split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train)
    X_test_t = torch.FloatTensor(X_test)
    y_test_t = torch.FloatTensor(y_test)

    # 4. Model, Optimizer, Scheduler
    print("Initializing model...")
    model = TrafficPredictorModel(input_dim=len(features))
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)

    # 5. Training Loop
    epochs = 200
    patience = 20
    best_loss = float('inf')
    early_stop_counter = 0
    
    train_losses = []
    val_losses = []
    
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(X_train_t)
        loss = criterion(out, y_train_t)
        loss.backward()
        optimizer.step()
        
        model.eval()
        with torch.no_grad():
            val_out = model(X_test_t)
            val_loss = criterion(val_out, y_test_t)
            
        scheduler.step(val_loss)
        
        train_losses.append(loss.item())
        val_losses.append(val_loss.item())
        
        if val_loss.item() < best_loss:
            best_loss = val_loss.item()
            torch.save(model.state_dict(), os.path.join(MODEL_DIR, "traffic_model.pth"))
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            
        if early_stop_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss.item():.4f}")

    # 6. Evaluation
    print("Evaluating model...")
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "traffic_model.pth")))
    model.eval()
    with torch.no_grad():
        preds_scaled = model(X_test_t).numpy()
        
    preds = target_scaler.inverse_transform(preds_scaled).flatten()
    actuals = target_scaler.inverse_transform(y_test_t.numpy()).flatten()
    
    mae = mean_absolute_error(actuals, preds)
    rmse = np.sqrt(mean_squared_error(actuals, preds))
    r2 = r2_score(actuals, preds)
    accuracy = r2 * 100
    
    # Generate and Save Plots
    print("Generating plots...")
    plt.style.use('dark_background')
    
    # 01. Feature Distributions
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.suptitle("Feature Distributions")
    axes = axes.ravel()
    for idx, col in enumerate(features):
        sns.histplot(df[col], ax=axes[idx], color='cyan', bins=20)
        axes[idx].set_title(col)
    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "01_feature_distributions.png"), dpi=150)
    plt.close()
    
    # 02. Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[features + [target_col]].corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_correlation_heatmap.png"), dpi=150)
    plt.close()

    # 03. Loss Curve
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="Train Loss", color='cyan')
    plt.plot(val_losses, label="Val Loss", color='magenta')
    plt.legend()
    plt.title("Training and Validation Loss Curve")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "03_loss_curve.png"), dpi=150)
    plt.close()

    # 04. Actual vs Predicted (first 100 samples)
    plt.figure(figsize=(12, 5))
    plt.plot(actuals[:100], label="Actual", color='cyan', marker='o', alpha=0.7)
    plt.plot(preds[:100], label="Predicted", color='magenta', linestyle='dashed', marker='x', alpha=0.7)
    plt.legend()
    plt.title("Actual vs Predicted Speed (First 100 Test Samples)")
    plt.xlabel("Sample Index")
    plt.ylabel("Speed (km/h)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "04_actual_vs_predicted.png"), dpi=150)
    plt.close()

    # 05. Residual Plot
    residuals = actuals - preds
    plt.figure(figsize=(8, 5))
    plt.scatter(preds, residuals, color='yellow', alpha=0.5)
    plt.axhline(0, color='white', linestyle='dashed')
    plt.title("Residual Plot")
    plt.xlabel("Predicted Speed")
    plt.ylabel("Residuals")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "05_residual_plot.png"), dpi=150)
    plt.close()

    # 06. Error Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(residuals, kde=True, color='red', bins=30)
    plt.title("Prediction Error Distribution")
    plt.xlabel("Error")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "06_error_distribution.png"), dpi=150)
    plt.close()

    # 07. Traffic Volume vs Speed
    plt.figure(figsize=(8, 5))
    sns.regplot(x=df['traffic_volume'], y=df['speed'], scatter_kws={'alpha':0.3, 'color':'cyan'}, line_kws={'color':'magenta'})
    plt.title("Traffic Volume vs Speed")
    plt.xlabel("Traffic Volume")
    plt.ylabel("Speed")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "07_traffic_volume_vs_speed.png"), dpi=150)
    plt.close()

    # 08. Temperature vs Speed
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=df['temperature'], y=df['speed'], hue=df['rain'], palette='viridis', alpha=0.5)
    plt.title("Temperature vs Speed (Colored by Rain)")
    plt.xlabel("Temperature")
    plt.ylabel("Speed")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "08_temperature_vs_speed.png"), dpi=150)
    plt.close()
    
    # Save Predictions CSV
    res_df = pd.DataFrame({"Actual": actuals, "Predicted": preds, "Error": residuals})
    res_df.to_csv(os.path.join(RESULTS_DIR, "predictions.csv"), index=False)

    print("\n" + "="*40)
    print("         FINAL MODEL SUMMARY STATS")
    print("="*40)
    print(f"MAE:       {mae:.4f}")
    print(f"RMSE:      {rmse:.4f}")
    print(f"R² Score:  {r2:.4f}")
    print(f"Accuracy:  {accuracy:.2f} %")
    print("="*40)
    print("\nAll artifacts, plots, and models saved successfully!")

if __name__ == "__main__":
    train_model()
