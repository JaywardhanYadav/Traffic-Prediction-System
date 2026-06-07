import os
import torch
import joblib
import numpy as np

from model import TrafficPredictorModel
from preprocess import get_features_and_target

MODEL_DIR = os.path.join("output", "model")

def load_inference_assets():
    """Loads the model and scalers for inference."""
    model_path = os.path.join(MODEL_DIR, "traffic_model.pth")
    feat_scaler_path = os.path.join(MODEL_DIR, "feature_scaler.pkl")
    tgt_scaler_path = os.path.join(MODEL_DIR, "target_scaler.pkl")
    
    if not (os.path.exists(model_path) and os.path.exists(feat_scaler_path) and os.path.exists(tgt_scaler_path)):
        return None, None, None
        
    features, _ = get_features_and_target()
    model = TrafficPredictorModel(input_dim=len(features))
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    
    feature_scaler = joblib.load(feat_scaler_path)
    target_scaler = joblib.load(tgt_scaler_path)
    
    return model, feature_scaler, target_scaler

def predict_speed(input_features, model, feature_scaler, target_scaler):
    """
    Predicts the speed given a raw list of features.
    Expected order: hour, day_of_week, traffic_volume, temperature, rain, is_weekend, is_rush_hour
    """
    arr = np.array(input_features).reshape(1, -1)
    
    # Scale inputs
    arr_scaled = feature_scaler.transform(arr)
    tnsr = torch.FloatTensor(arr_scaled)
    
    # Predict
    with torch.no_grad():
        out_scaled = model(tnsr).numpy()
        
    # Inverse transform
    speed = target_scaler.inverse_transform(out_scaled).flatten()[0]
    return speed
