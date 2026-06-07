import os
import io
import zipfile
import base64
import pandas as pd
import streamlit as st
from PIL import Image

from predict import load_inference_assets, predict_speed

# Configure Streamlit page
st.set_page_config(
    page_title="Traffic Speed Predictor", 
    page_icon="🚦", 
    layout="wide"
)

# Custom CSS for aesthetics
st.markdown("""
    <style>
    .metric-card {
        background-color: #1e1e1e;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.5);
        text-align: center;
    }
    .metric-title {
        font-size: 18px;
        color: #a0a0a0;
        margin-bottom: 10px;
    }
    .metric-val {
        font-size: 32px;
        font-weight: bold;
        color: #00e5ff;
    }
    .speed-green { color: #00ff00; }
    .speed-orange { color: #ffa500; }
    .speed-red { color: #ff0000; }
    </style>
""", unsafe_allow_html=True)

# Paths and Assets
DATA_PATH = os.path.join("dataset", "traffic_dataset.csv")
PLOTS_DIR = os.path.join("output", "plots")
RESULTS_DIR = os.path.join("output", "results")

# Setup Navigation
st.sidebar.title("🚦 Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home / Overview", "📊 Data Visualization", "🤖 Model Performance", "🔮 Live Prediction", "📁 Download Results"])

# Check if model has been trained
model, f_scaler, t_scaler = load_inference_assets()

def get_image_base64(img_path):
    with open(img_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()

if page == "🏠 Home / Overview":
    st.title("Real-Time Traffic Speed Prediction 🏎️")
    st.subheader("Data Science & Machine Learning Pipeline")
    st.markdown("This project predicts the speed of traffic given varying circumstances such as traffic volume, weather, and time of day, using a custom PyTorch Neural Network.")
    
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        st.write("### Dataset Summary Stats")
        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Target Variable", "Speed (km/h)")
        
        st.write("### Raw Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
    else:
        st.warning("⚠️ Dataset not found. Please run `generate_dataset.py` inside your project directory.")

elif page == "📊 Data Visualization":
    st.title("📊 Data Visualization Gallery")
    if not os.path.exists(PLOTS_DIR) or len(os.listdir(PLOTS_DIR)) == 0:
        st.warning("⚠️ No plots found. Please run `train.py` to generate the plots.")
    else:
        st.markdown("Explore the generated relationships and metrics behind the dataset.")
        
        plot_files = sorted([f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')])
        
        # Display in 2 column grid
        cols = st.columns(2)
        for idx, file in enumerate(plot_files):
            col_idx = idx % 2
            img_path = os.path.join(PLOTS_DIR, file)
            with cols[col_idx]:
                img = Image.open(img_path)
                st.image(img, use_container_width=True)
                with st.expander(f"Description: {file}"):
                    st.write(f"Chart generated from training script. Evaluates '{file.replace('.png', '')}' characteristics.")

elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance Metrics")
    pred_path = os.path.join(RESULTS_DIR, "predictions.csv")
    if not os.path.exists(pred_path):
        st.warning("⚠️ No prediction results found. Ensure `train.py` ran successfully.")
    else:
        # Load predictions to estimate metrics
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        import numpy as np
        
        res_df = pd.read_csv(pred_path)
        y_true = res_df['Actual']
        y_pred = res_df['Predicted']
        
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        acc = r2 * 100
        
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-card"><div class="metric-title">MAE</div><div class="metric-val">{mae:.2f}</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><div class="metric-title">RMSE</div><div class="metric-val">{rmse:.2f}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><div class="metric-title">R² Score</div><div class="metric-val">{r2:.3f}</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-card"><div class="metric-title">Accuracy</div><div class="metric-val">{acc:.1f}%</div></div>', unsafe_allow_html=True)
        
        st.markdown("---")
        st.write("### Review Curves")
        c1, c2 = st.columns(2)
        curve1 = os.path.join(PLOTS_DIR, "03_loss_curve.png")
        curve2 = os.path.join(PLOTS_DIR, "04_actual_vs_predicted.png")
        if os.path.exists(curve1):
            c1.image(Image.open(curve1), caption="Training & Validation Loss", use_container_width=True)
        if os.path.exists(curve2):
            c2.image(Image.open(curve2), caption="Actual vs Predicted Snippet", use_container_width=True)

elif page == "🔮 Live Prediction":
    st.title("🔮 Live Prediction Console")
    if model is None:
        st.error("⚠️ Model artifacts missing. Run `train.py` first to train the network.")
    else:
        st.markdown("Tune the parameters below and test the PyTorch neural network live.")
        st.markdown("---")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Inputs")
            hour = st.slider("🕰️ Hour of Day (0-23)", min_value=0, max_value=23, value=12)
            days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
            day_idx = days.index(st.selectbox("📅 Day of Week", days))
            vol = st.slider("🚗 Traffic Volume (vehicles/hr)", 100, 2000, 500)
            temp = st.slider("🌡️ Temperature (°C)", 5.0, 42.0, 25.0)
            rain_raw = st.radio("🌧️ Rain?", ("No", "Yes"))
            rain = 1 if rain_raw == "Yes" else 0
            
            is_weekend = 1 if day_idx >= 5 else 0
            is_rush_hour = 1 if hour in [7, 8, 9, 17, 18, 19] else 0
            
            predict_btn = st.button("🚀 Predict Speed", use_container_width=True)
            
        with col2:
            st.subheader("Results")
            if predict_btn:
                # Features: hour, day_of_week, traffic_volume, temperature, rain, is_weekend, is_rush_hour
                feats = [hour, day_idx, vol, temp, rain, is_weekend, is_rush_hour]
                speed = predict_speed(feats, model, f_scaler, t_scaler)
                
                # Dynamic coloring
                if speed > 60:
                    color_class = "speed-green"
                    status = "Free Flow"
                elif speed >= 30:
                    color_class = "speed-orange"
                    status = "Moderate Traffic"
                else:
                    color_class = "speed-red"
                    status = "Congested"
                
                st.markdown(f'<div class="metric-card"><div class="metric-title">Predicted Speed</div><div class="metric-val {color_class}">{speed:.2f} km/h</div><div style="margin-top:10px;font-size:18px;color:#ccc;">Status: {status}</div></div>', unsafe_allow_html=True)
                
                # Small bar chart to summarize inputs
                st.markdown("#### Input Snapshot")
                snapshot_df = pd.DataFrame({
                    "Feature": ["Hour", "Day Index", "Volume", "Temp", "Rain", "Weekend", "Rush Hr"],
                    "Value": [hour, day_idx, vol, temp, rain, is_weekend, is_rush_hour]
                })
                st.bar_chart(snapshot_df.set_index("Feature"))

elif page == "📁 Download Results":
    st.title("📁 Download Exported Results")
    st.markdown("Download generated analytical artifacts below.")
    
    # Prediction CSV
    pred_path = os.path.join(RESULTS_DIR, "predictions.csv")
    if os.path.exists(pred_path):
        with open(pred_path, "rb") as f:
            st.download_button("🔽 Download predictions.csv", data=f, file_name="predictions.csv", mime="text/csv")
    else:
        st.warning("`predictions.csv` missing.")
        
    # Zip of plots
    if os.path.exists(PLOTS_DIR):
        st.write("---")
        st.write("### Plot Exports")
        
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for root, _, files in os.walk(PLOTS_DIR):
                for f in files:
                    if f.endswith('.png'):
                        z.write(os.path.join(root, f), arcname=f)
        
        st.download_button(
            label="🔽 Download All Plots (.zip)",
            data=zip_buffer.getvalue(),
            file_name="traffic_plots.zip",
            mime="application/zip"
        )
    else:
        st.warning("No plots available.")
