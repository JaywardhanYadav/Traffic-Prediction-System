# Real-Time Traffic Speed Prediction 🚦

Complete Data Science & Machine Learning project utilizing PyTorch and Streamlit. This project predicts real-time traffic speeds by generating a realistic synthetic dataset and feeding it through a multi-layer PyTorch neural network.

## 🌟 Features
- **Data Generation:** Procedurally generates a realistic dataset simulating traffic hours, limits, volume, and conditions.
- **Deep Learning:** Uses PyTorch (Feedforward Neural Net) with Dropout and Batch Normalization.
- **Data Visualization & Analytics:** Exports 8 high-quality plots directly to PNG depicting variables like regression correlations and error distribution.
- **Interactive UI:** Leverages Streamlit for a 5-page functional application including statistical overviews and a live inference sandbox.

## 🛠 Tech Stack
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) 
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-%23FF4B4B.svg?style=for-the-badge&logo=Streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)

## ⚡ How to Run
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate synthetic data:
   ```bash
   python generate_dataset.py
   ```
3. Train the model:
   ```bash
   python train.py
   ```
4. Run the Streamlit Dashboard:
   ```bash
   streamlit run app.py
   ```

## 📁 Project Structure
```
traffic_prediction/
├── app.py                  # Streamlit UI
├── model.py                # PyTorch neural logic
├── train.py                # Training / plotting logic
├── predict.py              # Extracted inference logic
├── preprocess.py           # Shared statics/helpers
├── generate_dataset.py     # Data builder
├── dataset/                # Raw inputs
└── output/                 # Exported charts and checkpoints
```
.\venv\Scripts\activate
streamlit run app.py
