import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

def record_live_video(duration=9, filename="live_input.mp4"):
    print(f"[INFO] Recording live video for {duration} seconds...")
    cap = cv2.VideoCapture(0)
    width = int(cap.get(3))
    height = int(cap.get(4))
    fps = 30
    total_frames = duration * fps

    out = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frame_count = 0
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    while cap.isOpened() and frame_count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_y = y + int(0.15 * h)
            roi_h = int(0.2 * h)
            roi_x = x + int(0.25 * w)
            roi_w = int(0.5 * w)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)  # Full face
            cv2.rectangle(frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (0, 255, 0), 2)  # Forehead
            break

        out.write(frame)
        cv2.imshow("Recording (Press Q to stop)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        frame_count += 1

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("[INFO] Recording complete.")

def get_lab_signals(video_path, duration=9):
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(duration * fps)

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    l_face, a_face, b_face = [], [], []
    l_forehead, a_forehead, b_forehead = [], [], []
    count = 0

    while cap.isOpened() and count < total_frames:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]
            if face.size != 0:
                lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l_face.append(np.mean(l))
                a_face.append(np.mean(a))
                b_face.append(np.mean(b))

            roi_y = y + int(0.15 * h)
            roi_h = int(0.2 * h)
            roi_x = x + int(0.25 * w)
            roi_w = int(0.5 * w)
            forehead = frame[roi_y:roi_y+roi_h, roi_x:roi_x+roi_w]
            if forehead.size != 0:
                lab = cv2.cvtColor(forehead, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l_forehead.append(np.mean(l))
                a_forehead.append(np.mean(a))
                b_forehead.append(np.mean(b))
            break

        count += 1

    cap.release()

    return {
        'fps': fps,
        'faceL': np.mean(l_face) if l_face else 0,
        'faceA': np.mean(a_face) if a_face else 0,
        'faceB': np.mean(b_face) if b_face else 0,
        'foreL': np.mean(l_forehead) if l_forehead else 0,
        'foreA': np.mean(a_forehead) if a_forehead else 0,
        'foreB': np.mean(b_forehead) if b_forehead else 0,
        'pulse': np.array([l_forehead, a_forehead, b_forehead])
    }

def extract_pulse_signal(lab_signals):
    if lab_signals.shape[1] == 0:
        raise ValueError("No valid LAB signal found.")
    pca = PCA(n_components=1)
    pulse_signal = pca.fit_transform(lab_signals.T).flatten()
    return pulse_signal

def estimate_heart_rate(signal, fps):
    n = len(signal)
    freqs = fftfreq(n, d=1/fps)
    fft_values = np.abs(fft(signal))
    mask = (freqs >= 0.8) & (freqs <= 3.0)
    if np.sum(mask) == 0:
        raise ValueError("No valid peaks in HR range.")
    peak_freq = freqs[mask][np.argmax(fft_values[mask])]
    return round(peak_freq * 60, 2)

def plot_prediction_metrics(metrics_dict):
    plt.figure(figsize=(12, 6))
    colors = ['blue', 'orange', 'green', 'red']
    
    for i, (model_name, metrics) in enumerate(metrics_dict.items()):
        plt.subplot(1, 2, 1)
        bars = plt.bar(np.arange(len(metrics)) + i*0.2, metrics[:4], width=0.2, color=colors[i], label=model_name)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f'{yval:.2f}', ha='center')
        
        plt.subplot(1, 2, 2)
        plt.bar(i, metrics[-1]*100, color=colors[i], label=model_name)
        plt.text(i, metrics[-1]*100 + 1, f'{metrics[-1]*100:.2f}%', ha='center')
    
    plt.subplot(1, 2, 1)
    plt.xticks(np.arange(4) + 0.2, ['MAE', 'MSE', 'RMSE', 'R²'])
    plt.title("Model Performance Metrics")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    plt.subplot(1, 2, 2)
    plt.title("R² Score Comparison")
    plt.ylabel("Score (%)")
    plt.xticks([])
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.show()

def preprocess_data(df):
    # Clean column names
    df.columns = df.columns.str.strip()
    
    # Handle missing values
    df = df.dropna(subset=['rPPG'])
    
    # Remove rows with invalid heart rates
    df = df[(df['rPPG'] > 40) & (df['rPPG'] < 200)]
    
    # Convert gender to numerical values
    df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
    
    # Feature selection
    features = ['AppHR', 'frameRate', 'Age', 'Gender',
                'FaceL', 'FaceA', 'FaceB', 'ForeheadL', 'ForeheadA', 'ForeheadB']
    
    # Fill missing values with median
    imputer = SimpleImputer(strategy='median')
    for col in features:
        if col not in df.columns:
            df[col] = 0
        df[col] = imputer.fit_transform(df[[col]])
    
    # Remove outliers using IQR method - CORRECTED
    Q1 = df[features].quantile(0.25)
    Q3 = df[features].quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((df[features] < (Q1 - 1.5 * IQR)) | (df[features] > (Q3 + 1.5 * IQR))).any(axis=1)
    df = df[mask]
    
    X = df[features]
    y = df['rPPG']
    
    return X, y

def train_models(X, y):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Initialize models
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    }
    
    metrics_dict = {}
    
    for name, model in models.items():
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_test, y_pred)
        
        metrics_dict[name] = [mae, mse, rmse, r2]
        
        print(f"\n{name} Performance Metrics:")
        print(f"MAE: {mae:.2f}, MSE: {mse:.2f}, RMSE: {rmse:.2f}, R²: {r2 * 100:.2f}%")
    
    # Plot metrics comparison
    plot_prediction_metrics(metrics_dict)
    
    # Return the best model based on R2 score
    best_model_name = max(metrics_dict, key=lambda k: metrics_dict[k][-1])
    best_model = models[best_model_name]
    
    return best_model, scaler

def run_pipeline(video_path, age, gender, app_hr):
    data = get_lab_signals(video_path)
    pulse = data['pulse']
    fps = data['fps']

    try:
        signal = extract_pulse_signal(pulse)
        signal_hr = estimate_heart_rate(signal, fps)
        print(f"[Signal-Based HR] Estimated HR: {signal_hr} bpm")
        plt.figure(figsize=(10, 4))
        plt.plot(signal)
        plt.title("Extracted Pulse Signal")
        plt.xlabel("Frame")
        plt.ylabel("Amplitude")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"[ERROR] Signal-based HR failed: {e}")
        signal_hr = None

    # Load and preprocess data
    df = pd.read_excel("data.xlsx")
    X, y = preprocess_data(df)
    
    # Train models and get the best one
    model, scaler = train_models(X, y)

    # Prepare user data
    user_features = pd.DataFrame([[
        app_hr, fps, age, 0 if gender.lower() == 'male' else 1,
        data['faceL'], data['faceA'], data['faceB'],
        data['foreL'], data['foreA'], data['foreB']
    ]], columns=X.columns)

    scaled_input = scaler.transform(user_features)
    model_hr = model.predict(scaled_input)[0]
    print(f"\n[ML Model HR] Predicted HR: {model_hr:.2f} bpm")

if __name__ == "__main__":
    print("\nReal-Time Heart Rate Estimator\n")
    try:
        age = int(input("Enter your age: "))
        gender = input("Gender (Male/Female): ").strip()
        app_hr = int(input("Enter approx. heart rate (bpm): "))
        filename = "live_input.mp4"
        record_live_video(9, filename)
        run_pipeline(filename, age, gender, app_hr)
    except Exception as e:
        print(f"Error: {e}")
        # print(df)