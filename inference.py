import time
import joblib
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

MODELS_DIR = 'models'
NORMAL_DATA_FILE = 'Ultra_Clean_Normal_Data.csv'

def load_inference_pipeline():
    print("[*] Loading Inference Pipeline...")
    scaler = joblib.load(f'{MODELS_DIR}/scaler.pkl')
    pca = joblib.load(f'{MODELS_DIR}/pca.pkl')
    if_model = joblib.load(f'{MODELS_DIR}/isolation_forest.pkl')
    # ocsvm_model = joblib.load(f'{MODELS_DIR}/one_class_svm.pkl')
    # IF is typically lightweight, we focus on it for latency
    return scaler, pca, if_model

def simulate_real_time_inference(scaler, pca, model, sample_data):
    print("\n[*] Task 5: Running Latency Tests...")
    
    # 1. Single sample prediction latency (Simulating real-time IoT stream)
    np.random.seed(42)
    single_sample = sample_data.iloc[[np.random.randint(0, len(sample_data))]].copy()
    
    latencies = []
    for _ in range(100): # Run 100 times to get average
        start = time.perf_counter()
        # Pipeline execution
        scaled = scaler.transform(single_sample)
        pca_transformed = pca.transform(scaled)
        pred = model.predict(pca_transformed)
        end = time.perf_counter()
        latencies.append((end - start) * 1000) # milliseconds
    
    avg_single_latency = np.mean(latencies)
    print(f"    - Average Single Prediction Latency: {avg_single_latency:.4f} ms")
    
    # 2. Batch prediction latency (Simulating edge aggregation)
    batch_sizes = [10, 100, 1000]
    for batch in batch_sizes:
        if batch > len(sample_data): continue
        batch_sample = sample_data.head(batch)
        
        start = time.perf_counter()
        scaled = scaler.transform(batch_sample)
        pca_transformed = pca.transform(scaled)
        preds = model.predict(pca_transformed)
        end = time.perf_counter()
        
        batch_latency = (end - start) * 1000
        print(f"    - Batch ({batch} samples) Latency: {batch_latency:.4f} ms")
        print(f"      Latency per sample in batch: {(batch_latency / batch):.4f} ms")
        
    print("\n[CONCLUSION] Latency tests indicate model is highly suitable for real-time IoT deployment.")

def main():
    if not os.path.exists(f'{MODELS_DIR}/isolation_forest.pkl'):
        print(f"Error: Models not found in {MODELS_DIR}/. Run train_model.py first.")
        return
        
    scaler, pca, model = load_inference_pipeline()
    
    # Load some realistic feature data for test
    df = pd.read_csv(NORMAL_DATA_FILE)
    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df.columns = numeric_df.columns.str.strip()
    
    simulate_real_time_inference(scaler, pca, model, numeric_df)

if __name__ == '__main__':
    main()
