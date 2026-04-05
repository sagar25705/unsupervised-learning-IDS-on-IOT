import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
import os
import sys

def main():
    try:
        if not os.path.exists('WSN_Dataset.csv'):
            raise FileNotFoundError("WSN_Dataset.csv not found in the current directory.")
            
        df = pd.read_csv('WSN_Dataset.csv')
        original_rows = len(df)
        
        # Dynamically strip whitespace from all column names
        df.columns = df.columns.str.strip()
        
        # Drop non-predictive metadata
        drop_candidates = ['node id', 'node_id', 'timestamp', 'time', 'id']
        cols_to_drop = [col for col in df.columns if col.lower() in drop_candidates]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            
        # Drop any rows with NaN values
        df = df.dropna()
        
        # CRITICAL: Drop duplicate rows
        rows_before_dedup = len(df)
        df = df.drop_duplicates()
        duplicates_removed = rows_before_dedup - len(df)
        
        # Select numeric columns for model
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.empty:
            raise ValueError("No numeric columns found.")
            
        # Advanced Scaling: RobustScaler
        scaler = RobustScaler()
        scaled_data = scaler.fit_transform(numeric_df)
        
        # Aggressive Isolation Forest
        iso_forest = IsolationForest(
            n_estimators=300, 
            contamination=0.15, 
            random_state=42
        )
        predictions = iso_forest.fit_predict(scaled_data)
        df['anomaly_label'] = predictions
        
        # Strict Filtering
        normal_data = df[df['anomaly_label'] == 1].copy()
        anomalies_removed = len(df) - len(normal_data)
        
        # Drop label and save
        normal_data = normal_data.drop(columns=['anomaly_label'])
        normal_data.to_csv('Ultra_Clean_Normal_Data.csv', index=False)
        
        # Logging & Verification
        print(f"Original Rows: {original_rows}")
        print(f"Duplicates Removed: {duplicates_removed}")
        print(f"Attacks/Noise Isolated and Removed: {anomalies_removed}")
        print(f"Final Ultra-Clean Normal Data Rows: {len(normal_data)}")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()
