import pandas as pd
import numpy as np
import time
import os
import joblib
import warnings
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.feature_selection import VarianceThreshold
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM

warnings.filterwarnings('ignore')

NORMAL_DATA_FILE = 'Ultra_Clean_Normal_Data.csv'
MODELS_DIR = 'models'
OUTPUTS_DIR = 'outputs'

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

def preprocess_and_scale():
    print("[*] Task 5: Feature Refinement and Preprocessing...")
    df = pd.read_csv(NORMAL_DATA_FILE).dropna().drop_duplicates()
    
    numeric_df = df.select_dtypes(include=[np.number])
    numeric_df.columns = numeric_df.columns.str.strip()
    
    initial_cols = list(numeric_df.columns)
    print(f"Initial Features ({len(initial_cols)}): {initial_cols}")
    
    # Feature Refinement 1: Remove Low Variance
    var_thresh = VarianceThreshold(threshold=0.05)
    var_thresh.fit(numeric_df)
    numeric_df = numeric_df.loc[:, var_thresh.get_support()]
    print(f"Features after Variance Threshold ({numeric_df.shape[1]}): {list(numeric_df.columns)}")
    
    # Feature Refinement 2: Remove Highly Correlated (> 0.9)
    corr_matrix = numeric_df.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper_tri.columns if any(upper_tri[column] > 0.90)]
    numeric_df = numeric_df.drop(columns=to_drop)
    
    print(f"Dropped Correlated Features: {to_drop}")
    print(f"Final Features ({numeric_df.shape[1]}): {list(numeric_df.columns)}")
    
    # Scaling
    scaler = RobustScaler()
    scaled_data = scaler.fit_transform(numeric_df)
    
    # PCA to ~95% variance
    pca = PCA(n_components=0.95, random_state=42)
    X_pca = pca.fit_transform(scaled_data)
    print(f"PCA Components Retained: {pca.n_components_}")
    
    # Save Pipeline parts - include the actual selected features so testing matches perfectly
    pipeline_state = {
        'selected_features': list(numeric_df.columns)
    }
    joblib.dump(pipeline_state, f'{MODELS_DIR}/feature_pipeline.pkl')
    joblib.dump(scaler, f'{MODELS_DIR}/scaler.pkl')
    joblib.dump(pca, f'{MODELS_DIR}/pca.pkl')
    
    return X_pca

def tune_and_train_if(X_train):
    print("\n[*] Task 2: Unsupervised Hyperparameter Tuning - Isolation Forest")
    n_estimators_list = [100, 200, 300]
    contamination_list = [0.01, 0.02, 0.03]
    
    best_variance = np.inf
    best_model = None
    
    start_time = time.time()
    for n in n_estimators_list:
        for c in contamination_list:
            model = IsolationForest(n_estimators=n, contamination=c, random_state=42, n_jobs=-1)
            model.fit(X_train)
            scores = model.decision_function(X_train)
            
            # Unsupervised Optimization: Minimize Score Variance (Strive for tight cluster on normal data)
            score_var = np.var(scores)
            print(f"  - testing n={n}, cont={c} | Score Variance: {score_var:.5f}")
            
            if score_var < best_variance:
                best_variance = score_var
                best_model = model
                
    joblib.dump(best_model, f'{MODELS_DIR}/isolation_forest.pkl')
    print(f"[+] IF Selected -> n_estimators: {best_model.n_estimators}, contamination: {best_model.contamination}")

def tune_and_train_ocsvm(X_train):
    print("\n[*] Task 2: Unsupervised Hyperparameter Tuning - One-Class SVM")
    nus = [0.05, 0.08, 0.1]
    gammas = ['scale', 0.01, 0.001]
    
    best_variance = np.inf
    best_model = None
    
    start_time = time.time()
    for nu in nus:
        for g in gammas:
            model = OneClassSVM(kernel='rbf', nu=nu, gamma=g)
            model.fit(X_train)
            scores = model.decision_function(X_train)
            
            score_var = np.var(scores)
            print(f"  - testing nu={nu}, gamma={g} | Score Variance: {score_var:.5f}")
            
            if score_var < best_variance:
                best_variance = score_var
                best_model = model
                
    joblib.dump(best_model, f'{MODELS_DIR}/one_class_svm.pkl')
    print(f"[+] OCSVM Selected -> nu: {best_model.nu}, gamma: {best_model.gamma}")

def main():
    X_train = preprocess_and_scale()
    tune_and_train_if(X_train)
    tune_and_train_ocsvm(X_train)
    print("\n[SUCCESS] Unsupervised Model Training Complete.")

if __name__ == '__main__':
    main()
