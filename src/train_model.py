import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

def train_models():
    if not os.path.exists('data/processed_data.csv'):
        print("Processed data not found. Run preprocess.py first.")
        return

    df = pd.read_csv('data/processed_data.csv')
    
    # Features and Targets
    # Note: 'sigma' and 'mu' from DefiLlama are also good features
    features = ['apy', 'apy_volatility_7d', 'apy_ma_7d', 'apy_change', 'tier', 'tvlUsd_y', 'sigma', 'mu']
    target = 'target_apy_7d'
    
    # Handle NaNs in sigma/mu if any
    df[features] = df[features].fillna(0)
    
    X = df[features]
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training XGBoost Regressor for Benefit Prediction...")
    model_reg = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    model_reg.fit(X_train, y_train)
    
    preds = model_reg.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"Regressor MAE: {mae:.4f}")
    print(f"Regressor R2: {r2:.4f}")
    
    # Safety Classifier (Simple: Predict Tier)
    # Actually, tier is an input. Let's predict if it's "Safe" (Tier 1) or not.
    df['is_safe'] = (df['tier'] == 1).astype(int)
    target_cls = 'is_safe'
    y_cls = df[target_cls]
    
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_cls, test_size=0.2, random_state=42)
    
    print("Training XGBoost Classifier for Safety (Tier 1 vs others)...")
    model_cls = xgb.XGBClassifier(n_estimators=100, random_state=42)
    model_cls.fit(X_train_c, y_train_c)
    
    score = model_cls.score(X_test_c, y_test_c)
    print(f"Classifier Accuracy: {score:.4f}")
    
    # Save models
    os.makedirs('models', exist_ok=True)
    joblib.dump(model_reg, 'models/benefit_regressor.joblib')
    joblib.dump(model_cls, 'models/safety_classifier.joblib')
    print("Models saved to models/ directory.")

if __name__ == "__main__":
    train_models()
