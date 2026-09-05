"""
NeuroScan AI - Brain Tumor & Neurological Risk ML Training Pipeline
Trains Random Forest Classifier on multidimensional clinical MRI & biometric patterns.
"""

import random
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_SEED = 42
N_SAMPLES = 6000
MODEL_PATH = Path(__file__).resolve().parent / "tumor_model.pkl"

def generate_medical_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    records = []
    
    for _ in range(n_samples):
        age = random.randint(18, 85)
        gender = random.choice(["Male", "Female"])
        seizure_history = random.choice(["Yes", "No"])
        vascular_involvement = random.choice(["Low", "Medium", "High"])
        
        rand_case = random.random()
        
        if rand_case < 0.35:
            # Normal Healthy Cohort
            lesion_size = round(random.uniform(0.0, 4.0), 1)
            tissue_density = round(random.uniform(10.0, 35.0), 1)
            edema_area = round(random.uniform(0.0, 3.0), 1)
            cognitive_score = random.randint(26, 30)
            diagnosis = "Normal (No Tumor)"
        elif rand_case < 0.70:
            # Benign Lesion Cohort
            lesion_size = round(random.uniform(8.0, 26.0), 1)
            tissue_density = round(random.uniform(35.0, 68.0), 1)
            edema_area = round(random.uniform(4.0, 16.0), 1)
            cognitive_score = random.randint(20, 27)
            diagnosis = "Benign Lesion"
        else:
            # Malignant Glioblastoma Cohort
            lesion_size = round(random.uniform(28.0, 60.0), 1)
            tissue_density = round(random.uniform(70.0, 98.0), 1)
            edema_area = round(random.uniform(18.0, 42.0), 1)
            cognitive_score = random.randint(10, 21)
            diagnosis = "Malignant Glioblastoma"
            
        records.append({
            "Age": age,
            "Gender": gender,
            "Lesion_Size_MM": lesion_size,
            "Tissue_Density_Score": tissue_density,
            "Peritumoral_Edema_Area": edema_area,
            "Cognitive_Score": cognitive_score,
            "Seizure_History": seizure_history,
            "Vascular_Involvement": vascular_involvement,
            "Diagnosis": diagnosis
        })
        
    return pd.DataFrame(records)

def build_pipeline() -> Pipeline:
    categorical_features = ["Gender", "Seizure_History", "Vascular_Involvement"]
    numeric_features = ["Age", "Lesion_Size_MM", "Tissue_Density_Score", "Peritumoral_Edema_Area", "Cognitive_Score"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features)
        ]
    )
    
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                max_depth=16,
                min_samples_split=4,
                random_state=RANDOM_SEED
            ))
        ]
    )
    return pipeline

def train_and_save():
    print("Generating Clinical Neurological Dataset...")
    df = generate_medical_dataset()
    print(f"Dataset Size: {df.shape[0]} patient profiles")
    
    feature_cols = [
        "Age", "Gender", "Lesion_Size_MM", "Tissue_Density_Score",
        "Peritumoral_Edema_Area", "Cognitive_Score", "Seizure_History", "Vascular_Involvement"
    ]
    X = df[feature_cols]
    y = df["Diagnosis"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED)
    
    pipeline = build_pipeline()
    print("Training Random Forest Classifier on Neurological Pathology...")
    pipeline.fit(X_train, y_train)
    
    acc = pipeline.score(X_test, y_test)
    print(f"Model Accuracy on Test Cohort: {acc * 100:.2f}%")
    
    joblib.dump(pipeline, MODEL_PATH)
    print(f"Tumor Classification Model saved to: {MODEL_PATH}")

if __name__ == "__main__":
    train_and_save()