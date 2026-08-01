from pathlib import Path 
import pandas as pd 
import joblib

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data"

MODEL_PATH = MODEL_DIR / "K_mean_model.pkl"
SCALER_PATH = MODEL_DIR / "kmeans_scaler.pkl"

print("loadin the model")
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

CLUSTER_MAP = {

0 : {
    "title" : "Hypertension & Obesity Hazard",
    "recommendation" : "Patient requires blood pressure monitoring and targeted weight management."
} ,


1:{
    "title": "Healthy / Low Risk",
        "recommendation": "Vitals are within optimal range. Maintain current healthy lifestyle."
} , 

2:{
    "title": "High Metabolic Risk (Cholesterol & Glucose)",
        "recommendation": "Patient requires detailed lipid panel, glucose monitoring, and dietary intervention."
}

}

def predict_patient_cluster(patient_data:dict):

    df_patient = pd.DataFrame([patient_data])
    sclaed_data = scaler.transform(df_patient)
    cluster_id = int(model.predict(sclaed_data)[0])

    profile_info = CLUSTER_MAP.get(cluster_id, {
        "title": "Unknown Cluster", 
        "recommendation": "N/A"
    })
    
    return cluster_id, profile_info


if __name__ == "__main__":

    healthy_patient = {
        'age_years': 50.0,
        'bmi': 24.5,
        'ap_hi': 118,
        'ap_lo': 75,
        'cholesterol': 1,
        'gluc': 1
    }
    
    # Sample 2: Patient with high blood pressure and elevated BMI
    hypertensive_patient = {
        'age_years': 58.0,
        'bmi': 32.1,
        'ap_hi': 150,
        'ap_lo': 95,
        'cholesterol': 1,
        'gluc': 1
    }

    # Sample 3: Patient with elevated glucose and cholesterol levels
    diabetic_patient = {
        'age_years': 55.0,
        'bmi': 28.5,
        'ap_hi': 128,
        'ap_lo': 82,
        'cholesterol': 3,
        'gluc': 3
    }



test_patients = [
    ("patient 1 (Healthy Candidate)" ,  healthy_patient ), 
    ("Patient 2 (Hypertension & Obesity)", hypertensive_patient),
    ("Patient 3 (High Glucose & Cholesterol)", diabetic_patient)
]

print("-"*50)
print("CLINICAL PROFILE PREDICTION RESULTS")
print("-"*50)

for label , patient in test_patients:
    c_id , info = predict_patient_cluster(patient)

    print(label)
    print(f"assigned cluster {c_id} ")
    print(f"Clinical Assessment: {info['title']}")
    print(f"Recommendation: {info['recommendation']}")