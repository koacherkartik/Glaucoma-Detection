from services.ai_summary_service import get_medical_advice

patient_info = {
    "Patient_ID": "P001",
    "Predictions": [
        {"label": "Glaucoma", "confidence": [92.1, 7.9]}
    ]
}

summary = get_medical_advice(patient_info)
print(summary)
