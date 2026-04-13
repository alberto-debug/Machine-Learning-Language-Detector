from pathlib import Path

import joblib

from src.preprocess import normalize_text



def predict_language(text: str, model_path: str = "models/language_id_model.joblib") -> str:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            "Model not found. Train a model first from the web interface."
        )
    model = joblib.load(path)
    cleaned_text = normalize_text(text)
    prediction = model.predict([cleaned_text])[0]
    return str(prediction)
