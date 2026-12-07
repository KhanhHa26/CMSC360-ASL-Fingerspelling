import joblib
import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from preprocessing import get_landmarks_from, add_landmarks_to_table
from main import normalized_features

app = FastAPI()

# load saved model
saved = joblib.load("model.joblib")
model = saved["model"]
print(f"Loaded model")


@app.get("/")
def index():
    return FileResponse("static/index.html")


@app.post("/predict")
async def predict(request: Request):
    data = await request.body()
    frame_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame_bgr is None:
        return {"letter": None, "error": "could not decode image"}

    # perform preprocessing steps
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    result = get_landmarks_from(frame_rgb)
    row = add_landmarks_to_table(
        path="webcam", label=None, split="webcam", result=result
    )
    if not row["detected"].iloc[0]:
        return {"letter": None}

    # use training features and predict
    X = normalized_features(row)
    letter = model.predict(X)[0]
    confidence = model.predict_proba(X).max()
    return {"letter": str(letter), "confidence": round(float(confidence), 3)}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
