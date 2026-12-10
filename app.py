import joblib
import cv2
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse

from preprocessing import get_landmarks_from, add_landmarks_to_table
from main import normalized_features
from spellchecker import SpellChecker
from pydantic import BaseModel

spell = SpellChecker()

class WordRequest(BaseModel):
    word: str
'''
- Above a certain threshold across several frames, record a letter and print to the user. 
- After 2 seconds, capture the next letter. 
- Add all the accepted letter into a text buffer.
- When the user clicks "Space" button, accept it as a SPACE. 
- On "Space", check each word against a dictionary showed the recommended word if it's not a valid one. 
- When the user clicks "Submit", just show the whole sentene or word to the user. 
'''
app = FastAPI()

# load saved model
saved = joblib.load("model.joblib")
model = saved["model"]
print(f"Loaded model")


@app.get("/")
def index():
    return FileResponse("static/index.html")

# Retrieve the user's word and returned suggested word if the spelling is not valid 
@app.post("/check-word")
async def check_word(payload: WordRequest):
    word = payload.word.strip().lower()

    if not word or not word.isascii() or not word.isalpha():
        return {"valid": False, "word": word, "suggestion": None}

    misspelled = spell.unknown([word])
    if not misspelled:
        return {"valid": True, "word": word, "suggestion": None}
    return {"valid": False, "word": word, "suggestion": spell.correction(word)}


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
