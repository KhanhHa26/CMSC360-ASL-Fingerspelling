# CMSC360-ASL-Fingerspelling

We are developing a web-based app that recognizes ASL alphabet signs from a webcam in real time and turns them into text.

Dataset: https://www.kaggle.com/datasets/lexset/synthetic-asl-alphabet

Docs: https://docs.google.com/document/d/1BjqQxT82GyZEYbyklbudkmXINOgY76LibY-R3pTs-Ek/edit?tab=t.0#heading=h.rtdlz3w4jpg4

# Status

[x] Import the dataset and split (test already exists; split train 80%, val 20%)

[x] Convert hand images into landmarks using MediaPipe

[x] Implement baseline model (accuracy: 0.0385)

[ ] Implement our chosen model

    [x] Random Forest Classifier

    [] Something else

[ ] Cross-validation to find the best settings

    - Random Forest Classifier:

    ```
    Baseline accuracy: 0.0385
    Best settings: {'n_estimators': 205, 'max_depth': 20, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_features': 8}
    Validation accuracy: 0.9802
    Test accuracy: 0.9843
    ```

[ ] Test and report final performance (Macro F1 + per-letter confusion matrix and two common errors)

[ ] Compare and constrast ML models

[ ] (Optional)Incorporate webcam to test in real time

# Reproduction

1. Set up the environment (run once):

```
python -m venv .venv
source .venv/bin/activate
python -m pip install pandas scikit-learn kagglehub
pip install -q mediapipe huggingface_hub
```

2. Download the dataset (run once):

```
python download.py
```

3. Process the dataset + run through MediaPipe to generate hand landmarks (run once):

```
python processing.py
```

4. Run the main script:

```
python main.py
```
