# CMSC360-ASL-Fingerspelling

We are developing a web-based app that recognizes ASL alphabet signs from a webcam in real time and turns them into text.

Dataset: https://www.kaggle.com/datasets/lexset/synthetic-asl-alphabet

Docs: https://docs.google.com/document/d/1BjqQxT82GyZEYbyklbudkmXINOgY76LibY-R3pTs-Ek/edit?tab=t.0#heading=h.rtdlz3w4pg4

Live demo: [https://cs360-asl.fly.dev](https://cs360-asl.fly.dev)

# Status

[x] Import the dataset and split (test already exists; split train 80%, val 20%)

[x] Convert hand images into landmarks using MediaPipe

[x] Implement baseline model (accuracy: 0.0385)

[x] Implement our chosen model

    [x] Random Forest Classifier

    [x] MLP

[x] Cross-validation to find the best settings

    ```
    Result for Random Forest:
    Best Settings: {'n_estimators': 205, 'max_depth': 20, 'min_samples_split': 5, 'min_samples_leaf': 1, 'max_features': 8}
    Validation Accuracy 0.9802
    Test accuracy: 0.9843

    Result for MLP:
    Best Settings: {'hidden_layer_sizes': (256, 128), 'alpha': 0.1, 'learning_rate_init': 0.001}
    Validation Accuracy 0.9868
    Test accuracy: 0.9821
    ```

[ ] Test and report final performance (Macro F1 + per-letter confusion matrix and two common errors)

[ ] Compare and contrast ML models

[ ] (Optional) Incorporate webcam to test in real time

# Reproduction

1. Set up the environment (run once):

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -r requirements.txt
```

2. Download the dataset (run once):

```bash
python3 download.py
```

3. Process the dataset + run through MediaPipe to generate hand landmarks (run once):

```bash
python3 preprocessing.py
```

4. Run the main script:

```bash
python3 main.py
```

# Testing Demo Locally

```bash
uvicorn app:app --reload
```

Then visit [http://localhost:8000](http://localhost:8000)
