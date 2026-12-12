# ASL Fingerspelling Recognition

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

    [x] CNN (fine-tuned ResNet18)

[x] Cross-validation to find the best settings

[x] Test and report final performance (Macro F1 + per-letter confusion matrix and top3 common errors)

[x] Compare and contrast ML models

[x] (Optional) Incorporate webcam to test in real time

[x] (Extension) Implement word spelling

# Result

| Model          | Features   | Original (end-to-end) | Moved (classification) | Moved (end-to-end) |
| -------------- | ---------- | --------------------- | ---------------------- | ------------------ |
| Random Forest  | raw        | 0.8892                | 0.2466                 | 0.2073             |
| MLP            | raw        | 0.8919                | 0.3298                 | 0.2773             |
| Random Forest  | normalized | 0.8808                | 0.9680                 | 0.8138             |
| MLP            | normalized | 0.8885                | 0.9794                 | 0.8235             |
| CNN (ResNet18) | image      | 0.9996                | —                      | 0.9950             |

**Test Set Option:**
- **Original**:use directly the 2600 test images from the original dataset.
- **Moved test set:** each of the 2600 test images is randomly rescaled (0.6–1.4×) and shifted (up to 25% of the width/height) with a fixed seed. All three models are evaluated on exactly the same moved images.

**Metrics:**
- **Classification accuracy**: only counts images where MediaPipe detects a hand.
- **End-to-end accuracy**: counts images with no detected hand as wrong, so it is comparable to the CNN, which predicts every image.

# Reproduction

1. Set up the environment (run once):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision
```

2. Download the dataset (run once):

```bash
python3 download.py
```

3. Process the dataset + run through MediaPipe to generate hand landmarks (run once):

```bash
python3 preprocessing.py
```

4. Randomly move the test set + run through MediaPipe to generate hand landmarks (run once):

```bash
python3 make_moved_test.py
```

5. Run the main script(random forest and MLP):

```bash
# When running cnn.py for the first time, cnn.pt isn't in the repo yet, so need to set TRAIN to be True, or error will be araised when the script tries to load the model
mkdir -p results
python3 -u main.py | tee results/landmark_models.txt
python3 -u cnn.py | tee results/cnn_models.txt
```

# Testing Demo Locally

```bash
uvicorn app:app --reload
```

Then visit [http://localhost:8000](http://localhost:8000)
