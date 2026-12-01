
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import cv2

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from huggingface_hub import hf_hub_download

#https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker#models
model_path = hf_hub_download(
    repo_id='litert-community/MediaPipe-HandLandmarker-Full',
    filename='hand_landmarker.task',
)
base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.HandLandmarkerOptions(base_options=base_options,
                                       num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

UNDETECTED = 0

#Build tables where columns are path and label, since our dataset are just images in folders. 
def build_table(folder):
    rows = []
    #for every file in this folder
    for p in folder.rglob("*"):
        if p.is_file():
            if p.parent.name == "Blank":
                continue 
            rows.append({"path": str(p), "label": p.parent.name})
    return pd.DataFrame(rows)

#Build a table where each row contains the landmark data + which split it is from (train, validation, test)
# Return Dataframe containing path, label, split, detected, and landmark data. 
def add_inference_to_table(path, label, split, result):
    global UNDETECTED
    row = {"path": str(path), "label": label, "split": split}

    if result.hand_landmarks:
        row["detected"] = True
        if result.handedness:
            row["handedness"] = result.handedness[0][0].category_name #left or right 
        else:
            row["handedness"] = None

        for i, landmark in enumerate(result.hand_landmarks[0]):
            row[f"x{i}"] = landmark.x
            row[f"y{i}"] = landmark.y
            row[f"z{i}"] = landmark.z

        #is hand_world_landmarks important or hand_landmarks is enough?

        # if result.hand_world_landmarks:
        #     for i, landmark in enumerate(result.hand_world_landmarks[0]):
        #         row[f"wx{i}"] = landmark.x
        #         row[f"wy{i}"] = landmark.y
        #         row[f"wz{i}"] = landmark.z
    else:
        row["detected"] = False
        UNDETECTED += 1

    return pd.DataFrame([row])

# Get inference: https://colab.research.google.com/github/googlesamples/mediapipe/blob/main/examples/hand_landmarker/python/hand_landmarker.ipynb#scrollTo=a49D7h4TVmru
# Return HandLandmarkerResult object
def get_annotation_from(frame):
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    detection_result = detector.detect(image)    
    return detection_result

# Process the images from each dataset, then call get_annotation_from() and add_inference_to_table()
# Return Dataframe containing path, label, split, detected, and landmark data. 
def add_inference_to_dataset(dataset, split):
    rows = []

    for index, (_, record) in enumerate(dataset.iterrows(), start=1):
        path = Path(record["path"])
        frame_bgr = cv2.imread(str(path)) #read the path

        if frame_bgr is None:
            global UNDETECTED
            UNDETECTED += 1
            row = {"path": str(path), "label": record["label"], "split": split,
                   "detected": False}
        else:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            result = get_annotation_from(frame_rgb)
            row = add_inference_to_table(
                path=path,
                label=record["label"],
                split=split,
                result=result,
            ).iloc[0].to_dict()

        rows.append(row)

        if index % 100 == 0:
            print(f"Processed {index}/{len(dataset)} {split} images")

    print(f"Processed {len(dataset)} {split} images")
    return pd.DataFrame(rows)

def baseline():
    pass 

def main():
    ROOT = Path("data")
    TRAIN_DIR = ROOT / "Train_Alphabet"
    TEST_DIR  = ROOT / "Test_Alphabet" 
    train_all = build_table(TRAIN_DIR)
    test_ds   = build_table(TEST_DIR)
    print(sorted(train_all["label"].unique()))

    #train 80% and validation 20%, test already exists 
    train_ds, val_ds = train_test_split(train_all, test_size=0.20, stratify=train_all["label"], random_state=1)
    print("Full split lengths:", len(train_ds), len(val_ds), len(test_ds))

    #Dataset too big, run through Mediapipe gonna take forever...
    #So cut down to 500/125/125
    train_ds, _ = train_test_split(
        train_ds, train_size=500, stratify=train_ds["label"], random_state=1
    )
    val_ds, _ = train_test_split(
        val_ds, train_size=125, stratify=val_ds["label"], random_state=1
    )
    test_ds, _ = train_test_split(
        test_ds, train_size=125, stratify=test_ds["label"], random_state=1
    )
    print("Cut down lengths:", len(train_ds), len(val_ds), len(test_ds))

    train_inference = add_inference_to_dataset(train_ds, "train")
    val_inference = add_inference_to_dataset(val_ds, "validation")
    test_inference = add_inference_to_dataset(test_ds, "test")

    all_inference = pd.concat(
        [train_inference, val_inference, test_inference],
        ignore_index=True,
    )
    all_inference.to_csv("landmarks.csv", index=False)
    print("Number of undetected hand landmarks:", UNDETECTED)

if __name__ == "__main__":
    main()