
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

#Build tables where columns are path and label, since our dataset are just images in folders. 
def build_table(folder):
    rows = []

    #for every file in this folder
    for p in folder.rglob("*"):
        #add the path name and the label (which is the name of the folder the file is in)
        rows.append({"path": str(p), "label": p.parent.name})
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

    #train 80% and validation 20%
    #test already exists 
    train_ds, val_ds = train_test_split(train_all, test_size=0.20, stratify=train_all["label"], random_state=1)
    print("Train length:", len(train_ds))
    print("Validation length:", len(val_ds))
    print("Test length:", len(test_ds))

if __name__ == "__main__":
    main()