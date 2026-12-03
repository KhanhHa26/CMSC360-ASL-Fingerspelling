import numpy as np
from preprocessing import get_datasets, TARGET

#Calculate baseline model, which is the letter with the highest frequency
#Return the accuracy of the baseline model
def baseline(train):
    _, count = np.unique(train, return_counts=True) #Letter -> frequency
    print("Baseline accuracy:", round(count.max() / count.sum(), 4)) #Baseline accuracy
    return round(count.max() / count.sum(), 4)

def main():
    train_ds, val_ds, test_ds = get_datasets()
    baseline(train_ds[TARGET].to_numpy())
if __name__ == "__main__":
    main()