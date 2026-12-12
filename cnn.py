import time
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import accuracy_score
from preprocessing import get_datasets, TARGET, build_table
from pathlib import Path
from report import print_test_result
import pandas as pd

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.0001 #fine-tuning model doesn't requires much 
TRAIN = False # whether we train the model again or just see the result

# deafult weight from pre-trained ResNet18
weights = models.ResNet18_Weights.DEFAULT
MEAN = weights.transforms().mean
STD  = weights.transforms().std

#transformations for test set and training set
eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomAffine(degrees=15, scale=(0.8, 1.2), translate=(0.2,0.2)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD)
])

# preprocess the image
class ASLImages(Dataset):
    def __init__(self, df, letters, transform):
        self.paths = df["path"].tolist()
        self.labels = [letters.index(letter) for letter in df[TARGET]] 
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = self.transform(Image.open(self.paths[index]).convert("RGB"))
        label = self.labels[index]
        return image, label

#loading the pretrained model and replace the last layer
def build_model(num_classes):
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.to(DEVICE)
    return model

#predict with fine-tined models
def predict(model, loader):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            batch_predict = outputs.argmax(dim=1)
            batch_predict = batch_predict.to("cpu")
            y_pred.extend(batch_predict.tolist())
            y_true.extend(labels.tolist())

    return y_true, y_pred
    
#trainging process
def train(model, train_loader, val_loader):
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(lr=LEARNING_RATE,params=model.parameters())
    best_accuracy = -1

    for i in range(EPOCHS):
        model.train()
        start = time.time()

        for images, labels in train_loader:
            optimizer.zero_grad()
            images = images.to(DEVICE)
            outputs = model(images)
            labels = labels.to(DEVICE)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()

        y_true, y_pred = predict(model, val_loader)
        accuracy = accuracy_score(y_true, y_pred)

        duration = time.time() - start
        print(f"Epoch {i}: Validation Accuracy: {accuracy:.4f}, Time Cost: {duration:.0f}s")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), "cnn.pt")

    return best_accuracy

def main():
    train_ds, val_ds, test_ds = get_datasets()
    move_ds = build_table(Path("data/Test_Moved"))
    letters = sorted(train_ds[TARGET].unique())

    train_loader = DataLoader(ASLImages(train_ds, letters, train_transform), batch_size = BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(ASLImages(val_ds, letters, eval_transform), batch_size = BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)
    test_loader = DataLoader(ASLImages(test_ds, letters, eval_transform), batch_size = BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)
    moved_test_loader = DataLoader(ASLImages(move_ds, letters, eval_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)

    model = build_model(len(letters))
    if TRAIN: 
        best_accuracy = train(model, train_loader, val_loader)
        print(f"\nThe best validation accuracy during the whole training is {best_accuracy:.4f}")

    summary = []

    #test on unchanged test set
    model.load_state_dict(torch.load("cnn.pt"))

    print("\n==== CNN (ResNet18) ====")
    print("-- Original test set --")
    y_true, y_pred = predict(model, test_loader)
    accuracy = print_test_result([letters[i] for i in y_true], [letters[i] for i in y_pred])
    summary.append({"Model": "CNN (ResNet18)", "Features": "image", "Test Set": "original", 
                    "Detection Rate": None, "Classification Accuracy": None, "End to End Accuracy": accuracy})

    #test on moved test set
    print("\n-- Moved test set --")
    y_true, y_pred = predict(model, moved_test_loader)
    accuracy = print_test_result([letters[i] for i in y_true], [letters[i] for i in y_pred])
    summary.append({"Model": "CNN (ResNet18)", "Features": "image", "Test Set": "moved", 
                        "Detection Rate": None, "Classification Accuracy": None, "End to End Accuracy": accuracy})

    print("\n==== Summary ====")
    print(pd.DataFrame(summary).to_string(index=False, float_format="%.4f"))

if __name__ == "__main__":
    main()