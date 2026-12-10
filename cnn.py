import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from preprocessing import get_datasets, TARGET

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

# transformations for testing the model's ability to capture movement
move_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomAffine(degrees=0, scale=(0.6, 1.4), translate=(0.25, 0.25)),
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
        print(f"Epoch{i}: validation accuracy: {accuracy}, time cost:{duration:.0f}s\n")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), "cnn.pt")

    return best_accuracy

# confusion matrix + top 2 errors, same as print_result in main.py
def print_errors(y_true, y_pred):
    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    error_list = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if errors[i, j]:
                error_list.append((errors[i, j], labels[i], labels[j]))
    # top 2 errors
    top_errors = sorted(error_list, reverse=True)[:2]
    for count, true, pred in top_errors:
        print(f"  {true} predicted as {pred}: {count} times")

def main():
    train_ds, val_ds, test_ds = get_datasets()
    letters = sorted(train_ds[TARGET].unique())

    # demo_train = train_ds[:64]
    # demo_val = val_ds[:16]
    # demo_test = test_ds[:16]

    train_loader = DataLoader(ASLImages(train_ds, letters, train_transform), batch_size = BATCH_SIZE, shuffle=True, num_workers=4, persistent_workers=True)
    val_loader = DataLoader(ASLImages(val_ds, letters, eval_transform), batch_size = BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)
    test_loader = DataLoader(ASLImages(test_ds, letters, eval_transform), batch_size = BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)
    moved_test_loader = DataLoader(ASLImages(test_ds, letters, move_transform), batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True, generator=torch.Generator().manual_seed(1))

    model = build_model(len(letters))
    if TRAIN: 
        best_accuracy = train(model, train_loader, val_loader)
        print(f"The best validation accuracy during the whole training is {best_accuracy}")

    #test on unchanged test set
    model.load_state_dict(torch.load("cnn.pt"))
    y_true, y_pred = predict(model, test_loader)
    accuracy = accuracy_score(y_true, y_pred)
    macro_F1 = f1_score(y_true, y_pred, average="macro")

    print(f"The choosen finetuned model's performance on test set:\n accuracy: {accuracy:.4f}, Macro F1: {macro_F1:.4f}\n")

    # convert 0-25 back to letters so the output reads "N predicted as T"
    print_errors([letters[i] for i in y_true], [letters[i] for i in y_pred])

    #test on moved test set
    y_true, y_pred = predict(model, moved_test_loader)
    accuracy = accuracy_score(y_true, y_pred)
    macro_F1 = f1_score(y_true, y_pred, average="macro")
    
    print(f"The choosen finetuned model's performance on randomly moved test set:\n accuracy: {accuracy:.4f}, Macro F1: {macro_F1:.4f}\n")
    
    # convert 0-25 back to letters so the output reads "N predicted as T"
    print_errors([letters[i] for i in y_true], [letters[i] for i in y_pred])

if __name__ == "__main__":
    main()