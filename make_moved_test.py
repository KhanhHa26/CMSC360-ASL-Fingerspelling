from pathlib import Path
import torch
from torchvision import transforms
from PIL import Image  
from preprocessing import get_datasets, TARGET, build_table, add_landmarks_to_dataset

ROOT = Path("data/Test_Moved")

def main():
    torch.manual_seed(1)
    _, _, test_ds = get_datasets()

    move_transform = transforms.Compose([
        transforms.RandomAffine(degrees=0, scale=(0.6, 1.4), translate=(0.25, 0.25))
    ])

    count = 0
    for path, letter in zip(test_ds["path"], test_ds[TARGET]):
        image = Image.open(path).convert("RGB")
        moved = move_transform(image)
        folder = ROOT / letter
        folder.mkdir(parents=True, exist_ok=True)
        moved.save(folder / Path(path).name)
        count += 1

    print(f"Moved {count}'s image in test set in total")

    move_ds = build_table(ROOT)
    move_inference = add_landmarks_to_dataset(move_ds, "moved_test")
    move_inference.to_csv("moved_landmarks.csv", index=False)
    detected_rate = move_inference["detected"].mean()
    print(f"Detection rate of hand:{detected_rate:.4f}\n")

if __name__ == "__main__":
    main()




