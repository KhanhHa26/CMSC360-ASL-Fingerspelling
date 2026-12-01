import shutil
from pathlib import Path
import kagglehub

path = kagglehub.dataset_download("lexset/synthetic-asl-alphabet")
print("Downloaded to:", path)

shutil.copytree(path, "data", dirs_exist_ok=True)
print("Copied to ./data")