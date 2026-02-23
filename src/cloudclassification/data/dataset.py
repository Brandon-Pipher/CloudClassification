from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

class CloudTrainDataset(Dataset):
    def __init__(self, csv_path, image_dir, transform=None):
        self.df = pd.read_csv(csv_path)              # expects columns: id,label
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["id"]        # id already ends with .jpg
        img = Image.open(img_path).convert("RGB")
        y = int(row["label"])                        # already 0..3

        if self.transform is not None:
            img = self.transform(img)

        return img, y


class CloudTestDataset(Dataset):
    def __init__(self, csv_path, image_dir, transform=None):
        self.df = pd.read_csv(csv_path)              # expects a column: id
        self.image_dir = Path(image_dir)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.iloc[idx]["id"]
        img_path = self.image_dir / img_id
        img = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            img = self.transform(img)

        return img, img_id                            # return id for submission mapping