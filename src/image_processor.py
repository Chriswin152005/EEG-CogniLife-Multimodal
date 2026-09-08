import os
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as transforms
from config import DATA_DIR, PROCESSED_DIR

IMAGES_DIR = DATA_DIR / "images"

class ScalpTopomapCNN(nn.Module):
    def __init__(self):
        super(ScalpTopomapCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, 16)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

def extract_image_features(image_path, model, transform):
    image = Image.open(image_path).convert('RGB')
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        features = model(tensor)
    return features.squeeze().numpy()

def main():
    print("Extracting visual features from scalp topomaps...")
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    model = ScalpTopomapCNN()
    model.eval()
    
    metadata_df = pd.read_csv(Path(PROCESSED_DIR) / "patient_metadata.csv")
    image_features_list = []
    
    for index, row in metadata_df.iterrows():
        patient_id = row["patient_id"]
        image_path = IMAGES_DIR / row["image_file"]
        print(f"Processing topomap for {patient_id}...")
        visual_vector = extract_image_features(image_path, model, transform)
        
        feats_dict = {"patient_id": patient_id}
        for i, val in enumerate(visual_vector):
            feats_dict[f"image_feat_{i}"] = val
        image_features_list.append(feats_dict)
        
    features_df = pd.DataFrame(image_features_list)
    features_df.to_csv(Path(PROCESSED_DIR) / "image_features.csv", index=False)
    print("Visual features saved successfully.")

if __name__ == "__main__":
    main()