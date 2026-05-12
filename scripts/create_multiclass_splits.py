#!/usr/bin/env python3
"""
Recréer les splits avec seulement les classes disponibles
"""

import shutil
from pathlib import Path
import numpy as np

# Chemins
data_dir = Path("data/plantvillage_olive")
processed_dir = data_dir / "processed"
splits_dir = data_dir / "splits"

# Supprimer l'ancien dossier splits
if splits_dir.exists():
    shutil.rmtree(splits_dir)

# Recréer les dossiers
splits_dir.mkdir(exist_ok=True)
train_dir = splits_dir / "train"
val_dir = splits_dir / "val"
test_dir = splits_dir / "test"

for split_dir in [train_dir, val_dir, test_dir]:
    split_dir.mkdir(exist_ok=True)
    for class_name in ["Olive___Healthy", "Olive___Peacock_spot", "Olive___Anthracnose"]:
        (split_dir / class_name).mkdir(exist_ok=True)

print("🔄 Création des splits avec 3 classes...")

# Pour chaque classe disponible
for class_dir in processed_dir.iterdir():
    if class_dir.is_dir() and class_dir.name.startswith("Olive___"):
        class_name = class_dir.name
        image_files = list(class_dir.glob("*.png"))
        
        print(f"  📁 {class_name}: {len(image_files)} images")
        
        # Mélanger
        np.random.shuffle(image_files)
        
        # Calculer les splits
        n_total = len(image_files)
        n_train = int(0.7 * n_total)
        n_val = int(0.15 * n_total)
        n_test = n_total - n_train - n_val
        
        # Diviser
        train_files = image_files[:n_train]
        val_files = image_files[n_train:n_train + n_val]
        test_files = image_files[n_train + n_val:]
        
        # Copier les fichiers
        for img_path in train_files:
            shutil.copy2(img_path, train_dir / class_name / img_path.name)
        for img_path in val_files:
            shutil.copy2(img_path, val_dir / class_name / img_path.name)
        for img_path in test_files:
            shutil.copy2(img_path, test_dir / class_name / img_path.name)
        
        print(f"    📊 {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")

print(f"✅ Splits créés dans: {splits_dir}")
print("🌿 Prêt pour entraînement multi-classes!")
