#!/usr/bin/env python3
"""
Script pour entraîner le modèle CNN de classification des maladies d'olivier
Basé sur le dataset PlantVillage
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import json
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# Classes de maladies d'olivier
OLIVE_DISEASE_CLASSES = [
    "Healthy", 
    "Peacock spot", 
    "Anthracnose", 
    "Verticillium wilt",
    "Olive leaf spot",
    "Olive knot"
]

class OliveDataset(Dataset):
    """Dataset personnalisé pour les images d'olivier"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.class_to_idx = {cls: idx for idx, cls in enumerate(OLIVE_DISEASE_CLASSES)}
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Charger l'image
        image = Image.open(image_path).convert('RGB')
        
        # Appliquer les transformations
        if self.transform:
            image = self.transform(image)
        
        return image, label

class OliveDiseaseTrainer:
    def __init__(self, data_dir: str = "data/dataset", output_dir: str = "data/models"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Utilisation du device: {self.device}")
        
        # Transformations pour l'augmentation des données
        self.train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def create_demo_dataset(self):
        """Créer un dataset de démonstration avec des images synthétiques"""
        print("Création du dataset de démonstration...")
        
        demo_dir = self.data_dir / "demo"
        demo_dir.mkdir(parents=True, exist_ok=True)
        
        # Créer des dossiers pour chaque classe
        for class_name in OLIVE_DISEASE_CLASSES:
            class_dir = demo_dir / class_name
            class_dir.mkdir(exist_ok=True)
        
        # Simuler des images (en pratique, il faudrait télécharger PlantVillage)
        image_paths = []
        labels = []
        
        # Créer 10 images par classe pour la démo
        for class_idx, class_name in enumerate(OLIVE_DISEASE_CLASSES):
            for i in range(10):
                # Créer une image aléatoire
                image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))
                image_path = demo_dir / class_name / f"image_{i}.jpg"
                image.save(image_path)
                
                image_paths.append(str(image_path))
                labels.append(class_idx)
        
        print(f"Dataset de démonstration créé: {len(image_paths)} images")
        return image_paths, labels
    
    def load_dataset(self):
        """Charger le dataset depuis les fichiers"""
        image_paths = []
        labels = []
        
        # Chercher dans le data_dir
        for class_dir in self.data_dir.iterdir():
            if class_dir.is_dir() and class_dir.name in OLIVE_DISEASE_CLASSES:
                class_idx = OLIVE_DISEASE_CLASSES.index(class_dir.name)
                for image_file in class_dir.glob("*.jpg"):
                    image_paths.append(str(image_file))
                    labels.append(class_idx)
        
        # Si aucun dataset trouvé, créer le dataset de démonstration
        if not image_paths:
            print("Aucun dataset trouvé, création du dataset de démonstration")
            return self.create_demo_dataset()
        
        print(f"Dataset chargé: {len(image_paths)} images")
        return image_paths, labels
    
    def create_model(self):
        """Créer le modèle CNN"""
        # Utiliser ResNet18 pré-entraîné
        model = models.resnet18(pretrained=True)
        
        # Modifier la dernière couche pour nos classes
        num_features = model.fc.in_features
        model.fc = nn.Linear(num_features, len(OLIVE_DISEASE_CLASSES))
        
        # Geler les couches sauf la dernière
        for param in model.parameters():
            param.requires_grad = False
        
        for param in model.fc.parameters():
            param.requires_grad = True
        
        return model.to(self.device)
    
    def train_epoch(self, model, dataloader, criterion, optimizer):
        """Entraîner une époque"""
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in tqdm(dataloader, desc="Training"):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, model, dataloader, criterion):
        """Valider une époque"""
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in tqdm(dataloader, desc="Validation"):
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = correct / total
        
        return epoch_loss, epoch_acc, all_preds, all_labels
    
    def train_model(self, epochs=10, batch_size=32, learning_rate=0.001):
        """Entraîner le modèle"""
        print("=== Entraînement du modèle de classification ===")
        
        # Charger les données
        image_paths, labels = self.load_dataset()
        
        # Diviser en train/validation
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            image_paths, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Créer les datasets
        train_dataset = OliveDataset(train_paths, train_labels, self.train_transform)
        val_dataset = OliveDataset(val_paths, val_labels, self.val_transform)
        
        # Créer les dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"Train: {len(train_dataset)} images, Val: {len(val_dataset)} images")
        
        # Créer le modèle
        model = self.create_model()
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)
        
        # Entraînement
        train_losses = []
        val_losses = []
        train_accs = []
        val_accs = []
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Train
            train_loss, train_acc = self.train_epoch(model, train_loader, criterion, optimizer)
            
            # Validation
            val_loss, val_acc, val_preds, val_labels = self.validate_epoch(
                model, val_loader, criterion
            )
            
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)
            
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            
            # Sauvegarder le meilleur modèle
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), self.output_dir / "olive_disease_model.pth")
                print(f"Nouveau meilleur modèle sauvegardé (acc: {best_val_acc:.4f})")
        
        # Évaluation finale
        print("\n=== Évaluation finale ===")
        model.load_state_dict(torch.load(self.output_dir / "olive_disease_model.pth"))
        _, _, final_preds, final_labels = self.validate_epoch(model, val_loader, criterion)
        
        # Rapport de classification
        print("\nRapport de classification:")
        print(classification_report(final_labels, final_preds, target_names=OLIVE_DISEASE_CLASSES))
        
        # Sauvegarder les métadonnées
        metadata = {
            "classes": OLIVE_DISEASE_CLASSES,
            "num_classes": len(OLIVE_DISEASE_CLASSES),
            "best_val_acc": best_val_acc,
            "epochs_trained": epochs,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset)
        }
        
        with open(self.output_dir / "model_metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\nModèle entraîné et sauvegardé dans: {self.output_dir}")
        return str(self.output_dir / "olive_disease_model.pth")

def main():
    """Fonction principale"""
    trainer = OliveDiseaseTrainer()
    model_path = trainer.train_model(epochs=5, batch_size=16, learning_rate=0.001)
    print(f"Modèle entraîné: {model_path}")

if __name__ == "__main__":
    main()
