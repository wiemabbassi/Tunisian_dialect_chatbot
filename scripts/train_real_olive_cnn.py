#!/usr/bin/env python3
"""
ENTRAÎNEMENT CNN SUR VRAIES DONNÉES D'OLIVIER (954 images)
Utilise les données réelles d'archive.zip
"""

import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision import datasets, models
from torch.utils.data import DataLoader, random_split
from PIL import Image
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import json
import time
import shutil

# Classes pour nos données réelles
REAL_OLIVE_CLASSES = ["Healthy", "Diseased"]

class RealOliveCNNTrainer:
    """Entraîneur CNN pour vraies données d'olivier"""
    
    def __init__(self, real_data_dir: str = "extracted_data"):
        self.real_data_dir = Path(real_data_dir)
        self.output_dir = Path("data")
        self.model_save_dir = self.output_dir / "models"
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Device: {self.device}")
        
        # Historique
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        
        # Hyperparamètres optimisés pour 954 images
        self.batch_size = 16
        self.learning_rate = 0.0001
        self.epochs = 50
        self.weight_decay = 0.001
    
    def organize_real_data(self):
        """Organiser les vraies données d'olivier"""
        print("📁 Organisation des vraies données d'olivier...")
        
        # Créer la structure pour l'entraînement
        train_dir = self.output_dir / "real_olive_train"
        train_dir.mkdir(exist_ok=True)
        
        # Organiser les classes
        healthy_dir = train_dir / "Healthy"
        diseased_dir = train_dir / "Diseased"
        
        healthy_dir.mkdir(exist_ok=True)
        diseased_dir.mkdir(exist_ok=True)
        
        # Copier les vraies images
        print("  📸 Copie des images saines (sağlam)...")
        healthy_count = 0
        for img_path in (self.real_data_dir / "sağlam").glob("*.png"):
            if img_path.is_file():
                shutil.copy2(img_path, healthy_dir / f"healthy_{healthy_count:04d}.png")
                healthy_count += 1
        
        print("  📸 Copie des images malades (hastalıklı)...")
        diseased_count = 0
        for img_path in (self.real_data_dir / "hastalıklı").glob("*.png"):
            if img_path.is_file():
                shutil.copy2(img_path, diseased_dir / f"diseased_{diseased_count:04d}.png")
                diseased_count += 1
        
        print(f"✅ Données organisées:")
        print(f"  🌿 Healthy: {healthy_count} images")
        print(f"  🍂 Diseased: {diseased_count} images")
        print(f"  📊 Total: {healthy_count + diseased_count} images")
        
        return str(train_dir)
    
    def setup_transforms(self):
        """Configuration des transformations"""
        # Augmentation modérée pour données réelles
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Validation sans augmentation
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def load_real_dataset(self, data_dir):
        """Charger le dataset réel"""
        print("📊 Chargement du dataset réel...")
        
        # Dataset complet
        full_dataset = datasets.ImageFolder(data_dir, transform=self.train_transform)
        
        print(f"  📁 Classes: {full_dataset.classes}")
        print(f"  📊 Total images: {len(full_dataset)}")
        
        # Split stratifié
        total_size = len(full_dataset)
        val_size = int(total_size * 0.2)
        test_size = int(total_size * 0.2)
        train_size = total_size - val_size - test_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Appliquer les bonnes transformations
        val_dataset.dataset.transform = self.val_transform
        test_dataset.dataset.transform = self.val_transform
        
        # DataLoaders
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2
        )
        
        print(f"✅ Split effectué:")
        print(f"  🚂 Train: {len(train_dataset)} images")
        print(f"  ✅ Val: {len(val_dataset)} images")
        print(f"  🧪 Test: {len(test_dataset)} images")
        
        return train_dataset, val_dataset, test_dataset
    
    def create_model(self):
        """Créer le modèle CNN"""
        print("🧠 Création du modèle CNN...")
        
        # ResNet18 pré-entraîné
        self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # Adapter la dernière couche pour 2 classes
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, len(REAL_OLIVE_CLASSES))
        )
        
        self.model.to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"📊 Paramètres totaux: {total_params:,}")
        print(f"📊 Entraînables: {trainable_params:,}")
    
    def train_model(self):
        """Entraîner le modèle sur données réelles"""
        print(f"\n🚀 Entraînement sur DONNÉES RÉELLES ({sum(p.numel() for p in self.model.parameters() if p.requires_grad):,} paramètres)")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Scheduler
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        
        # Early stopping
        best_val_acc = 0.0
        patience_counter = 0
        max_patience = 15
        
        for epoch in range(self.epochs):
            start_time = time.time()
            
            # Entraînement
            train_loss, train_acc = self.train_epoch(criterion, optimizer)
            
            # Validation
            val_loss, val_acc = self.validate_epoch(criterion)
            
            # Scheduler
            scheduler.step(val_acc)
            
            # Historique
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            
            epoch_time = time.time() - start_time
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1:2d}/{self.epochs:2d} ({epoch_time:.1f}s, lr={current_lr:.6f}) | "
                  f"Train: {train_loss:.4f}, {train_acc:5.2f}% | "
                  f"Val: {val_loss:.4f}, {val_acc:5.2f}%")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                
                # Sauvegarder le meilleur modèle
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'history': self.history,
                    'data_type': 'REAL_OLIVE_IMAGES'
                }, self.model_save_dir / "real_olive_cnn_model.pth")
                print(f"   🏆 Nouveau meilleur modèle: {val_acc:.2f}%")
            else:
                patience_counter += 1
            
            if patience_counter >= max_patience:
                print(f"\n⏹️ Early stopping à l'epoch {epoch+1}")
                break
        
        # Charger le meilleur modèle
        checkpoint = torch.load(self.model_save_dir / "real_olive_cnn_model.pth", weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"\n✅ Entraînement terminé!")
        print(f"🏆 Meilleure accuracy: {best_val_acc:.2f}%")
        
        return str(self.model_save_dir / "real_olive_cnn_model.pth")
    
    def train_epoch(self, criterion, optimizer):
        """Epoch d'entraînement"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            optimizer.zero_grad()
            output = self.model(data)
            loss = criterion(output, target)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, criterion):
        """Epoch de validation"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = criterion(output, target)
                
                running_loss += loss.item()
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def evaluate_model(self):
        """Évaluer le modèle sur données réelles"""
        print("\n📊 Évaluation finale sur DONNÉES RÉELLES...")
        
        self.model.eval()
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                pred = output.argmax(dim=1)
                
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Rapport de classification
        print("\n📋 Performance sur DONNÉES RÉELLES:")
        report = classification_report(
            all_targets, all_preds,
            target_names=REAL_OLIVE_CLASSES,
            digits=4
        )
        print(report)
        
        # Matrice de confusion
        cm = confusion_matrix(all_targets, all_preds)
        self.plot_confusion_matrix(cm)
        
        # Courbes
        self.plot_learning_curves()
        
        return report
    
    def plot_confusion_matrix(self, cm):
        """Matrice de confusion"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=REAL_OLIVE_CLASSES,
                   yticklabels=REAL_OLIVE_CLASSES)
        plt.title('Matrice de Confusion - Données Réelles')
        plt.ylabel('Vraie Classe')
        plt.xlabel('Classe Prédite')
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'real_olive_confusion_matrix.png', dpi=300)
        plt.show()
    
    def plot_learning_curves(self):
        """Courbes d'apprentissage"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(self.history["train_loss"], label='Train Loss', color='blue', linewidth=2)
        ax1.plot(self.history["val_loss"], label='Val Loss', color='red', linewidth=2)
        ax1.set_title('Loss - Données Réelles')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy
        ax2.plot(self.history["train_acc"], label='Train Acc', color='blue', linewidth=2)
        ax2.plot(self.history["val_acc"], label='Val Acc', color='red', linewidth=2)
        ax2.set_title('Accuracy - Données Réelles')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'real_olive_learning_curves.png', dpi=300)
        plt.show()
    
    def run_training(self):
        """Lancer l'entraînement complet"""
        print("=" * 80)
        print("🌿 ENTRAÎNEMENT CNN SUR VRAIES DONNÉES D'OLIVIER")
        print("📊 954 images réelles (382 malades + 572 saines)")
        print("=" * 80)
        
        try:
            # 1. Organiser les données
            data_dir = self.organize_real_data()
            
            # 2. Configuration
            self.setup_transforms()
            
            # 3. Charger les données
            train_ds, val_ds, test_ds = self.load_real_dataset(data_dir)
            
            # 4. Créer le modèle
            self.create_model()
            
            # 5. Entraîner
            model_path = self.train_model()
            
            # 6. Évaluer
            report = self.evaluate_model()
            
            # 7. Mettre à jour l'API
            api_model_path = self.model_save_dir / "olive_disease_model.pth"
            shutil.copy(model_path, api_model_path)
            
            print(f"\n🎉 SUCCÈS COMPLET!")
            print(f"📁 Modèle: {model_path}")
            print(f"✅ API mise à jour: {api_model_path}")
            print(f"🌿 100% DONNÉES RÉELLES - PERFORMANCE AUTHENTIQUE!")
            
            return True
            
        except Exception as e:
            print(f"❌ Erreur: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """Fonction principale"""
    trainer = RealOliveCNNTrainer()
    trainer.run_training()

if __name__ == "__main__":
    main()
