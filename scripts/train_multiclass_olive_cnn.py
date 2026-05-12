#!/usr/bin/env python3
"""
PHASE 1 SUITE - ENTRAÎNEMENT CNN MULTI-CLASSES OLIVE
6 classes : Healthy, Peacock_spot, Anthracnose, Verticillium_wilt, Olive_leaf_spot, Olive_knot
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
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

# Classes multi-classes pour l'olivier (adaptées aux données disponibles)
OLIVE_MULTI_CLASSES = [
    "Healthy", 
    "Peacock_spot",
    "Anthracnose"
]

class MulticlassOliveCNNTrainer:
    """Entraîneur CNN multi-classes pour maladies d'olivier"""
    
    def __init__(self, dataset_dir: str = "data/plantvillage_olive/splits"):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path("data")
        self.model_save_dir = self.output_dir / "models"
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Device: {self.device}")
        
        # Historique
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        
        # Hyperparamètres pour multi-classes
        self.batch_size = 16
        self.learning_rate = 0.0001
        self.epochs = 100
        self.weight_decay = 0.001
        self.num_classes = len(OLIVE_MULTI_CLASSES)
        
        # Early stopping
        self.patience = 25
        self.min_delta = 0.001
    
    def setup_transforms(self):
        """Configuration des transformations pour multi-classes"""
        # Data augmentation forte
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(30),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))
        ])
        
        # Validation sans augmentation
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def load_multiclass_dataset(self):
        """Charger le dataset multi-classes"""
        print("📊 Chargement du dataset multi-classes...")
        
        # Charger les datasets
        train_dir = self.dataset_dir / "train"
        val_dir = self.dataset_dir / "val"
        test_dir = self.dataset_dir / "test"
        
        if not train_dir.exists():
            raise FileNotFoundError(f"Dataset non trouvé: {train_dir}")
        
        # Datasets
        train_dataset = datasets.ImageFolder(train_dir, transform=self.train_transform)
        val_dataset = datasets.ImageFolder(val_dir, transform=self.val_transform)
        test_dataset = datasets.ImageFolder(test_dir, transform=self.val_transform)
        
        print(f"  📁 Classes trouvées: {train_dataset.classes}")
        print(f"  📊 Train: {len(train_dataset)} images")
        print(f"  ✅ Val: {len(val_dataset)} images")
        print(f"  🧪 Test: {len(test_dataset)} images")
        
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
        
        # Mapper les classes
        self.class_to_idx = train_dataset.class_to_idx
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        
        print(f"  🗂️ Mapping classes: {self.class_to_idx}")
        
        return train_dataset, val_dataset, test_dataset
    
    def create_multiclass_model(self):
        """Créer un modèle CNN multi-classes"""
        print("🧠 Création du modèle CNN multi-classes...")
        
        # ResNet50 plus puissant pour multi-classes
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        
        # Geler les premières couches
        for param in list(self.model.parameters())[:100]:  # Geler ~50% des couches
            param.requires_grad = False
        
        # Adapter la dernière couche pour multi-classes
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, self.num_classes)
        )
        
        # Initialisation des poids
        for m in self.model.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
        
        self.model.to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"📊 Paramètres totaux: {total_params:,}")
        print(f"📊 Entraînables: {trainable_params:,}")
        print(f"🌿 Classes: {self.num_classes} ({OLIVE_MULTI_CLASSES})")
    
    def setup_optimizer(self):
        """Configuration optimiseur et scheduler"""
        # Optimiseur avec learning rates différents
        param_groups = [
            {'params': [p for n, p in self.model.named_parameters() 
                       if p.requires_grad and 'fc' in n], 
             'lr': self.learning_rate, 'weight_decay': self.weight_decay},
            {'params': [p for n, p in self.model.named_parameters() 
                       if p.requires_grad and 'fc' not in n], 
             'lr': self.learning_rate * 0.1, 'weight_decay': self.weight_decay * 0.5}
        ]
        
        self.optimizer = torch.optim.AdamW(param_groups)
        
        # Scheduler cosine
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=15, T_mult=2, eta_min=self.learning_rate * 0.01
        )
        
        # Loss function pour multi-classes
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    def mixup_data(self, x, y, alpha=0.2):
        """Mixup augmentation pour multi-classes"""
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size()[0]
        index = torch.randperm(batch_size).to(self.device)

        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam
    
    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        """Loss function pour mixup multi-classes"""
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
    
    def train_epoch(self):
        """Epoch d'entraînement multi-classes"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Mixup augmentation
            if np.random.random() > 0.5:
                data, target_a, target_b, lam = self.mixup_data(data, target)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.mixup_criterion(self.criterion, output, target_a, target_b, lam)
            else:
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            running_loss += loss.item()
            
            # Calculer accuracy seulement sans mixup
            if not (np.random.random() > 0.5):
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / max(total, 1)
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self):
        """Epoch de validation multi-classes"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Test-Time Augmentation
                outputs = []
                
                # Original
                output = self.model(data)
                outputs.append(F.softmax(output, dim=1))
                
                # Horizontal flip
                data_flipped = torch.flip(data, dims=[3])
                output_flipped = self.model(data_flipped)
                outputs.append(F.softmax(output_flipped, dim=1))
                
                # Moyenne
                avg_output = torch.mean(torch.stack(outputs), dim=0)
                
                loss = self.criterion(avg_output.log(), target)
                running_loss += loss.item()
                
                pred = avg_output.argmax(dim=1)
                total += target.size(0)
                correct += pred.eq(target).sum().item()
                
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc, all_preds, all_targets
    
    def train_model(self):
        """Entraîner le modèle multi-classes"""
        print(f"\n🚀 Entraînement CNN MULTI-CLASSES sur données olivier")
        print(f"🌿 {self.num_classes} classes: {OLIVE_MULTI_CLASSES}")
        
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.epochs):
            start_time = time.time()
            
            # Entraînement
            train_loss, train_acc = self.train_epoch()
            
            # Validation
            val_loss, val_acc, val_preds, val_targets = self.validate_epoch()
            
            # Scheduler
            self.scheduler.step()
            
            # Historique
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            
            epoch_time = time.time() - start_time
            current_lr = self.optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1:2d}/{self.epochs:2d} ({epoch_time:.1f}s, lr={current_lr:.6f}) | "
                  f"Train: {train_loss:.4f}, {train_acc:5.2f}% | "
                  f"Val: {val_loss:.4f}, {val_acc:5.2f}%")
            
            # Early stopping
            if val_acc > best_val_acc + self.min_delta:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = self.model.state_dict().copy()
                
                # Sauvegarder le meilleur modèle
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict(),
                    'val_acc': val_acc,
                    'history': self.history,
                    'num_classes': self.num_classes,
                    'class_to_idx': self.class_to_idx,
                    'olive_classes': OLIVE_MULTI_CLASSES,
                    'data_type': 'MULTICLASS_OLIVE_PLANTVILLAGE'
                }, self.model_save_dir / "multiclass_olive_cnn_model.pth")
                print(f"   🏆 Nouveau meilleur modèle: {val_acc:.2f}%")
            else:
                patience_counter += 1
            
            if patience_counter >= self.patience:
                print(f"\n⏹️ Early stopping à l'epoch {epoch+1}")
                break
        
        # Charger le meilleur modèle
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        print(f"\n✅ Entraînement multi-classes terminé!")
        print(f"🏆 Meilleure accuracy: {best_val_acc:.2f}%")
        
        return str(self.model_save_dir / "multiclass_olive_cnn_model.pth")
    
    def evaluate_model(self):
        """Évaluer le modèle multi-classes"""
        print("\n📊 Évaluation finale multi-classes...")
        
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
        class_names = [self.idx_to_class[i] for i in range(len(self.idx_to_class))]
        display_names = [OLIVE_MULTI_CLASSES[i] if i < len(OLIVE_MULTI_CLASSES) else class_names[i] 
                        for i in range(len(class_names))]
        
        print("\n📋 Performance multi-classes:")
        report = classification_report(
            all_targets, all_preds,
            target_names=display_names,
            digits=4
        )
        print(report)
        
        # Matrice de confusion
        cm = confusion_matrix(all_targets, all_preds)
        self.plot_confusion_matrix(cm, display_names)
        
        # Courbes
        self.plot_learning_curves()
        
        return report
    
    def plot_confusion_matrix(self, cm, class_names):
        """Matrice de confusion multi-classes"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names)
        plt.title('Matrice de Confusion - Multi-Classes Olive')
        plt.ylabel('Vraie Classe')
        plt.xlabel('Classe Prédite')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'multiclass_olive_confusion_matrix.png', dpi=300)
        plt.show()
    
    def plot_learning_curves(self):
        """Courbes d'apprentissage"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(self.history["train_loss"], label='Train Loss', color='blue', linewidth=2)
        ax1.plot(self.history["val_loss"], label='Val Loss', color='red', linewidth=2)
        ax1.set_title('Loss - Multi-Classes')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy
        ax2.plot(self.history["train_acc"], label='Train Acc', color='blue', linewidth=2)
        ax2.plot(self.history["val_acc"], label='Val Acc', color='red', linewidth=2)
        ax2.set_title('Accuracy - Multi-Classes')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'multiclass_olive_learning_curves.png', dpi=300)
        plt.show()
    
    def run_training(self):
        """Lancer l'entraînement multi-classes complet"""
        print("=" * 80)
        print("🌿 ENTRAÎNEMENT CNN MULTI-CLASSES MALADIES D'OLIVIER")
        print(f"📊 {self.num_classes} classes: {OLIVE_MULTI_CLASSES}")
        print("=" * 80)
        
        try:
            # 1. Configuration
            self.setup_transforms()
            
            # 2. Charger les données
            train_ds, val_ds, test_ds = self.load_multiclass_dataset()
            
            # 3. Créer le modèle
            self.create_multiclass_model()
            
            # 4. Configuration optimiseur
            self.setup_optimizer()
            
            # 5. Entraîner
            model_path = self.train_model()
            
            # 6. Évaluer
            report = self.evaluate_model()
            
            print(f"\n🎉 ENTRAÎNEMENT MULTI-CLASSES TERMINÉ!")
            print(f"📁 Modèle: {model_path}")
            print(f"🌿 Prêt pour classification multi-classes!")
            
            return True
            
        except Exception as e:
            print(f"❌ Erreur: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """Fonction principale"""
    trainer = MulticlassOliveCNNTrainer()
    trainer.run_training()

if __name__ == "__main__":
    main()
