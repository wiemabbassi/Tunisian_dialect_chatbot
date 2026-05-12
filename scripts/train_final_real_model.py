#!/usr/bin/env python3
"""
SCRIPT FINAL - ENTRAÎNEMENT SUR DONNÉES RÉELLES UNIQUEMENT
Utilise SEULEMENT les vraies photos collectées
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
from collections import Counter

# Classes de maladies
OLIVE_DISEASE_CLASSES = [
    "Healthy",
    "Peacock spot", 
    "Anthracnose",
    "Verticillium wilt",
    "Olive leaf spot",
    "Olive knot"
]

class FinalRealModelTrainer:
    """Trainer final POUR DONNÉES RÉELLES UNIQUEMENT"""
    
    def __init__(self, data_dir: str = "data/REAL_olive_dataset_ONLY"):
        self.data_dir = Path(data_dir)
        self.model_save_dir = Path("data/models")
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Device: {self.device}")
        
        # Historique
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        
        # Hyperparamètres optimisés pour données réelles
        self.batch_size = 8  # Plus petit pour données réelles rares
        self.learning_rate = 0.00005  # Très petit pour données réelles
        self.epochs = 100
        self.weight_decay = 0.01
    
    def check_real_data_availability(self):
        """Vérifier que nous avons des données RÉELLES"""
        print("🔍 Vérification des données RÉELLES...")
        
        if not self.data_dir.exists():
            raise FileNotFoundError("❌ Dataset RÉEL non trouvé!")
        
        # Compter les images RÉELLES
        real_images = []
        class_counts = {}
        
        for disease_name in OLIVE_DISEASE_CLASSES:
            disease_dir = self.data_dir / disease_name
            count = 0
            
            if disease_dir.exists():
                # Chercher dans tous les sous-répertoires
                for img_path in disease_dir.rglob("*.jpg"):
                    if img_path.is_file():
                        real_images.append(str(img_path))
                        count += 1
                
                class_counts[disease_name] = count
                print(f"  📸 {disease_name}: {count} photos RÉELLES")
            else:
                class_counts[disease_name] = 0
                print(f"  ❌ {disease_name}: Aucune photo")
        
        total_real = sum(class_counts.values())
        print(f"\n📊 Total photos RÉELLES: {total_real}")
        
        # Vérifier le minimum
        if total_real < 30:
            print("⚠️  PEU DE DONNÉES RÉELLES - Performance sera limitée")
        elif total_real < 100:
            print("✅ DONNÉES RÉELLES LIMITÉES - Performance modérée attendue")
        else:
            print("🎉 BONNES DONNÉES RÉELLES - Bonne performance attendue!")
        
        return total_real > 0, class_counts
    
    def setup_real_transforms(self):
        """Transformations adaptées aux données RÉELLES"""
        
        # Moins d'augmentation pour préserver l'authenticité
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.3),  # Moins de flip
            transforms.ColorJitter(brightness=0.1, contrast=0.1),  # Très léger
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Validation : aucune transformation
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def load_real_data(self):
        """Charger les données RÉELLES"""
        print("📁 Chargement des données RÉELLES...")
        
        # Dataset personnalisé pour structure flexible
        class RealImageDataset(torch.utils.data.Dataset):
            def __init__(self, image_paths, labels, transform=None):
                self.image_paths = image_paths
                self.labels = labels
                self.transform = transform
            
            def __len__(self):
                return len(self.image_paths)
            
            def __getitem__(self, idx):
                img_path = self.image_paths[idx]
                label = self.labels[idx]
                
                # Charger image RÉELLE
                image = Image.open(img_path).convert('RGB')
                
                if self.transform:
                    image = self.transform(image)
                
                return image, label
        
        # Collecter toutes les images RÉELLES
        all_images = []
        all_labels = []
        
        for class_idx, class_name in enumerate(OLIVE_DISEASE_CLASSES):
            class_dir = self.data_dir / class_name
            if class_dir.exists():
                for img_path in class_dir.rglob("*.jpg"):
                    if img_path.is_file():
                        all_images.append(str(img_path))
                        all_labels.append(class_idx)
        
        if not all_images:
            raise ValueError("❌ Aucune image RÉELLE trouvée!")
        
        print(f"📊 {len(all_images)} images RÉELLES chargées")
        
        # Split stratifié
        total_size = len(all_images)
        val_size = max(1, int(total_size * 0.2))  # Au moins 1 image
        test_size = max(1, int(total_size * 0.2))
        train_size = total_size - val_size - test_size
        
        # Mélanger avec seed fixe
        indices = np.arange(total_size)
        np.random.seed(42)
        np.random.shuffle(indices)
        
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]
        
        # Créer les datasets
        train_dataset = RealImageDataset(
            [all_images[i] for i in train_indices],
            [all_labels[i] for i in train_indices],
            transform=self.train_transform
        )
        
        val_dataset = RealImageDataset(
            [all_images[i] for i in val_indices],
            [all_labels[i] for i in val_indices],
            transform=self.val_transform
        )
        
        test_dataset = RealImageDataset(
            [all_images[i] for i in test_indices],
            [all_labels[i] for i in test_indices],
            transform=self.val_transform
        )
        
        # DataLoaders avec batch size adapté
        self.train_loader = DataLoader(
            train_dataset, batch_size=min(self.batch_size, len(train_dataset)), 
            shuffle=True, num_workers=2
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=min(self.batch_size, len(val_dataset)), 
            shuffle=False, num_workers=2
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=min(self.batch_size, len(test_dataset)), 
            shuffle=False, num_workers=2
        )
        
        print(f"✅ Split RÉEL:")
        print(f"   - Train: {len(train_dataset)} images")
        print(f"   - Val: {len(val_dataset)} images")
        print(f"   - Test: {len(test_dataset)} images")
        
        return train_dataset, val_dataset, test_dataset
    
    def create_real_model(self):
        """Créer modèle optimisé pour données RÉELLES"""
        
        # ResNet18 plus léger pour données réelles limitées
        self.model = models.resnet18(pretrained=True)
        
        # Geler plus de couches pour éviter overfitting
        for param in list(self.model.parameters())[:-6]:
            param.requires_grad = False
        
        # Dernière couche adaptée
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.6),  # Plus de dropout
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, len(OLIVE_DISEASE_CLASSES))
        )
        
        self.model.to(self.device)
        print("🧠 Modèle ResNet18 pour données RÉELLES créé")
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"📊 Paramètres totaux: {total_params:,}")
        print(f"📊 Entraînables: {trainable_params:,}")
    
    def train_real_model(self):
        """Entraîner sur données RÉELLES avec beaucoup de précautions"""
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Scheduler très conservateur
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.7, patience=10
        )
        
        # Early très patient pour données rares
        best_val_acc = 0.0
        patience_counter = 0
        max_patience = 25  # Très patient
        
        print(f"\n🚀 Entraînement sur DONNÉES RÉELLES...")
        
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
            
            print(f"Epoch {epoch+1:3d}/{self.epochs:3d} ({epoch_time:.1f}s, lr={current_lr:.6f}) | "
                  f"Train: {train_loss:.4f}, {train_acc:5.2f}% | "
                  f"Val: {val_loss:.4f}, {val_acc:5.2f}%")
            
            # Early stopping
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                
                # Sauvegarder le meilleur modèle RÉEL
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'history': self.history,
                    'data_type': 'REAL_PHOTOS_ONLY'
                }, self.model_save_dir / "final_real_olive_model.pth")
                print(f"   🏆 Nouveau meilleur modèle RÉEL: {val_acc:.2f}%")
            else:
                patience_counter += 1
            
            if patience_counter >= max_patience:
                print(f"\n⏹️ Early stopping à l'epoch {epoch+1}")
                break
        
        # Charger le meilleur modèle
        checkpoint = torch.load(self.model_save_dir / "final_real_olive_model.pth", weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"\n✅ Entraînement RÉEL terminé!")
        print(f"🏆 Meilleure accuracy RÉELLE: {best_val_acc:.2f}%")
        
        return str(self.model_save_dir / "final_real_olive_model.pth")
    
    def train_epoch(self, criterion, optimizer):
        """Epoch d'entraînement prudente"""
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
            
            # Gradient clipping très conservateur
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            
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
    
    def evaluate_real_model(self):
        """Évaluation finale sur données RÉELLES"""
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
            target_names=OLIVE_DISEASE_CLASSES,
            digits=4,
            zero_division=0
        )
        print(report)
        
        # Matrice de confusion
        cm = confusion_matrix(all_targets, all_preds)
        self.plot_confusion_matrix(cm)
        
        # Courbes
        self.plot_learning_curves()
        
        # Résultats finaux
        results = {
            "model_type": "REAL_PHOTOS_ONLY",
            "performance": {
                "classification_report": report,
                "confusion_matrix": cm.tolist()
            },
            "training_history": self.history,
            "data_authenticity": "100%"
        }
        
        # Sauvegarder
        with open(self.model_save_dir / "final_real_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def plot_confusion_matrix(self, cm):
        """Matrice de confusion RÉELLE"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Greens',
                   xticklabels=OLIVE_DISEASE_CLASSES,
                   yticklabels=OLIVE_DISEASE_CLASSES)
        plt.title('Matrice de Confusion - DONNÉES RÉELLES')
        plt.ylabel('Vraie Classe')
        plt.xlabel('Classe Prédite')
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'final_real_confusion_matrix.png', dpi=300)
        plt.show()
    
    def plot_learning_curves(self):
        """Courbes d'apprentissage RÉELLES"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(self.history["train_loss"], label='Train Loss', color='green', linewidth=2)
        ax1.plot(self.history["val_loss"], label='Val Loss', color='red', linewidth=2)
        ax1.set_title('Loss - Données RÉELLES')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy
        ax2.plot(self.history["train_acc"], label='Train Acc', color='green', linewidth=2)
        ax2.plot(self.history["val_acc"], label='Val Acc', color='red', linewidth=2)
        ax2.set_title('Accuracy - Données RÉELLES')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'final_real_learning_curves.png', dpi=300)
        plt.show()

def main():
    """Fonction principale"""
    print("=" * 80)
    print("🌿 ENTRAÎNEMENT FINAL - DONNÉES RÉELLES UNIQUEMENT")
    print("⚠️ AUCUNE DONNÉE SYNTHÉTIQUE - 100% AUTHENTIQUE")
    print("=" * 80)
    
    trainer = FinalRealModelTrainer()
    
    try:
        # 1. Vérifier les données RÉELLES
        has_data, class_counts = trainer.check_real_data_availability()
        
        if not has_data:
            print("\n❌ PAS DE DONNÉES RÉELLES DISPONIBLES")
            print("📋 Actions requises:")
            print("   1. 📸 Collectez des photos réelles (Option A)")
            print("   2. 📧 Contactez des institutions (Option B)")
            print("   3. 🏃 Revenez quand vous avez 20+ photos par classe")
            return
        
        # 2. Configuration
        trainer.setup_real_transforms()
        
        # 3. Charger données RÉELLES
        train_ds, val_ds, test_ds = trainer.load_real_data()
        
        # 4. Créer modèle RÉEL
        trainer.create_real_model()
        
        # 5. Entraîner sur données RÉELLES
        model_path = trainer.train_real_model()
        
        # 6. Évaluer
        results = trainer.evaluate_real_model()
        
        # 7. Mettre à jour API
        import shutil
        api_model_path = "data/models/olive_disease_model.pth"
        shutil.copy(model_path, api_model_path)
        
        print(f"\n🎉 MODÈLE RÉEL ENTRAÎNÉ AVEC SUCCÈS!")
        print(f"📁 Modèle: {model_path}")
        print(f"✅ API mise à jour: {api_model_path}")
        print(f"🌿 100% DONNÉES RÉELLES - PERFORMANCE AUTHENTIQUE!")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
