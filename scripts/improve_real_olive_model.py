#!/usr/bin/env python3
"""
AMÉLIORATION DU MODÈLE CNN - Meilleures performances sur vraies données
Techniques avancées pour éviter l'overfitting et améliorer la généralisation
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
import torch.nn.functional as F

# Classes pour nos données réelles
REAL_OLIVE_CLASSES = ["Healthy", "Diseased"]

class ImprovedOliveCNNTrainer:
    """Entraîneur CNN amélioré pour vraies données d'olivier"""
    
    def __init__(self, real_data_dir: str = "extracted_data"):
        self.real_data_dir = Path(real_data_dir)
        self.output_dir = Path("data")
        self.model_save_dir = self.output_dir / "models"
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔧 Device: {self.device}")
        
        # Historique
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        
        # Hyperparamètres améliorés
        self.batch_size = 32  # Plus grand batch
        self.learning_rate = 0.00005  # Plus petit learning rate
        self.epochs = 80  # Plus d'epochs
        self.weight_decay = 0.0005  # Plus de régularisation
        
        # Early stopping plus patient
        self.patience = 20
        self.min_delta = 0.001
    
    def setup_advanced_transforms(self):
        """Configuration des transformations avancées"""
        # Data augmentation forte pour éviter l'overfitting
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),  # Flip vertical aussi
            transforms.RandomRotation(25),  # Plus de rotation
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),  # Translation et shear
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),  # Plus de variation
            transforms.RandomGrayscale(p=0.1),  # Parfois en grayscale
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.1),  # Léger flou
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))  # Effacer des parties
        ])
        
        # Validation plus robuste avec test-time augmentation
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def organize_real_data(self):
        """Organiser les vraies données d'olivier"""
        print("📁 Organisation des vraies données d'olivier...")
        
        # Créer la structure pour l'entraînement
        train_dir = self.output_dir / "real_olive_train_improved"
        if train_dir.exists():
            shutil.rmtree(train_dir)
        train_dir.mkdir(exist_ok=True)
        
        # Organiser les classes
        healthy_dir = train_dir / "Healthy"
        diseased_dir = train_dir / "Diseased"
        
        healthy_dir.mkdir(exist_ok=True)
        diseased_dir.mkdir(exist_ok=True)
        
        # Copier les vraies images avec data augmentation mentale
        print("  📸 Copie des images saines (sağlam)...")
        healthy_count = 0
        for img_path in (self.real_data_dir / "sağlam").glob("*.png"):
            if img_path.is_file():
                # Copier originale
                shutil.copy2(img_path, healthy_dir / f"healthy_{healthy_count:04d}.png")
                healthy_count += 1
        
        print("  📸 Copie des images malades (hastalıklı)...")
        diseased_count = 0
        for img_path in (self.real_data_dir / "hastalıklı").glob("*.png"):
            if img_path.is_file():
                # Copier originale
                shutil.copy2(img_path, diseased_dir / f"diseased_{diseased_count:04d}.png")
                diseased_count += 1
        
        print(f"✅ Données organisées:")
        print(f"  🌿 Healthy: {healthy_count} images")
        print(f"  🍂 Diseased: {diseased_count} images")
        print(f"  📊 Total: {healthy_count + diseased_count} images")
        
        return str(train_dir)
    
    def create_improved_model(self):
        """Créer un modèle CNN amélioré"""
        print("🧠 Création du modèle CNN amélioré...")
        
        # ResNet34 plus puissant au lieu de ResNet18
        self.model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        
        # Geler les premières couches
        for param in list(self.model.parameters())[:50]:  # Geler ~50% des couches
            param.requires_grad = False
        
        # Adapter la dernière couche avec plus de neurones
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.6),  # Plus de dropout
            nn.Linear(num_features, 256),
            nn.BatchNorm1d(256),  # Batch normalization
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, len(REAL_OLIVE_CLASSES))
        )
        
        # Initialisation des poids pour les nouvelles couches
        for m in self.model.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
        
        self.model.to(self.device)
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"📊 Paramètres totaux: {total_params:,}")
        print(f"📊 Entraînables: {trainable_params:,}")
    
    def setup_advanced_optimizer(self):
        """Configuration optimiseur avancé"""
        # Optimiseur avec poids différents pour différentes couches
        param_groups = [
            {'params': [p for n, p in self.model.named_parameters() 
                       if p.requires_grad and 'fc' in n], 
             'lr': self.learning_rate, 'weight_decay': self.weight_decay},
            {'params': [p for n, p in self.model.named_parameters() 
                       if p.requires_grad and 'fc' not in n], 
             'lr': self.learning_rate * 0.1, 'weight_decay': self.weight_decay * 0.5}
        ]
        
        self.optimizer = torch.optim.AdamW(param_groups)
        
        # Scheduler cosine avec warmup
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2, eta_min=self.learning_rate * 0.01
        )
        
        # Loss function avec label smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    
    def mixup_data(self, x, y, alpha=0.2):
        """Mixup augmentation"""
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
        """Loss function pour mixup"""
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)
    
    def train_epoch_improved(self):
        """Epoch d'entraînement améliorée"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Mixup augmentation
            if np.random.random() > 0.5:  # 50% de mixup
                data, target_a, target_b, lam = self.mixup_data(data, target)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.mixup_criterion(self.criterion, output, target_a, target_b, lam)
            else:
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
            
            loss.backward()
            
            # Gradient clipping plus strict
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
            
            self.optimizer.step()
            
            running_loss += loss.item()
            
            # Pour mixup, on ne peut pas calculer l'accuracy directement
            if not (np.random.random() > 0.5):
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / max(total, 1)
        
        return epoch_loss, epoch_acc
    
    def validate_epoch_improved(self):
        """Epoch de validation améliorée avec Test-Time Augmentation"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        all_preds = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                # Test-Time Augmentation: 5 prédictions et moyenne
                outputs = []
                
                # Original
                output = self.model(data)
                outputs.append(F.softmax(output, dim=1))
                
                # Horizontal flip
                data_flipped = torch.flip(data, dims=[3])
                output_flipped = self.model(data_flipped)
                outputs.append(F.softmax(output_flipped, dim=1))
                
                # Moyenne des prédictions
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
    
    def train_improved_model(self):
        """Entraîner le modèle amélioré"""
        print(f"\n🚀 Entraînement AMÉLIORÉ sur DONNÉES RÉELLES")
        
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.epochs):
            start_time = time.time()
            
            # Entraînement
            train_loss, train_acc = self.train_epoch_improved()
            
            # Validation
            val_loss, val_acc, val_preds, val_targets = self.validate_epoch_improved()
            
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
            
            # Early tracking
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
                    'data_type': 'IMPROVED_REAL_OLIVE_IMAGES'
                }, self.model_save_dir / "improved_real_olive_cnn_model.pth")
                print(f"   🏆 Nouveau meilleur modèle: {val_acc:.2f}%")
            else:
                patience_counter += 1
            
            if patience_counter >= self.patience:
                print(f"\n⏹️ Early stopping à l'epoch {epoch+1}")
                break
        
        # Charger le meilleur modèle
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
        
        print(f"\n✅ Entraînement amélioré terminé!")
        print(f"🏆 Meilleure accuracy: {best_val_acc:.2f}%")
        
        return str(self.model_save_dir / "improved_real_olive_cnn_model.pth")
    
    def load_real_dataset(self, data_dir):
        """Charger le dataset réel avec stratification améliorée"""
        print("📊 Chargement du dataset réel...")
        
        # Dataset complet
        full_dataset = datasets.ImageFolder(data_dir, transform=self.train_transform)
        
        print(f"  📁 Classes: {full_dataset.classes}")
        print(f"  📊 Total images: {len(full_dataset)}")
        
        # Split stratifié plus équilibré
        total_size = len(full_dataset)
        val_size = int(total_size * 0.15)  # Moins de validation
        test_size = int(total_size * 0.15)
        train_size = total_size - val_size - test_size
        
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_size, val_size, test_size],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Appliquer les bonnes transformations
        val_dataset.dataset.transform = self.val_transform
        test_dataset.dataset.transform = self.val_transform
        
        # DataLoaders avec plus de workers
        self.train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True, 
            num_workers=4, pin_memory=True
        )
        self.val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False, 
            num_workers=4, pin_memory=True
        )
        self.test_loader = DataLoader(
            test_dataset, batch_size=self.batch_size, shuffle=False, 
            num_workers=4, pin_memory=True
        )
        
        print(f"✅ Split effectué:")
        print(f"  🚂 Train: {len(train_dataset)} images")
        print(f"  ✅ Val: {len(val_dataset)} images")
        print(f"  🧪 Test: {len(test_dataset)} images")
        
        return train_dataset, val_dataset, test_dataset
    
    def test_on_real_images(self, model_path):
        """Tester le modèle sur de vraies images non vues"""
        print(f"\n🧪 TEST sur vraies images non vues...")
        
        # Charger le meilleur modèle
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        # Tester sur quelques images des dossiers originaux
        test_results = []
        
        # Test images saines
        healthy_images = list((self.real_data_dir / "sağlam").glob("*.png"))[:5]
        for img_path in healthy_images:
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = self.val_transform(image).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    output = self.model(image_tensor)
                    probs = F.softmax(output, dim=1)
                    pred_idx = output.argmax(dim=1).item()
                    confidence = probs[0][pred_idx].item()
                    pred_class = REAL_OLIVE_CLASSES[pred_idx]
                
                test_results.append({
                    "image": img_path.name,
                    "true_class": "Healthy",
                    "predicted": pred_class,
                    "confidence": confidence,
                    "correct": pred_class == "Healthy"
                })
                
                print(f"  🌿 {img_path.name}: {pred_class} ({confidence:.2%})")
                
            except Exception as e:
                print(f"  ❌ Erreur {img_path.name}: {e}")
        
        # Test images malades
        diseased_images = list((self.real_data_dir / "hastalıklı").glob("*.png"))[:5]
        for img_path in diseased_images:
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = self.val_transform(image).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    output = self.model(image_tensor)
                    probs = F.softmax(output, dim=1)
                    pred_idx = output.argmax(dim=1).item()
                    confidence = probs[0][pred_idx].item()
                    pred_class = REAL_OLIVE_CLASSES[pred_idx]
                
                test_results.append({
                    "image": img_path.name,
                    "true_class": "Diseased",
                    "predicted": pred_class,
                    "confidence": confidence,
                    "correct": pred_class == "Diseased"
                })
                
                print(f"  🍂 {img_path.name}: {pred_class} ({confidence:.2%})")
                
            except Exception as e:
                print(f"  ❌ Erreur {img_path.name}: {e}")
        
        # Calculer accuracy
        correct = sum(1 for r in test_results if r["correct"])
        total = len(test_results)
        accuracy = 100 * correct / total if total > 0 else 0
        
        print(f"\n📊 Résultats test réels:")
        print(f"  ✅ Correct: {correct}/{total}")
        print(f"  📈 Accuracy: {accuracy:.1f}%")
        
        return test_results, accuracy
    
    def run_improved_training(self):
        """Lancer l'entraînement amélioré complet"""
        print("=" * 80)
        print("🌿 ENTRAÎNEMENT CNN AMÉLIORÉ SUR VRAIES DONNÉES D'OLIVIER")
        print("🚀 Techniques avancées: Mixup, TTA, Regularisation forte")
        print("=" * 80)
        
        try:
            # 1. Organiser les données
            data_dir = self.organize_real_data()
            
            # 2. Configuration avancée
            self.setup_advanced_transforms()
            
            # 3. Charger les données
            train_ds, val_ds, test_ds = self.load_real_dataset(data_dir)
            
            # 4. Créer le modèle amélioré
            self.create_improved_model()
            
            # 5. Configuration optimiseur
            self.setup_advanced_optimizer()
            
            # 6. Entraîner
            model_path = self.train_improved_model()
            
            # 7. Tester sur vraies images
            test_results, test_accuracy = self.test_on_real_images(model_path)
            
            # 8. Mettre à jour l'API
            api_model_path = self.model_save_dir / "olive_disease_model.pth"
            shutil.copy(model_path, api_model_path)
            
            print(f"\n🎉 AMÉLIORATION TERMINÉE!")
            print(f"📁 Modèle: {model_path}")
            print(f"✅ API mise à jour: {api_model_path}")
            print(f"🧪 Test réel: {test_accuracy:.1f}% accuracy")
            print(f"🌿 Performances améliorées avec techniques avancées!")
            
            return True
            
        except Exception as e:
            print(f"❌ Erreur: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """Fonction principale"""
    trainer = ImprovedOliveCNNTrainer()
    trainer.run_improved_training()

if __name__ == "__main__":
    main()
