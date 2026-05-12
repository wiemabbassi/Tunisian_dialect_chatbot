#!/usr/bin/env python3
"""
Script pour entraîner le CNN sur les données réelles de maladies d'olivier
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
import argparse
import json
import time

# Classes de maladies
OLIVE_DISEASE_CLASSES = [
    "Healthy",
    "Peacock spot", 
    "Anthracnose",
    "Verticillium wilt",
    "Olive leaf spot",
    "Olive knot"
]

class RealOliveCNNTrainer:
    """Trainer pour CNN sur données réelles d'olivier"""
    
    def __init__(self, data_dir: str, model_save_dir: str = "data/models"):
        self.data_dir = Path(data_dir)
        self.model_save_dir = Path(model_save_dir)
        self.model_save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Utilisation du device: {self.device}")
        
        # Modèle et données
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        # Historique
        self.history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        
        # Hyperparamètres
        self.batch_size = 32
        self.learning_rate = 0.001
        self.epochs = 50
        
    def setup_data_transforms(self):
        """Configurer les transformations pour données réelles"""
        
        # Transformations agressives pour l'entraînement
        self.train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(224),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=25),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Transformations pour validation/test
        self.val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def prepare_real_data(self, test_size: float = 0.2, val_size: float = 0.15):
        """Préparer les données réelles avec split équilibré"""
        
        print(f"📁 Chargement des données depuis: {self.data_dir}")
        
        # Vérifier que le dataset existe
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Dataset non trouvé: {self.data_dir}")
        
        # Charger le dataset complet
        full_dataset = datasets.ImageFolder(
            root=str(self.data_dir),
            transform=self.val_transform
        )
        
        print(f"📊 Dataset trouvé: {len(full_dataset)} images")
        print(f"📋 Classes: {full_dataset.classes}")
        
        # Calculer les tailles
        total_size = len(full_dataset)
        test_size_abs = int(total_size * test_size)
        val_size_abs = int(total_size * val_size)
        train_size = total_size - test_size_abs - val_size_abs
        
        # Split stratifié
        train_dataset, val_dataset, test_dataset = random_split(
            full_dataset, [train_size, val_size_abs, test_size_abs],
            generator=torch.Generator().manual_seed(42)
        )
        
        # Appliquer les transformations appropriées
        train_dataset.dataset.transform = self.train_transform
        
        # DataLoaders avec poids pour classes déséquilibrées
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
        print(f"   - Train: {len(train_dataset)} images")
        print(f"   - Val: {len(val_dataset)} images") 
        print(f"   - Test: {len(test_dataset)} images")
        
        # Calculer les poids de classes
        self.class_weights = self._calculate_class_weights(train_dataset)
        
        return train_dataset, val_dataset, test_dataset
    
    def _calculate_class_weights(self, dataset):
        """Calculer les poids pour classes déséquilibrées"""
        from collections import Counter
        
        # Compter les échantillons par classe
        targets = [dataset.dataset.targets[i] for i in dataset.indices]
        class_counts = Counter(targets)
        
        # Calculer les poids inverses
        total_samples = len(targets)
        num_classes = len(class_counts)
        
        class_weights = []
        for i in range(num_classes):
            weight = total_samples / (num_classes * class_counts.get(i, 1))
            class_weights.append(weight)
        
        class_weights = torch.FloatTensor(class_weights).to(self.device)
        print(f"📊 Poids de classes: {class_weights.cpu().numpy()}")
        
        return class_weights
    
    def create_improved_model(self):
        """Créer un modèle CNN amélioré pour données réelles"""
        
        # Utiliser ResNet50 plus puissant pour données réelles
        self.model = models.resnet50(pretrained=True)
        
        # Geler les premières couches (transfer learning)
        for param in list(self.model.parameters())[:-10]:
            param.requires_grad = False
        
        # Remplacer la dernière couche avec plus de neurones
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, len(OLIVE_DISEASE_CLASSES))
        )
        
        self.model.to(self.device)
        print("🧠 Modèle ResNet50 amélioré créé pour données réelles")
        
        # Compter les paramètres entraînables
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"📊 Paramètres totaux: {total_params:,}")
        print(f"📊 Paramètres entraînables: {trainable_params:,}")
    
    def train_with_advanced_techniques(self):
        """Entraînement avec techniques avancées"""
        
        # Criterion avec poids de classes
        criterion = nn.CrossEntropyLoss(weight=self.class_weights)
        
        # Optimiseur avec weight decay
        optimizer = torch.optim.AdamW(
            self.model.parameters(), 
            lr=self.learning_rate, 
            weight_decay=0.01
        )
        
        # Scheduler avec réduction de LR
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5, verbose=True
        )
        
        # Early stopping
        best_val_acc = 0.0
        patience_counter = 0
        max_patience = 10
        
        print(f"\n🚀 Début entraînement pour {self.epochs} epochs...")
        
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
            
            print(f"Epoch {epoch+1:2d}/{self.epochs:2d} ({epoch_time:.1f}s) | "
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
                    'history': self.history
                }, self.model_save_dir / "best_real_olive_model.pth")
                print(f"   🏆 Nouveau meilleur modèle: {val_acc:.2f}%")
            else:
                patience_counter += 1
            
            if patience_counter >= max_patience:
                print(f"\n⏹️ Early stopping à l'epoch {epoch+1}")
                break
        
        # Charger le meilleur modèle
        checkpoint = torch.load(self.model_save_dir / "best_real_olive_model.pth")
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"\n✅ Entraînement terminé! Meilleure accuracy: {best_val_acc:.2f}%")
        
        return str(self.model_save_dir / "best_real_olive_model.pth")
    
    def train_epoch(self, criterion, optimizer):
        """Une epoch d'entraînement"""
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
            
            # Gradient clipping pour éviter l'explosion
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
        """Une epoch de validation"""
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
    
    def comprehensive_evaluation(self):
        """Évaluation complète sur le jeu de test"""
        print("\n📊 Évaluation complète sur le jeu de test...")
        
        self.model.eval()
        all_preds = []
        all_targets = []
        all_probs = []
        
        with torch.no_grad():
            for data, target in self.test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                probs = torch.nn.functional.softmax(output, dim=1)
                pred = output.argmax(dim=1)
                
                all_preds.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Rapport de classification détaillé
        print("\n📋 Rapport de Classification:")
        report = classification_report(
            all_targets, all_preds, 
            target_names=OLIVE_DISEASE_CLASSES,
            digits=4,
            output_dict=True
        )
        
        # Affichage formaté
        for class_name in OLIVE_DISEASE_CLASSES:
            if class_name in report:
                metrics = report[class_name]
                print(f"  {class_name:15s}: P={metrics['precision']:.3f} R={metrics['recall']:.3f} F1={metrics['f1-score']:.3f}")
        
        print(f"\n  Accuracy globale: {report['accuracy']:.3f}")
        print(f"  Macro avg F1: {report['macro avg']['f1-score']:.3f}")
        
        # Matrice de confusion
        cm = confusion_matrix(all_targets, all_preds)
        self.plot_confusion_matrix(cm)
        
        # Courbes d'apprentissage
        self.plot_learning_curves()
        
        # Analyse par confiance
        self.analyze_predictions_confidence(all_targets, all_preds, all_probs)
        
        # Sauvegarder les résultats
        results = {
            "classification_report": report,
            "confusion_matrix": cm.tolist(),
            "history": self.history
        }
        
        with open(self.model_save_dir / "real_model_results.json", 'w') as f:
            json.dump(results, f, indent=2)
        
        return results
    
    def plot_confusion_matrix(self, cm):
        """Tracer la matrice de confusion"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=OLIVE_DISEASE_CLASSES, 
                   yticklabels=OLIVE_DISEASE_CLASSES)
        plt.title('Matrice de Confusion - Données Réelles')
        plt.ylabel('Vraie Classe')
        plt.xlabel('Classe Prédite')
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'real_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_learning_curves(self):
        """Tracer les courbes d'apprentissage"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss
        ax1.plot(self.history["train_loss"], label='Train Loss', color='blue', linewidth=2)
        ax1.plot(self.history["val_loss"], label='Val Loss', color='red', linewidth=2)
        ax1.set_title('Courbe de Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy
        ax2.plot(self.history["train_acc"], label='Train Acc', color='blue', linewidth=2)
        ax2.plot(self.history["val_acc"], label='Val Acc', color='red', linewidth=2)
        ax2.set_title('Courbe de Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.model_save_dir / 'real_learning_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_predictions_confidence(self, targets, preds, probs):
        """Analyser la confiance des prédictions"""
        print("\n📈 Analyse de confiance:")
        
        confidences = np.max(probs, axis=1)
        correct_mask = np.array(targets) == np.array(preds)
        
        avg_confidence_correct = np.mean(confidences[correct_mask])
        avg_confidence_incorrect = np.mean(confidences[~correct_mask])
        
        print(f"  Confiance moyenne (prédictions correctes): {avg_confidence_correct:.3f}")
        print(f"  Confiance moyenne (prédictions incorrectes): {avg_confidence_incorrect:.3f}")
        
        # Distribution de confiance
        high_conf_threshold = 0.8
        high_conf_mask = confidences > high_conf_threshold
        high_conf_accuracy = np.mean(np.array(targets)[high_conf_mask] == np.array(preds)[high_conf_mask])
        
        print(f"  Accuracy avec confiance > {high_conf_threshold}: {high_conf_accuracy:.3f}")
        print(f"  Pourcentage prédictions haute confiance: {np.mean(high_conf_mask):.3f}")

def main():
    """Fonction principale"""
    parser = argparse.ArgumentParser(description='Entraîner CNN sur données réelles olivier')
    parser.add_argument('--data_dir', type=str, default='data/real_olive_dataset',
                       help='Répertoire des données réelles')
    parser.add_argument('--epochs', type=int, default=50, help='Nombre depochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Taille de batch')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("🌿 ENTRAÎNEMENT CNN SUR DONNÉES RÉELLES MALADIES OLIVIER")
    print("=" * 70)
    
    # Vérifier que les données existent
    if not Path(args.data_dir).exists():
        print(f"❌ Dataset non trouvé: {args.data_dir}")
        print("📥 Lancez d'abord: python scripts/real_data_scraper.py")
        return
    
    # Créer le trainer
    trainer = RealOliveCNNTrainer(args.data_dir)
    trainer.epochs = args.epochs
    trainer.batch_size = args.batch_size
    trainer.learning_rate = args.lr
    
    try:
        # Préparer les données
        trainer.setup_data_transforms()
        train_ds, val_ds, test_ds = trainer.prepare_real_data()
        
        # Créer le modèle
        trainer.create_improved_model()
        
        # Entraîner
        model_path = trainer.train_with_advanced_techniques()
        
        # Évaluer
        results = trainer.comprehensive_evaluation()
        
        print(f"\n🎉 ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
        print(f"📁 Modèle sauvegardé: {model_path}")
        print(f"📊 Résultats détaillés: {trainer.model_save_dir / 'real_model_results.json'}")
        
        # Mettre à jour le modèle de l'API
        import shutil
        api_model_path = "data/models/olive_disease_model.pth"
        shutil.copy(model_path, api_model_path)
        print(f"✅ Modèle API mis à jour: {api_model_path}")
        
    except Exception as e:
        print(f"❌ Erreur pendant l'entraînement: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
