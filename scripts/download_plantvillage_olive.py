#!/usr/bin/env python3
"""
Téléchargement automatique du dataset PlantVillage et extraction des images d'olivier
Source: https://github.com/spMohanty/PlantVillage-Dataset
"""

import os
import shutil
from pathlib import Path
import requests
import zipfile
import json
from PIL import Image
import time

class PlantVillageOliveDownloader:
    """Téléchargeur PlantVillage pour images d'olivier"""
    
    def __init__(self):
        self.base_dir = Path("data/REAL_olive_dataset_ONLY")
        self.temp_dir = Path("temp_plantvillage")
        
        # Configuration PlantVillage
        self.github_repo = "https://github.com/spMohanty/PlantVillage-Dataset"
        self.raw_url = "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/"
        
        # Classes d'olivier dans PlantVillage
        self.olive_classes = [
            "Olive___healthy",
            "Olive___Peacock_spot", 
            "Olive___Anthracnose"
        ]
        
        # Mapping vers nos classes
        self.class_mapping = {
            "Olive___healthy": "Healthy",
            "Olive___Peacock_spot": "Peacock_spot",
            "Olive___Anthracnose": "Anthracnose"
        }
        
        # Statistiques
        self.stats = {
            "downloaded": 0,
            "copied": 0,
            "failed": 0,
            "by_class": {}
        }
    
    def download_plantvillage_zip(self):
        """Télécharger le ZIP PlantVillage"""
        print("📥 Téléchargement du dataset PlantVillage...")
        
        # URL de téléchargement direct
        zip_url = "https://github.com/spMohanty/PlantVillage-Dataset/archive/refs/heads/master.zip"
        
        try:
            # Créer le répertoire temporaire
            self.temp_dir.mkdir(exist_ok=True)
            zip_path = self.temp_dir / "PlantVillage-Dataset.zip"
            
            print(f"  🌐 Téléchargement depuis: {zip_url}")
            print(f"  📁 Sauvegarde dans: {zip_path}")
            
            # Télécharger avec progress bar
            response = requests.get(zip_url, stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            downloaded = 0
            
            with open(zip_path, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            percent = (downloaded / total_size) * 100
                            print(f"    ⏳ {percent:.1f}% ({downloaded//1024//1024}MB/{total_size//1024//1024}MB)", end='\r')
            
            print(f"\n  ✅ Téléchargement terminé: {zip_path}")
            return zip_path
            
        except Exception as e:
            print(f"    ❌ Erreur téléchargement: {e}")
            return None
    
    def extract_plantvillage_zip(self, zip_path):
        """Extraire le ZIP PlantVillage"""
        print("📂 Extraction du dataset...")
        
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(self.temp_dir)
            
            extracted_dir = self.temp_dir / "PlantVillage-Dataset-master"
            if extracted_dir.exists():
                print(f"  ✅ Extrait dans: {extracted_dir}")
                return extracted_dir
            else:
                print(f"  ❌ Répertoire extrait non trouvé")
                return None
                
        except Exception as e:
            print(f"    ❌ Erreur extraction: {e}")
            return None
    
    def copy_olive_images(self, plantvillage_dir):
        """Copier uniquement les images d'olivier"""
        print("🌿 Copie des images d'olivier...")
        
        raw_dir = plantvillage_dir / "raw" / "color"
        
        if not raw_dir.exists():
            print(f"  ❌ Répertoire raw/color non trouvé: {raw_dir}")
            return False
        
        total_copied = 0
        
        for olive_class in self.olive_classes:
            source_dir = raw_dir / olive_class
            target_class = self.class_mapping[olive_class]
            target_dir = self.base_dir / target_class / "field_photos"
            
            # Créer le répertoire cible
            target_dir.mkdir(parents=True, exist_ok=True)
            
            if source_dir.exists():
                # Lister les images
                image_files = list(source_dir.glob("*.jpg")) + list(source_dir.glob("*.JPG"))
                
                print(f"  📸 {olive_class} → {target_class}: {len(image_files)} images")
                
                copied_count = 0
                for img_path in image_files:
                    try:
                        # Vérifier que l'image est valide
                        with Image.open(img_path) as img:
                            # Copier l'image
                            target_path = target_dir / img_path.name
                            shutil.copy2(img_path, target_path)
                            copied_count += 1
                            
                            # Créer les métadonnées
                            metadata = {
                                "filename": img_path.name,
                                "source": "PlantVillage_Dataset",
                                "source_url": self.github_repo,
                                "original_class": olive_class,
                                "mapped_class": target_class,
                                "collection_date": time.strftime("%Y-%m-%d"),
                                "authenticity": "scientific_dataset",
                                "image_size": list(img.size),
                                "verification": "plantvillage_official"
                            }
                            
                            metadata_path = target_path.with_suffix('.json')
                            with open(metadata_path, 'w') as f:
                                json.dump(metadata, f, indent=2)
                    
                    except Exception as e:
                        print(f"    ❌ Erreur copie {img_path}: {e}")
                        self.stats["failed"] += 1
                
                self.stats["copied"] += copied_count
                self.stats["by_class"][target_class] = copied_count
                total_copied += copied_count
                
                print(f"    ✅ {copied_count} images copiées")
            else:
                print(f"  ❌ Répertoire source non trouvé: {source_dir}")
                self.stats["by_class"][target_class] = 0
        
        print(f"\n  🎉 Total images copiées: {total_copied}")
        return total_copied > 0
    
    def cleanup_temp_files(self):
        """Nettoyer les fichiers temporaires"""
        print("🧹 Nettoyage des fichiers temporaires...")
        
        try:
            if self.temp_dir.exists():
                shutil.rmtree(self.temp_dir)
                print(f"  ✅ Répertoire temporaire supprimé: {self.temp_dir}")
        except Exception as e:
            print(f"  ❌ Erreur nettoyage: {e}")
    
    def verify_download(self):
        """Vérifier que les images ont été téléchargées"""
        print("🔍 Vérification du téléchargement...")
        
        total_images = 0
        for class_name in self.class_mapping.values():
            class_dir = self.base_dir / class_name / "field_photos"
            if class_dir.exists():
                count = len(list(class_dir.glob("*.jpg")))
                total_images += count
                print(f"  📸 {class_name}: {count} images")
            else:
                print(f"  ❌ {class_name}: Répertoire manquant")
        
        print(f"\n  📊 Total images: {total_images}")
        
        if total_images >= 100:
            print(f"  🎉 EXCELLENT! Dataset suffisant pour entraînement")
        elif total_images >= 50:
            print(f"  ✅ BON! Dataset utilisable")
        elif total_images > 0:
            print(f"  ⚠️ MINIMAL! Dataset limité mais utilisable")
        else:
            print(f"  ❌ ÉCHEC! Aucune image téléchargée")
        
        return total_images > 0
    
    def save_download_report(self):
        """Sauvegarder le rapport de téléchargement"""
        report = {
            "download_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "source": "PlantVillage Dataset",
            "source_url": self.github_repo,
            "statistics": self.stats,
            "classes_mapped": self.class_mapping,
            "total_images": self.stats["copied"],
            "authenticity": "official_scientific_dataset"
        }
        
        report_path = self.base_dir / "plantvillage_download_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Rapport sauvegardé: {report_path}")
    
    def run_download_process(self):
        """Lancer le processus complet"""
        print("=" * 70)
        print("🌿 TÉLÉCHARGEMENT PLANTVILLAGE - IMAGES OLIVIER")
        print("🔬 Source scientifique officielle")
        print("=" * 70)
        
        start_time = time.time()
        
        try:
            # 1. Télécharger le ZIP
            zip_path = self.download_plantvillage_zip()
            if not zip_path:
                return False
            
            # 2. Extraire le ZIP
            plantvillage_dir = self.extract_plantvillage_zip(zip_path)
            if not plantvillage_dir:
                return False
            
            # 3. Copier les images d'olivier
            success = self.copy_olive_images(plantvillage_dir)
            if not success:
                return False
            
            # 4. Nettoyer les fichiers temporaires
            self.cleanup_temp_files()
            
            # 5. Vérifier le téléchargement
            verification = self.verify_download()
            
            # 6. Sauvegarder le rapport
            self.save_download_report()
            
            elapsed_time = time.time() - start_time
            
            if verification:
                print(f"\n🎉 SUCCÈS COMPLET!")
                print(f"⏰ Temps total: {elapsed_time:.1f} secondes")
                print(f"📁 Images dans: {self.base_dir}")
                print(f"🚀 Prêt pour entraînement:")
                print(f"   python scripts/train_final_real_model.py")
                return True
            else:
                print(f"\n❌ ÉCHEC - Aucune image copiée")
                return False
                
        except Exception as e:
            print(f"\n❌ Erreur processus: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """Fonction principale"""
    downloader = PlantVillageOliveDownloader()
    success = downloader.run_download_process()
    
    if success:
        print(f"\n🎯 PROCHAINE ÉTAPE:")
        print(f"   python scripts/train_final_real_model.py")
    else:
        print(f"\n📋 Vérifiez:")
        print(f"   - Connexion internet")
        print(f"   - Espace disque disponible")
        print(f"   - Permissions d'écriture")

if __name__ == "__main__":
    main()
