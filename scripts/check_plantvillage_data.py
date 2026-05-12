#!/usr/bin/env python3
"""
Script pour vérifier que les données PlantVillage sont bien copiées
et prêtes pour l'entraînement
"""

import os
from pathlib import Path
import json

def check_plantvillage_data():
    """Vérifier les données PlantVillage"""
    print("🔍 Vérification des données PlantVillage...")
    
    base_dir = Path("data/REAL_olive_dataset_ONLY")
    
    # Classes attendues de PlantVillage
    expected_classes = {
        "Healthy": "field_photos",
        "Peacock_spot": "field_photos", 
        "Anthracnose": "field_photos"
    }
    
    results = {
        "total_images": 0,
        "by_class": {},
        "ready_for_training": False,
        "missing_classes": [],
        "recommendations": []
    }
    
    print("\n📁 Analyse des dossiers:")
    
    for class_name, subdir in expected_classes.items():
        class_dir = base_dir / class_name / subdir
        
        if class_dir.exists():
            # Compter les images
            image_files = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            count = len(image_files)
            results["by_class"][class_name] = count
            results["total_images"] += count
            
            if count > 0:
                print(f"  ✅ {class_name}/{subdir}: {count} images")
            else:
                print(f"  ❌ {class_name}/{subdir}: Dossier vide")
                results["missing_classes"].append(class_name)
        else:
            print(f"  ❌ {class_name}/{subdir}: Dossier manquant")
            results["missing_classes"].append(class_name)
            results["by_class"][class_name] = 0
    
    # Évaluation
    print(f"\n📊 Résumé:")
    print(f"  Total images: {results['total_images']}")
    print(f"  Classes trouvées: {len([c for c in results['by_class'].values() if c > 0])}/3")
    
    # Recommandations
    if results["total_images"] == 0:
        print(f"\n❌ AUCUNE DONNÉE TROUVÉE")
        print(f"📋 Actions requises:")
        print(f"   1. Téléchargez PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset")
        print(f"   2. Extrayez le ZIP")
        print(f"   3. Copiez les dossiers Olive___* vers data/REAL_olive_dataset_ONLY/")
        results["recommendations"].append("Téléchargez PlantVillage")
        
    elif results["total_images"] < 50:
        print(f"\n⚠️ PEU DE DONNÉES")
        print(f"📋 Améliorez avec:")
        print(f"   - Plus de classes PlantVillage")
        print(f"   - Ajoutez EPPO Database")
        results["recommendations"].append("Ajoutez plus de données")
        
    elif len(results["missing_classes"]) > 0:
        print(f"\n⚠️ CLASSES MANQUANTES")
        print(f"   Manquant: {', '.join(results['missing_classes'])}")
        results["recommendations"].append("Complétez les classes manquantes")
        
    else:
        print(f"\n✅ DONNÉES DISPONIBLES")
        results["ready_for_training"] = True
        
        if results["total_images"] >= 150:
            print(f"🎉 EXCELLENT! {results['total_images']} images - Prêt pour entraînement")
        elif results["total_images"] >= 50:
            print(f"✅ BON! {results['total_images']} images - Entraînement possible")
        else:
            print(f"⚠️ MINIMAL! {results['total_images']} images - Performance limitée")
    
    # Sauvegarder les résultats
    results_path = base_dir / "plantvillage_check_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n📄 Résultats sauvegardés: {results_path}")
    
    return results

def show_next_steps(results):
    """Montrer les prochaines étapes"""
    print(f"\n🎯 PROCHAINES ÉTAPES:")
    
    if results["ready_for_training"]:
        print(f"🚀 LANCEZ L'ENTRAÎNEMENT:")
        print(f"   cd /home/wiem/Desktop/chatbot_ezzayra")
        print(f"   source venv/bin/activate")
        print(f"   python scripts/train_final_real_model.py")
        
        if results["total_images"] >= 150:
            print(f"\n🎉 ATTENDEZ-VOUS À 70-80% ACCURACY!")
        else:
            print(f"\n📊 ATTENDEZ-VOUS À 50-70% ACCURACY")
    
    else:
        print(f"📋 TERMINEZ LA COLLECTE:")
        for rec in results["recommendations"]:
            print(f"   - {rec}")
        
        print(f"\n📖 Suivez: PLANTVILLAGE_QUICK_START.md")

def main():
    """Fonction principale"""
    print("=" * 60)
    print("🌿 VÉRIFICATION DONNÉES PLANTVILLAGE")
    print("=" * 60)
    
    results = check_plantvillage_data()
    show_next_steps(results)

if __name__ == "__main__":
    main()
