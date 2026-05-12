#!/usr/bin/env python3
"""
Chercher des datasets d'olivier disponibles et créer un plan d'action
"""

import requests
import json
from pathlib import Path
import time

class OliveDatasetFinder:
    """Chercheur de datasets d'olivier"""
    
    def __init__(self):
        self.output_dir = Path("data")
        
        # Sources potentielles de datasets d'olivier
        self.potential_sources = {
            "kaggle": {
                "name": "Kaggle Datasets",
                "search_urls": [
                    "https://www.kaggle.com/datasets?search=olive+disease",
                    "https://www.kaggle.com/datasets?search=olive+tree",
                    "https://www.kaggle.com/datasets?search=olea+europaea"
                ],
                "manual_download": True,
                "note": "Recherche manuelle requise - API Kaggle limitée"
            },
            "github": {
                "name": "GitHub Repositories",
                "search_urls": [
                    "https://github.com/search?q=olive+disease+dataset",
                    "https://github.com/search?q=olive+tree+classification",
                    "https://github.com/search?q=olea+europaea+ml"
                ],
                "manual_download": True,
                "note": "Plusieurs repos académiques possibles"
            },
            "huggingface": {
                "name": "Hugging Face Datasets",
                "search_urls": [
                    "https://huggingface.co/datasets?search=olive",
                    "https://huggingface.co/datasets?search=plant+disease"
                ],
                "api_available": True,
                "note": "API disponible pour recherche automatique"
            },
            "papers_with_code": {
                "name": "Papers with Code",
                "search_urls": [
                    "https://paperswithcode.com/task?task=plant+disease+classification",
                    "https://paperswithcode.com/dataset?q=olive"
                ],
                "manual_download": True,
                "note": "Datasets académiques avec papiers"
            },
            "zenodo": {
                "name": "Zenodo Research Data",
                "search_urls": [
                    "https://zenodo.org/search?page=1&size=20&q=olive+disease",
                    "https://zenodo.org/search?page=1&size=20&q=olea+europaea"
                ],
                "api_available": True,
                "note": "Données de recherche ouvertes"
            }
        }
    
    def create_olive_dataset_plan(self):
        """Créer un plan pour obtenir des données d'olivier"""
        plan = {
            "current_status": {
                "archive_zip_analyzed": True,
                "contains": "Cherry dataset (not olive)",
                "olive_data_found": False,
                "action_required": "Find olive-specific dataset"
            },
            "immediate_actions": [
                {
                    "priority": "HIGH",
                    "action": "Search Kaggle manually",
                    "url": "https://www.kaggle.com/datasets?search=olive+disease",
                    "expected_result": "Find olive disease dataset",
                    "time_estimate": "10-15 minutes"
                },
                {
                    "priority": "HIGH", 
                    "action": "Check Hugging Face",
                    "url": "https://huggingface.co/datasets?search=olive",
                    "expected_result": "Find plant disease datasets with olive",
                    "time_estimate": "5-10 minutes"
                },
                {
                    "priority": "MEDIUM",
                    "action": "Search GitHub repositories",
                    "url": "https://github.com/search?q=olive+disease+dataset",
                    "expected_result": "Find academic repositories",
                    "time_estimate": "15-20 minutes"
                }
            ],
            "alternative_solutions": [
                {
                    "option": "Create custom olive dataset",
                    "method": "Take photos of olive trees",
                    "time_estimate": "2-3 hours",
                    "quality": "High - real photos"
                },
                {
                    "option": "Contact agricultural institutions",
                    "method": "Email universities/research centers",
                    "time_estimate": "1-2 weeks",
                    "quality": "Very high - expert validated"
                },
                {
                    "option": "Use plant disease datasets as proxy",
                    "method": "Train on similar leaf diseases",
                    "time_estimate": "Available now",
                    "quality": "Medium - different species"
                }
            ],
            "dataset_requirements": {
                "minimum_images_per_class": 50,
                "ideal_images_per_class": 200,
                "required_classes": [
                    "Healthy",
                    "Peacock_spot", 
                    "Anthracnose",
                    "Verticillium_wilt",
                    "Olive_leaf_spot",
                    "Olive_knot"
                ],
                "image_quality": "Minimum 500x500 pixels",
                "authenticity": "Real photos only"
            }
        }
        
        plan_path = self.output_dir / "olive_dataset_plan.json"
        with open(plan_path, 'w', encoding='utf-8') as f:
            json.dump(plan, f, indent=2, ensure_ascii=False)
        
        print(f"📋 Plan créé: {plan_path}")
        return plan
    
    def create_quick_search_guide(self):
        """Créer un guide de recherche rapide"""
        guide_content = """# 🔍 GUIDE RAPIDE - DATASETS OLIVIER

## ❌ STATUT ACTUEL
- `archive.zip` contient des **CERISES**, pas des oliviers
- Aucune donnée d'olivier trouvée automatiquement
- Recherche manuelle requise

## 🎯 ACTIONS IMMÉDIATES (15-30 minutes)

### 1. KAGGLE (Priorité HAUTE)
**URL**: https://www.kaggle.com/datasets?search=olive+disease

**Étapes**:
1. Ouvrez l'URL dans votre navigateur
2. Cherchez "olive disease dataset"
3. Vérifiez la taille et les classes
4. Téléchargez si pertinent

### 2. HUGGING FACE (Priorité HAUTE)  
**URL**: https://huggingface.co/datasets?search=olive

**Étapes**:
1. Cherchez "olive" ou "plant disease"
2. Vérifiez les datasets disponibles
3. Utilisez API si disponible

### 3. GITHUB (Priorité MOYENNE)
**URL**: https://github.com/search?q=olive+disease+dataset

**Étapes**:
1. Cherchez repos académiques
2. Vérifiez les liens de téléchargement
3. Clonez si dataset complet

## 📊 CRITÈRES DE SÉLECTION

### ✅ BON DATASET:
- Contient des images d'olivier
- Au moins 50 images par classe
- Classes: Healthy, Peacock_spot, Anthracnose, etc.
- Images >= 500x500 pixels
- Format .jpg ou .png

### ❌ MAUVAIS DATASET:
- Autres cultures (cerise, tomate, etc.)
- Moins de 20 images par classe
- Images trop petites
- Classes non pertinentes

## 🚀 PLAN B - CRÉATION MANUELLE

Si aucun dataset trouvé:
1. **Prenez des photos** d'oliviers malades (2-3 heures)
2. **Organisez** par classe dans `data/REAL_olive_dataset_ONLY/`
3. **Entraînez** avec `python scripts/train_final_real_model.py`

## 📞 PROCHAINE ÉTAPE

**Démarrer avec Kaggle maintenant !**

C'est la source la plus probable pour trouver un dataset d'olivier complet.

---
⏰ **Temps estimé**: 15-30 minutes de recherche
🎯 **Objectif**: Trouver 500+ images d'olivier malades
"""
        
        guide_path = self.output_dir / "OLIVE_DATASET_SEARCH_GUIDE.md"
        with open(guide_path, 'w', encoding='utf-8') as f:
            f.write(guide_content)
        
        print(f"📖 Guide créé: {guide_path}")
        return guide_path
    
    def run_analysis(self):
        """Lancer l'analyse complète"""
        print("🔍 ANALYSE DATASET OLIVIER")
        print("=" * 50)
        
        print("❌ archive.zip contient des CERISES, pas des oliviers")
        print("🔍 Recherche de datasets d'olivier requis...")
        
        # 1. Créer le plan
        plan = self.create_olive_dataset_plan()
        
        # 2. Créer le guide
        guide = self.create_quick_search_guide()
        
        print(f"\n✅ Analyse terminée!")
        print(f"📋 Plan: {plan}")
        print(f"📖 Guide: {guide}")
        
        print(f"\n🎯 ACTIONS RECOMMANDÉES:")
        print(f"1. 🔍 Cherchez sur Kaggle: https://www.kaggle.com/datasets?search=olive+disease")
        print(f"2. 📊 Vérifiez Hugging Face: https://huggingface.co/datasets?search=olive")
        print(f"3. 📸 Alternative: Prenez vos propres photos d'oliviers")
        
        print(f"\n⏰ Temps estimé: 15-30 minutes pour trouver un dataset")

def main():
    finder = OliveDatasetFinder()
    finder.run_analysis()

if __name__ == "__main__":
    main()
