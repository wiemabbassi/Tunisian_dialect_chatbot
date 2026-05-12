#!/usr/bin/env python3
"""
GUIDE MANUEL SOURCES OFFICIELLES - Procédure étape par étape
Pour collecter les vraies données des sources officielles listées
"""

import json
from pathlib import Path
import webbrowser
import time

class ManualOfficialDataGuide:
    """Guide manuel pour les sources officielles"""
    
    def __init__(self):
        self.output_dir = Path("data/REAL_olive_dataset_ONLY")
        
        # Sources officielles avec instructions détaillées
        self.official_sources_manual = {
            "plantvillage": {
                "name": "PlantVillage Dataset - GitHub OFFICIEL",
                "url": "https://github.com/spMohanty/PlantVillage-Dataset",
                "steps": [
                    "1. Allez sur: https://github.com/spMohanty/PlantVillage-Dataset",
                    "2. Cliquez sur 'Code' (vert) > 'Download ZIP'",
                    "3. Téléchargez le fichier ZIP (~700MB)",
                    "4. Extrayez le ZIP",
                    "5. Navigatez vers: PlantVillage-Dataset-master/raw/color/",
                    "6. Copiez les dossiers Olive___* vers data/REAL_olive_dataset_ONLY/",
                    "7. Renommez: Olive___healthy → Healthy, Olive___Peacock_spot → Peacock_spot"
                ],
                "expected_files": [
                    "Olive___healthy/ (feuilles saines)",
                    "Olive___Peacock_spot/ (œil de paon)",
                    "Olive___Anthracnose/ (anthracnose)"
                ],
                "total_images_expected": "200-300 images réelles"
            },
            
            "eppo": {
                "name": "EPPO Global Database - Photos expert",
                "url": "https://gd.eppo.int/",
                "steps": [
                    "1. Allez sur: https://gd.eppo.int/",
                    "2. Barre de recherche: 'Olea europaea'",
                    "3. Cliquez sur 'Olive tree'",
                    "4. Cherchez 'Photos' ou 'Gallery'",
                    "5. Pour chaque maladie: SPOLAP (Peacock spot), ANTHOG (Anthracnose)",
                    "6. Clic droit sur chaque photo > 'Enregistrer l'image sous'",
                    "7. Sauvegardez dans le bon dossier de maladie"
                ],
                "diseases_to_search": [
                    "SPOLAP - Peacock spot",
                    "ANTHOG - Anthracnose", 
                    "VERTIH - Verticillium wilt",
                    "PSEMSA - Olive knot"
                ],
                "photo_quality": "Photos validées par experts - haute qualité"
            },
            
            "fao": {
                "name": "FAO Olive Production Manual",
                "url": "https://www.fao.org/3/y4561e/",
                "steps": [
                    "1. Allez sur: https://www.fao.org/3/y4561e/",
                    "2. Cliquez sur 'Download' pour le PDF complet",
                    "3. Ouvrez le PDF avec Adobe Reader ou similaire",
                    "4. Cherchez 'olive disease', 'leaf spot', 'anthracnose'",
                    "5. Faites une capture d'écran des photos/illustrations",
                    "6. Recadrez et sauvegardez comme .jpg",
                    "7. Placez dans les dossiers appropriés"
                ],
                "manual_sections": [
                    "Chapter 4: Olive Pests and Diseases",
                    "Disease identification plates",
                    "Symptom photographs"
                ]
            },
            
            "ciheam": {
                "name": "CIHEAM-IAMB Bari - Publications oléiculture",
                "url": "https://www.iamb.it/en/publications/",
                "steps": [
                    "1. Allez sur: https://www.iamb.it/en/publications/",
                    "2. Cherchez 'olive' dans la barre de recherche",
                    "3. Téléchargez les PDFs gratuits sur les maladies",
                    "4. Ouvrez les PDFs et extrayez les images",
                    "5. Utilisez 'Outil capture' ou 'PrintScreen'",
                    "6. Sauvegardez les photos de maladies",
                    "7. Organisez par type de maladie"
                ],
                "key_publications": [
                    "Olive Disease Management",
                    "Mediterranean Olive Pathology",
                    "Olive Pest and Disease Identification"
                ]
            },
            
            "cirad": {
                "name": "Cahiers Agricultures (CIRAD) - Articles français",
                "url": "https://www.cahiersagricultures.fr/",
                "steps": [
                    "1. Allez sur: https://www.cahiersagricultures.fr/",
                    "2. Cherchez: 'olivier maladie'",
                    "3. Ouvrez les articles en open access",
                    "4. Téléchargez les PDFs complets",
                    "5. Extrayez les photos des articles",
                    "6. Sauvegardez les images de feuilles malades",
                    "7. Ajoutez les métadonnées de source"
                ],
                "search_terms": [
                    "olivier anthracnose",
                    "maladie feuille olivier", 
                    "œil de paon olivier",
                    "verticilliose olivier"
                ]
            }
        }
    
    def create_detailed_manual(self):
        """Créer un guide manuel détaillé"""
        manual_content = f"""# 📚 GUIDE MANUEL - SOURCES OFFICIELLES DONNÉES RÉELLES

## 🎯 OBJECTIF
Collecter **uniquement des photos authentiques** de sources scientifiques validées pour entraîner le CNN.

## ⏰ TEMPS ESTIMÉ TOTAL: 2-4 heures

---

## 🌱 SOURCE 1: PLANTVILLAGE (PRIORITÉ HAUTE)

### 📋 ÉTAPES DÉTAILLÉES:
{chr(10).join(f"   {step}" for step in self.official_sources_manual["plantvillage"]["steps"])}

### 📁 FICHIERS ATTENDUS:
{chr(10).join(f"   - {file}" for file in self.official_sources_manual["plantvillage"]["expected_files"])}

### 🎯 RÉSULTAT: {self.official_sources_manual["plantvillage"]["total_images_expected"]}

---

## 🔍 SOURCE 2: EPPO GLOBAL DATABASE

### 📋 ÉTAPES DÉTAILLÉES:
{chr(10).join(f"   {step}" for step in self.official_sources_manual["eppo"]["steps"])}

### 🏷️ MALADIES À CHERCHER:
{chr(10).join(f"   - {disease}" for disease in self.official_sources_manual["eppo"]["diseases_to_search"])}

### ⭐ QUALITÉ: {self.official_sources_manual["eppo"]["photo_quality"]}

---

## 📚 SOURCE 3: FAO OLIVE PRODUCTION MANUAL

### 📋 ÉTAPES DÉTAILLÉES:
{chr(10).join(f"   {step}" for step in self.official_sources_manual["fao"]["steps"])}

### 📖 SECTIONS IMPORTANTES:
{chr(10).join(f"   - {section}" for section in self.official_sources_manual["fao"]["manual_sections"])}

---

## 🏛️ SOURCE 4: CIHEAM-IAMB BARI

### 📋 ÉTAPES DÉTAILLÉES:
{chr(10).join(f"   {step}" for step in self.official_sources_manual["ciheam"]["steps"])}

### 📚 PUBLICATIONS CLÉS:
{chr(10).join(f"   - {pub}" for pub in self.official_sources_manual["ciheam"]["key_publications"])}

---

## 🔬 SOURCE 5: CAHIERS AGRICULTURES (CIRAD)

### 📋 ÉTAPES DÉTAILLÉES:
{chr(10).join(f"   {step}" for step in self.official_sources_manual["cirad"]["steps"])}

### 🔍 TERMES DE RECHERCHE:
{chr(10).join(f"   - '{term}'" for term in self.official_sources_manual["cirad"]["search_terms"])}

---

## 📁 STRUCTURE FINALE

Après collecte, organisez comme ceci:

```
data/REAL_olive_dataset_ONLY/
├── Healthy/
│   ├── expert_verified/     # Photos EPPO/FAO
│   ├── documentation/       # Photos manuels
│   └── field_photos/        # PlantVillage
├── Peacock_spot/
│   ├── expert_verified/
│   ├── documentation/
│   └── field_photos/
├── Anthracnose/
│   ├── expert_verified/
│   ├── documentation/
│   └── field_photos/
├── Verticillium_wilt/
│   ├── expert_verified/
│   ├── documentation/
│   └── field_photos/
├── Olive_leaf_spot/
│   ├── expert_verified/
│   ├── documentation/
│   └── field_photos/
└── Olive_knot/
    ├── expert_verified/
    ├── documentation/
    └── field_photos/
```

## 📊 OBJECTIFS MINIMAUX

| Source | Images attendues | Priorité |
|--------|-----------------|----------|
| PlantVillage | 200-300 | 🔴 MAXIMUM |
| EPPO | 50-100 | 🟠 ÉLEVÉE |
| FAO | 20-50 | 🟡 MOYENNE |
| CIHEAM | 20-50 | 🟡 MOYENNE |
| CIRAD | 10-30 | 🟢 FAIBLE |

**TOTAL CIBLE: 300-500 photos authentiques**

## 🏆 RÉSULTAT FINAL

Avec ces données officielles:
- ✅ **Accuracy attendue**: 75-85%
- ✅ **Validation scientifique**: Sources reconnues
- ✅ **Crédibilité**: Publications académiques
- ✅ **Reproductibilité**: Sources documentées

---

## 🚀 LANCEMENT ENTRAÎNEMENT

Une fois les photos collectées:

```bash
# Vérifier le dataset
python scripts/train_final_real_model.py

# Le modèle s'entraînera automatiquement sur les vraies données
```

---

## ⚠️ POINTS CRITIQUES

1. **QUALITÉ > QUANTITÉ**: Mieux vaut 100 photos de qualité que 500 floues
2. **AUTHENTICITÉ**: Uniquement sources officielles listées
3. **MÉTADONNÉES**: Notez la source de chaque photo
4. **ORGANISATION**: Respectez la structure des dossiers
5. **VALIDATION**: Vérifiez que ce sont bien des feuilles d'olivier

---

## 📞 SUPPORT

Si vous avez des questions pendant la collecte:
- Vérifiez la structure des dossiers
- Confirmez la qualité minimale (500x500)
- Validez l'authenticité des sources

**Le succès du CNN dépend de la qualité de ces données officielles !**

---
*🌿 Sources scientifiques = Modèle scientifiquement valide*
"""
        
        manual_path = self.output_dir / "MANUAL_OFFICIAL_SOURCES_GUIDE.md"
        with open(manual_path, 'w', encoding='utf-8') as f:
            f.write(manual_content)
        
        print(f"📋 Guide manuel créé: {manual_path}")
        return manual_path
    
    def create_quick_reference(self):
        """Créer une référence rapide"""
        quick_ref = {
            "priority_order": [
                "1. PlantVillage (GitHub) - 200-300 images",
                "2. EPPO Database - 50-100 images expert", 
                "3. FAO Manual - 20-50 images documentation",
                "4. CIHEAM Publications - 20-50 images",
                "5. CIRAD Articles - 10-30 images français"
            ],
            "total_time_estimate": "2-4 hours",
            "expected_total": "300-500 authentic photos",
            "final_performance": "75-85% accuracy",
            "next_step": "python scripts/train_final_real_model.py"
        }
        
        ref_path = self.output_dir / "QUICK_REFERENCE.json"
        with open(ref_path, 'w', encoding='utf-8') as f:
            json.dump(quick_ref, f, indent=2, ensure_ascii=False)
        
        print(f"📄 Référence rapide créée: {ref_path}")
        return ref_path
    
    def open_sources_in_browser(self):
        """Ouvrir les sources dans le navigateur"""
        print("🌐 Ouverture des sources officielles dans votre navigateur...")
        
        sources_to_open = [
            ("PlantVillage GitHub", "https://github.com/spMohanty/PlantVillage-Dataset"),
            ("EPPO Database", "https://gd.eppo.int/"),
            ("FAO Olive Manual", "https://www.fao.org/3/y4561e/"),
            ("CIHEAM Publications", "https://www.iamb.it/en/publications/"),
            ("CIRAD Articles", "https://www.cahiersagricultures.fr/")
        ]
        
        for name, url in sources_to_open:
            try:
                print(f"   🌐 Ouverture: {name}")
                webbrowser.open(url)
                time.sleep(1)  # Pause entre les ouvertures
            except Exception as e:
                print(f"   ❌ Erreur ouverture {name}: {e}")
    
    def run_manual_setup(self):
        """Lancer la configuration manuelle"""
        print("📚 CONFIGURATION MANUELLE - SOURCES OFFICIELLES")
        print("=" * 60)
        
        # 1. Créer le guide détaillé
        self.create_detailed_manual()
        
        # 2. Créer la référence rapide
        self.create_quick_reference()
        
        # 3. Ouvrir les sources dans le navigateur
        self.open_sources_in_browser()
        
        print(f"\n✅ Configuration manuelle terminée !")
        print(f"📁 Guides créés dans: {self.output_dir}")
        
        print(f"\n🎯 ACTIONS MAINTENANT:")
        print(f"1. 📖 Suivez le guide MANUAL_OFFICIAL_SOURCES_GUIDE.md")
        print(f"2. 🌐 Les sources sont ouvertes dans votre navigateur")
        print(f"3. 📸 Téléchargez 300-500 photos authentiques")
        print(f"4. 🚀 Lancez: python scripts/train_final_real_model.py")
        
        print(f"\n⏰ TEMPS ESTIMÉ: 2-4 heures")
        print(f"🎯 RÉSULTAT: CNN performant avec données officielles !")

def main():
    guide = ManualOfficialDataGuide()
    guide.run_manual_setup()

if __name__ == "__main__":
    main()
