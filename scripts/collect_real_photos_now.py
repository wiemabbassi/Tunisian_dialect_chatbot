#!/usr/bin/env python3
"""
OPTION A - COLLECTE RAPIDE DE DONNÉES RÉELLES
Guide et outils pour collecter immédiatement des vraies photos d'olivier
"""

import os
import json
from pathlib import Path
import time
from datetime import datetime

class RealPhotoCollector:
    """Collecteur RAPIDE de photos réelles d'olivier"""
    
    def __init__(self):
        self.real_dataset_dir = Path("data/REAL_olive_dataset_ONLY")
        self.collection_log = []
        
        # Guide de collecte RAPIDE
        self.quick_guide = {
            "locations": [
                "Parcs publics avec oliviers",
                "Jardin botanique local", 
                "Vergers (demander permission)",
                "Rues avec oliviers ornementaux",
                "Propriétés privées (avec accord)"
            ],
            "disease_identification": {
                "Healthy": "Feuilles vertes, sans taches, texture normale",
                "Peacock_spot": "Taches circulaires brunes avec anneaux",
                "Anthracnose": "Taches noires irrégulières",
                "Verticillium_wilt": "Feuilles jaunes, flétries",
                "Olive_leaf_spot": "Petites lésions brunes",
                "Olive_knot": "Excroissances sur tiges/feuilles"
            },
            "photo_tips": [
                "Lumière naturelle, ombres douces",
                "Netteté maximale",
                "Feuille complète visible",
                "Symptômes clairement visibles",
                "Pas de filtres",
                "Résolution 500x500 minimum"
            ]
        }
    
    def create_quick_collection_guide(self):
        """Créer un guide de collecte rapide"""
        guide_content = f"""# 🚀 COLLECTE RAPIDE - DONNÉES RÉELLES ONLY

## 📅 MISSION IMMÉDIATE

**Objectif**: Collecter 20-50 photos RÉELLES par classe AUJOURD'HUI

## 🌍 OÙ TROUVER DES OLIVIERS MAINTENANT

### 📍 Lieux prioritaires:
{chr(10).join(f"- {loc}" for loc in self.quick_guide["locations"])}

## 🏷️ COMMENT IDENTIFIER LES MALADIES

{chr(10).join(f"### {disease}:n{desc}" for disease, desc in self.quick_guide["disease_identification"].items())}

## 📸 CONSEILS PHOTO RAPIDES

{chr(10).join(f"- {tip}" for tip in self.quick_guide["photo_tips"])}

## 📋 PROCESSUS ÉTAPE PAR ÉTAPE

### 1. PRÉPARATION (5 min)
- [ ] Télécharger cette application sur mobile
- [ ] Prendre chargeur téléphone
- [ ] Noter les lieux dans la zone

### 2. COLLECTE (30-60 min)
- [ ] Visiter 2-3 lieux différents
- [ ] Photographier 5-10 feuilles par lieu
- [ ] Varier les angles et éclairages

### 3. ORGANISATION (10 min)
- [ ] Transférer photos sur ordinateur
- [ ] Renommer selon format: `lieu_maladie_001.jpg`
- [ ] Placer dans les bons répertoires

## 🎯 OBJECTIFS MINIMAUX POUR AUJOURD'HUI

| Classe | Photos minimum | Photos idéal |
|--------|----------------|--------------|
| Healthy | 10 | 20 |
| Peacock_spot | 5 | 15 |
| Anthracnose | 5 | 15 |
| Verticillium_wilt | 5 | 15 |
| Olive_leaf_spot | 5 | 15 |
| Olive_knot | 3 | 10 |

**Total minimum**: 33 photos
**Total idéal**: 90 photos

## 📁 STRUCTURE DE RANGEMENT

```
data/REAL_olive_dataset_ONLY/
├── Healthy/field_photos/
│   ├── parc_central_healthy_001.jpg
│   ├── rue_oliviers_healthy_002.jpg
│   └── ...
├── Peacock_spot/field_photos/
│   ├── verger_spot_001.jpg
│   └── ...
└── ...
```

## 📝 MÉTADONNÉES SIMPLIFIÉES

Pour chaque photo, créez un fichier .json:
```json
{{
  "filename": "parc_central_healthy_001.jpg",
  "location": "Parc central, ville",
  "date": "{datetime.now().strftime('%Y-%m-%d')}",
  "photographer": "Votre nom",
  "notes": "Feuille saine, arbre mature",
  "authenticity": "real_photo_collected"
}}
```

## 🚨 POINTS CRITIQUES

- **QUALITÉ > QUANTITÉ**: Mieux vaut 10 bonnes photos que 30 floues
- **VARIÉTÉ**: Différents angles, éclairages, stades
- **AUTHENTICITÉ**: Pas de filtres, pas de retouches
- **SÉCURITÉ**: Respectez les propriétés privées

## ⏰ TEMPS ESTIMÉ

- **Préparation**: 5 minutes
- **Déplacement**: 15-30 minutes
- **Photographie**: 20-30 minutes  
- **Organisation**: 10 minutes
- **TOTAL**: 1-1.5 heures

## 🎯 RÉCOMPENSE

Avec ces données RÉELLES:
- **Accuracy attendue**: 60-70%
- **Modèle fiable**: Vraie généralisation
- **Utilité réelle**: Aide aux agriculteurs

---
🔥 **AGISSEZ MAINTENANT - Chaque photo compte !**
"""
        
        guide_path = self.real_dataset_dir / "QUICK_COLLECTION_GUIDE.md"
        with open(guide_path, 'w', encoding='utf-8') as f:
            f.write(guide_content)
        
        print(f"📋 Guide rapide créé: {guide_path}")
        return guide_path
    
    def create_email_templates(self):
        """Créer des templates email pour contacts rapides"""
        templates = {
            "institution": """Objet: Recherche photos maladies olivier - Projet IA agricole

Bonjour,

Je développe un système d'intelligence artificielle pour aider les agriculteurs à détecter rapidement les maladies de l'olivier.

Pour entraîner mon algorithme, je recherche des photos authentiques de feuilles d'olivier malades. Votre expertise serait très précieuse.

Pourriez-vous:
- Partager des photos de votre collection ?
- M'orienter vers des ressources disponibles ?
- Me conseiller sur les maladies les plus courantes dans la région ?

Je suis disponible pour un appel ou une visite si nécessaire.

Merci d'avance pour votre aide scientifique.

Cordialement,
[Votre Nom]
[Votre Contact]
Projet IA Oléicole""",
            
            "cooperative": """Objet: Collaboration détection maladies olivier - Projet IA

Bonjour,

Je travaille sur un projet de technologie agricole utilisant l'IA pour identifier les maladies des oliviers.

Je recherche des photos de maladies observées dans vos exploitations pour améliorer la détection précoce.

En échange, je peux:
- Fournir des accès gratuits à l'outil final
- Partager les résultats de détection
- Aider à la modernisation de vos outils

Seriez-vous intéressé par une collaboration ?

Merci pour votre temps.

Cordialement,
[Votre Nom]"""
        }
        
        templates_dir = self.real_dataset_dir / "email_templates"
        templates_dir.mkdir(exist_ok=True)
        
        for template_name, content in templates.items():
            template_path = templates_dir / f"{template_name}.txt"
            with open(template_path, 'w', encoding='utf-8') as f:
                f.write(content)
        
        print(f"📧 Templates email créés: {templates_dir}")
    
    def create_checklist(self):
        """Créer une checklist de collecte"""
        checklist = {
            "preparation": [
                "Télécharger guide sur téléphone",
                "Vérifier batterie appareil photo",
                "Noter 2-3 lieux avec oliviers",
                "Préparer métadonnées template"
            ],
            "collection": [
                "Visiter premier lieu",
                "Photographier 5+ feuilles saines",
                "Chercher feuilles avec symptômes",
                "Prendre photos sous différents angles",
                "Noter localisation exacte"
            ],
            "organization": [
                "Transférer photos sur ordinateur",
                "Renommer fichiers systématiquement",
                "Créer métadonnées pour chaque photo",
                "Placer dans bons répertoires",
                "Vérifier qualité minimale"
            ],
            "validation": [
                "Compter photos par classe",
                "Vérifier resolution 500x500+",
                "Confirmer authenticité",
                "Préparer pour entraînement"
            ]
        }
        
        checklist_path = self.real_dataset_dir / "COLLECTION_CHECKLIST.json"
        with open(checklist_path, 'w', encoding='utf-8') as f:
            json.dump(checklist, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Checklist créée: {checklist_path}")
    
    def run_quick_setup(self):
        """Lancer la configuration rapide"""
        print("🚀 CONFIGURATION COLLECTE RAPIDE - DONNÉES RÉELLES")
        print("=" * 60)
        
        # 1. Créer le guide rapide
        self.create_quick_collection_guide()
        
        # 2. Créer les templates email
        self.create_email_templates()
        
        # 3. Créer la checklist
        self.create_checklist()
        
        print(f"\n✅ Configuration terminée !")
        print(f"📁 Répertoire: {self.real_dataset_dir}")
        print(f"📋 Guide: {self.real_dataset_dir / 'QUICK_COLLECTION_GUIDE.md'}")
        
        print(f"\n🎯 ACTIONS IMMÉDIATES:")
        print(f"1. 📱 Lisez le guide rapide")
        print(f"2. 🌸 Sortez prendre des photos MAINTENANT")
        print(f"3. 📧 Envoyez emails aux institutions")
        print(f"4. 🏃 Revenez dans 1-2 heures avec les vraies photos")
        
        print(f"\n⏰ TEMPS TOTAL ESTIMÉ: 1-2 heures")
        print(f"🎯 RÉSULTAT: Modèle CNN entraîné sur données RÉELLES !")

def main():
    collector = RealPhotoCollector()
    collector.run_quick_setup()

if __name__ == "__main__":
    main()
