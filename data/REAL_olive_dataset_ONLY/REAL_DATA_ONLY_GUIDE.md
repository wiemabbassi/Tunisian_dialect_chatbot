# 🌿 GUIDE DONNÉES RÉELLES UNIQUEMENT

## ⚠️ RÈGLE IMPORTANTE: AUCUNE DONNÉE SYNTHÉTIQUE

Ce dataset ne contient QUE des photos authentiques de maladies d'olivier.

## 📁 STRUCTURE RÉELLE UNIQUEMENT

```
data/REAL_olive_dataset_ONLY/
├── Healthy/
│   ├── field_photos/        # Photos prises dans champs
│   ├── lab_photos/          # Photos laboratoire
│   ├── expert_verified/     # Validées par expert
│   └── documentation/       # Images publications
├── Peacock_spot/
│   ├── field_photos/
│   ├── lab_photos/
│   ├── expert_verified/
│   └── documentation/
└── ...
```

## 📸 SOURCES DE DONNÉES RÉELLES AUTORISÉES

### ✅ ACCEPTÉ (RÉEL):
- Photos personnelles d'oliviers
- Images de champs agricoles
- Photos laboratoire/université
- Documentation scientifique
- Publications recherche
- Herbier botanique
- Photos coopératives oléicoles
- Services phytopathologie
- Stations expérimentales

### ❌ REFUSÉ (SYNTHÉTIQUE):
- Images générées par IA
- Augmentation automatique
- Images créées algorithmiquement
- Simulations informatiques
- Images de démonstration
- Données augmentées

## 🎯 CRITÈRES QUALITÉ DONNÉES RÉELLES

### ✅ BONNES PHOTOS RÉELLES:
- Résolution: 500x500 minimum
- Bon éclairage naturel
- Feuille complète visible
- Symptômes authentiques
- Contexte réel (champ, labo)
- Pas de filtres excessifs

### ❌ À ÉVITER:
- Images floues
- Feuilles mortes/sèches
- Contexte artificiel
- Filtres Instagram
- Images retouchées
- Dessins/illustrations

## 📋 PROCESSUS COLLECTE RÉELLE

### ÉTAPE 1: Prise de vue
1. **Terrain**: Visitez vergers/champs oléicoles
2. **Labo**: Contactez instituts de recherche
3. **Expert**: Consultez phytopathologistes
4. **Documentation**: Scan publications scientifiques

### ÉTAPE 2: Validation
1. **Identification**: Confirmez la maladie
2. **Qualité**: Vérifiez résolution/clairité
3. **Authenticité**: Assurez-vous que c'est réel
4. **Droits**: Vérifiez permissions d'utilisation

### ÉTAPE 3: Organisation
1. **Nommez**: `source_location_001.jpg`
2. **Métadonnées**: Date, lieu, validateur
3. **Classez**: Dans le bon sous-répertoire
4. **Documentez**: Ajoutez infos contextuelles

## 🌍 SOURCES RECOMMANDÉES

### 🌾 TERRAIN:
- Vergers oléicoles locaux
- Coopératives agricoles
- Plantations expérimentales
- Jardins botaniques

### 🔬 LABORATOIRE:
- INRAE (France)
- CIHEAM (Méditerranée)
- Universités agronomiques
- Centres de recherche

### 📚 DOCUMENTATION:
- Publications scientifiques
- Manuels de phytopathologie
- Rapports techniques
- Base EPPO Global Database

### 👥 EXPERTS:
- Phytopathologistes
- Agronomes spécialisés
- Techniciens oléicoles
- Chercheurs universitaires

## 📊 OBJECTIFS MINIMAUX RÉELS

### Phase 1 (Démarrage):
- 20-50 photos RÉELLES par classe
- Prioriser terrain et expert
- Qualité > quantité

### Phase 2 (Amélioration):
- 100+ photos RÉELLES par classe
- Variété de sources
- Différents stades maladies

### Phase 3 (Production):
- 200+ photos RÉELLES par classe
- Validation expert systématique
- Couverture géographique large

## 🚨 POINTS CRITIQUES

1. **AUTHENTICITÉ**: Chaque image doit être une vraie photo
2. **TRAÇABILITÉ**: Noter la source de chaque image
3. **VALIDATION**: Faire vérifier par expert quand possible
4. **DIVERSITÉ**: Varier les angles, éclairages, stades
5. **DROITS**: Respecter copyrights et permissions

## 📝 MÉTADONNÉES OBLIGATOIRES

Pour chaque image RÉELLE, créez un fichier `.json`:
```json
{
  "filename": "verger_sfax_healthy_001.jpg",
  "source_type": "field_photo",
  "location": "Sfax, Tunisie",
  "date": "2024-05-06",
  "photographer": "Expert agricole",
  "expert_verified": true,
  "disease_stage": "early",
  "notes": "Feuille saine, arbre de 5 ans",
  "authenticity": "real_photo_only"
}
```

---
⚠️ **RAPPEL**: CE DATASET NE CONTIENT AUCUNE DONNÉE SYNTHÉTIQUE
🌿 **OBJECTIF**: Uniquement des photos authentiques pour un modèle robuste
