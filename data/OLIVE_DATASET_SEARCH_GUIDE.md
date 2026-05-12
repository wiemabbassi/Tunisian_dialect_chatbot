# 🔍 GUIDE RAPIDE - DATASETS OLIVIER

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
