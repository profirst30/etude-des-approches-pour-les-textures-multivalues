# Étude des Approches pour les Textures Multivaluées

## 📋 Description du Projet

Ce projet fait partie d'un cours de Computer Vision (M2 OC) et se concentre sur l'**analyse de textures** d'images. Il implémente des méthodes de traitement d'image pour extraire et comparer des caractéristiques de texture à partir d'images RGB.

### Objectifs principaux :
- Conversion d'images RGB en niveaux de gris
- Quantification d'images
- Calcul de matrices de co-occurrence (GLCM - Gray Level Co-occurrence Matrix)
- Extraction de caractéristiques de texture (contraste, homogénéité, entropie, énergie)
- Comparaison de textures avec différentes métriques de distance
- Extension à l'analyse couleur (RGB)

## 🗂️ Structure du Projet

```
a_rendre/
│
├── main.py              # Script principal pour l'analyse en niveaux de gris
├── main_couleur.py      # Script pour l'analyse en couleur (RGB)
├── distances.py         # Fonctions de calcul de distances entre histogrammes
├── metriques.py         # Calcul des GLCM et extraction de features
├── couleur.py           # Fonctions pour l'analyse couleur
│
├── images/              # Images de test
│   ├── food_tea_03_tension_rgb.png
│   ├── stone_01_rgb.png
│   ├── textile_14_cyan_rgb.png
│   └── vegetation_leaf_03_amber_rgb.png
│
├── requirements.txt     # Dépendances Python
├── .gitignore          # Fichiers à ignorer par Git
└── README.md           # Ce fichier
```

## 🚀 Installation et Configuration

### Prérequis
- Python 3.8 ou supérieur
- pip (gestionnaire de paquets Python)
- Git

### Étape 1 : Cloner le repository

```bash
git clone https://github.com/profirst30/etude-des-approches-pour-les-textures-multivalues.git
cd etude-des-approches-pour-les-textures-multivalues
```

### Étape 2 : Créer un environnement virtuel

**Windows :**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac :**
```bash
python -m venv venv
source venv/bin/activate
```

### Étape 3 : Installer les dépendances

```bash
pip install -r requirements.txt
```

Les bibliothèques installées :
- `numpy` : Calculs numériques et manipulation de tableaux
- `matplotlib` : Visualisation et génération de graphiques
- `imageio` : Lecture et écriture d'images

## 📖 Utilisation

### Analyse en Niveaux de Gris

```bash
python main.py
```

Ce script :
1. Charge les 4 images de texture
2. Les convertit en niveaux de gris
3. Découpe chaque image en 4 sous-images
4. Calcule les GLCM pour différentes distances et angles
5. Extrait les caractéristiques de texture
6. Compare les textures avec différentes métriques de distance
7. Génère des visualisations

### Analyse en Couleur (RGB)

```bash
python main_couleur.py
```

Ce script effectue une analyse similaire mais en préservant les informations de couleur RGB.

## 🔧 Modules du Projet

### `distances.py`
Contient les fonctions de calcul de distance/similarité entre histogrammes :
- **L1_dist** : Distance de Manhattan
- **L2_dist** : Distance Euclidienne
- **Linf_dist** : Distance de Chebyshev
- **Jeffrey_divergence** : Divergence de Jeffrey
- **normalize_histogram** : Normalisation d'histogrammes

### `metriques.py`
Implémente le calcul des GLCM et l'extraction de features :
- **quantize_image** : Quantification d'image en K niveaux
- **compute_glcm** : Calcul de la matrice de co-occurrence
- **extract_all_features** : Extraction des 4 caractéristiques principales
  - Contraste
  - Homogénéité
  - Entropie
  - Énergie

### `couleur.py`
Fonctions pour l'analyse couleur :
- **compute_glcm_rgb** : GLCM pour images RGB
- **extract_all_features_rgb** : Extraction de features couleur

## 📊 Caractéristiques de Texture Calculées

1. **Contraste** : Mesure les variations locales d'intensité
2. **Homogénéité** : Mesure l'uniformité de la texture
3. **Entropie** : Mesure le désordre ou la complexité
4. **Énergie** : Mesure l'uniformité des niveaux de gris

## 🎯 Paramètres Configurables

Dans `main.py` et `main_couleur.py` :

```python
K = 256              # Niveaux de quantification (16, 64, 256)
DISTANCES = [1, 2, 3]  # Distances pour GLCM
ANGLES = [0, 45, 90, 135]  # Angles pour GLCM (en degrés)
```

## 📈 Métriques de Distance

Le projet compare 4 métriques de distance :
- **L1** (Manhattan) : Simple et rapide
- **L2** (Euclidienne) : Classique et robuste
- **L∞** (Chebyshev) : Sensible aux différences maximales
- **Jeffrey** : Divergence statistique

## 🧪 Exemples de Résultats

Les scripts génèrent :
- Matrices de distances entre toutes les sous-images
- Visualisations des GLCM
- Graphiques comparatifs des caractéristiques
- Métriques de performance pour la classification

## 👥 Auteur

Projet réalisé dans le cadre du cours de Computer Vision - M2 OC

## 📄 Licence

Ce projet est à usage éducatif.

## 🤝 Contribution

Les contributions sont les bienvenues ! N'hésitez pas à :
1. Fork le projet
2. Créer une branche pour votre fonctionnalité (`git checkout -b feature/nouvelle-fonctionnalite`)
3. Commiter vos changements (`git commit -m 'Ajout d'une nouvelle fonctionnalité'`)
4. Pousser vers la branche (`git push origin feature/nouvelle-fonctionnalite`)
5. Ouvrir une Pull Request

## 📞 Support

Pour toute question ou problème, ouvrez une issue sur GitHub.

---

**Note** : Assurez-vous que les images dans le dossier `images/` sont présentes pour que les scripts fonctionnent correctement.
