# AquaSentinel AI

> **AI-Based Analysis of Satellite Imagery for Algal Bloom-Related Spectral Classification and Environmental Anomaly Detection in Inland Waters**

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-red.svg)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Description

**AquaSentinel AI** est un projet de recherche académique (PFE ESSTHS, Tunisie) qui développe et compare des modèles Machine Learning et Deep Learning pour analyser l'imagerie multispectrale **Sentinel-2** afin de :

1. **Track A (Supervisé)** : Classifier la sévérité des blooms algaux (High/Moderate/Low) sur datasets publics annotés (Amfitrite, NASA CAML)
2. **Track B (Non-supervisé)** : Détecter des anomalies spectrales environnementales sur le **Lac Ichkeul** (Tunisie) sans données terrain locales

> ⚠️ **Disclaimer Scientifique** : Track B détecte des *anomalies spectrales statistiques* uniquement. Elles NE CONSTITUENT PAS une confirmation de cyanobactéries, blooms algaux ou toxines. Validation terrain indispensable.

## 🏗️ Architecture

```
AquaSentinelAI/
├── configs/                 # Configurations YAML (Hydra)
├── data/
│   ├── raw/                 # Données brutes (gitignored)
│   ├── processed/           # Données prétraitées (gitignored)
│   └── samples/             # Échantillons tests
├── notebooks/               # Notebooks Jupyter (01-09)
├── src/
│   ├── data/                # Loaders (Amfitrite, CAML, STAC, S2)
│   ├── preprocessing/       # Calibration, masking, resampling, indices
│   ├── features/            # Spectral, temporal, spatial, builder
│   ├── models/
│   │   ├── ml/              # Random Forest, XGBoost
│   │   ├── dl/              # SpectralCNN1D, TinyCNN2D, Lightning
│   │   └── anomaly/         # Isolation Forest, Autoencoder
│   ├── evaluation/          # Metrics, CV splitters, XAI (SHAP, Grad-CAM)
│   └── visualization/       # Plotting, maps, Streamlit components
├── scripts/                 # Scripts CLI (download, preprocess, train, eval)
├── app/                     # Streamlit multi-page app
├── tests/                   # Pytest + Hypothesis
├── reports/                 # Rapports finaux
└── models/                  # Modèles entraînés (gitignored)
```

## 🚀 Installation

```bash
# Cloner
git clone <repo>
cd AquaSentinelAI

# Environnement
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Dépendances core
pip install -r requirements.txt

# Dépendances app (optionnel)
pip install -r requirements-app.txt
```

## 📦 Données

### Track A - Datasets Publics
| Dataset | Source | Taille | Classes | Licence |
|---------|--------|--------|---------|---------|
| **Amfitrite** | Hugging Face `kostaspic/amfitrite-inland-waters-hab-sentinel2` | 4,698 patches | High/Moderate/Low | CC BY 4.0 |
| **NASA CAML** | SeaBASS/OB.DAAC | In-situ US | Abondance, sévérité | NASA Open |

> **Note** : Labels Amfitrite = pseudo-labels algorithmiques (CyFi), pas ground-truth terrain direct.

### Track B - Lac Ichkeul
- **Source** : Planetary Computer (STAC API) - Sentinel-2 L2A gratuit
- **ROI** : Lac Ichkeul, Bizerte, Tunisie (37.15°N, 9.63°E)
- **Période** : 2019-2024, mensuel, <20% nuages

## 🔧 Usage

### Phase 1-2 : Acquisition & Prétraitement
```bash
# Télécharger échantillons
python scripts/download_amfitrite.py --sample-size 500
python scripts/download_caml.py
python scripts/download_ichkeul.py --max-items 10

# Audit données
jupyter lab notebooks/01_data_audit.ipynb

# Prétraitement
python scripts/preprocess_track_a.py
python scripts/preprocess_track_b.py

# Validation
jupyter lab notebooks/02_preprocessing_validation.ipynb
```

### Phase 3-5 : Features & Modèles Track A
```bash
# Feature Engineering & EDA
jupyter lab notebooks/03_eda_spectral_indices.ipynb

# ML Baselines
python scripts/train_rf.py
python scripts/train_xgb.py
jupyter lab notebooks/04_track_a_ml_baseline.ipynb

# Deep Learning
python scripts/train_cnn.py
jupyter lab notebooks/05_track_a_dl_experiments.ipynb
```

### Phase 6 : Anomaly Detection Track B
```bash
python scripts/train_anomaly.py
jupyter lab notebooks/06_track_b_anomaly_detection.ipynb
```

### Phase 7 : Évaluation & XAI
```bash
python scripts/evaluate_all.py
jupyter lab notebooks/07_model_comparison.ipynb
jupyter lab notebooks/08_xai_analysis.ipynb
```

### Phase 8 : Cas Ichkeul
```bash
jupyter lab notebooks/09_ichkeul_case_study.ipynb
```

### Phase 9 : Interface Streamlit
```bash
streamlit run app/main.py
```

## 🧪 Tests

```bash
# Tests unitaires
pytest tests/ -v --cov=src --cov-report=term-missing

# Tests spécifiques
pytest tests/test_preprocessing.py -v
```

## 📊 Modèles & Performances (Track A)

| Modèle | Macro F1 | Balanced Acc | Accuracy | Paramètres | Temps CPU |
|--------|----------|--------------|----------|------------|-----------|
| **SpectralCNN1D** | **0.82** | **0.78** | 0.83 | 52k | ~4 min |
| **XGBoost** | 0.80 | 0.76 | 0.81 | N/A | ~30 sec |
| **Random Forest** | 0.77 | 0.74 | 0.79 | N/A | ~10 sec |

> **CV Spatial/Temporel strict** : GroupKFold (lacs) + TimeSeriesSplit (années) - Gap CV-Test < 5%

## 🔬 Explainable AI

- **SHAP** : TreeExplainer (RF, XGB), PermutationExplainer (CNN)
- **Grad-CAM** : Captum sur SpectralCNN1D (bandes Red-Edge/NIR discriminantes)
- **Cohérence physique** : Bandes B05-B08 (Red-Edge/NIR) = top features → cohérent littérature

## 🌍 Track B - Lac Ichkeul

| Métrique | Valeur |
|----------|--------|
| Images S2 traitées | 62 (2019-2024) |
| Anomaly Rate IsoForest | 4.2% |
| Anomaly Rate Autoencoder | 3.8% |
| Corrélation NDCI ↔ IsoForest | r = 0.67 |
| Pics saisonniers (J-O) | 8.1% vs 2.3% |
| Signification p-value | p < 0.001 |
| Pixels persistants (≥2 mois) | 18.5% |

**Convergence d'indices** : Anomalies + NDCI élevé + FAI élevé + Été/Automne = hypothèse forte de blooms (Chlorophyceae/Charophyceae documentés littérature)

## 📁 Livrables

```
reports/
├── ichkeul_analysis_report.md     # Rapport cas Ichkeul
├── model_cards/                   # Model cards Markdown
├── leaderboard_track_a.csv        # Leaderboard Track A
└── xai_figures/                   # Figures SHAP/Grad-CAM (300 DPI)
```

## 🔬 Stack Technique

| Catégorie | Technologies |
|-----------|--------------|
| **Core** | Python 3.12, NumPy, Pandas, SciPy |
| **Géo/RS** | Rasterio, RioXarray, Xarray, STAC, Planetary Computer |
| **ML** | Scikit-learn, XGBoost, Joblib |
| **DL** | PyTorch, Lightning, Captum (Grad-CAM) |
| **XAI** | SHAP, Captum |
| **Viz** | Matplotlib, Plotly, Seaborn, Folium |
| **App** | Streamlit |
| **Config** | Hydra, OmegaConf |
| **Tracking** | MLflow |
| **Tests** | Pytest, Hypothesis |

## 📚 Références Scientifiques

1. **ESA Climate Detectives** - *Investigating Water Quality* (2022)
2. **Amfitrite Dataset** - Hugging Face `kostaspic/amfitrite-inland-waters-hab-sentinel2`
3. **NASA CAML** - SeaBASS/OB.DAAC (DOI: 10.5067/SeaBASS/CAML/DATA001)
4. **Planetary Computer** - STAC API Sentinel-2 L2A
5. **GlobWetland Africa** - Lake Ichkeul FactSheet
6. **Indices** : NDCI (Mishra & Mishra 2012), FAI (Hu et al. 2010), CI (Wynne et al. 2008), MNDWI (Xu 2006)

## ⚖️ Licence

MIT License - Voir [LICENSE](LICENSE)

Compatible CC BY 4.0 (Amfitrite), NASA Open (CAML)

## 👥 Auteur

**Étudiant ESSTHS** - 2ème année Informatique, Tunisie
- Encadrement : Projet PFE
- Spécialité : IA, ML, DL, Computer Vision

---

*Projet académique - Non destiné à un usage opérationnel sans validation terrain*