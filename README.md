# Reaction Yield Prediction — Hybrid Neural Network

Predicts chemical reaction yield (`%`) from physicochemical process conditions and reactant molecular structures using a dual-branch Keras/TensorFlow neural network (engineered physicochemical branch + RDKit Morgan fingerprint branch).

## Features

- **Data validation & EDA:** Validates required schema (`Temperature_C`, `Pressure_bar`, `Reactant_A_Conc`, `Reactant_B_Conc`, `SMILES`, `Yield`) and plots exploratory distributions.
- **Feature engineering:** Computes `Inv_T` and `Total_Conc`, scales features with `StandardScaler`, and runs PCA diagnostics.
- **Molecular embeddings:** Generates RDKit Morgan fingerprints from `SMILES`.
- **Hybrid Neural Network:** Dual-branch Keras model trained with Huber loss, `EarlyStopping`, `ReduceLROnPlateau`, and K-Fold cross-validation.
- **Uncertainty & Explainability:** Epistemic uncertainty estimation via **MC-Dropout** and feature-importance attribution via **SHAP**.
- **Deployment artifacts:** Saves scalers, PCA, trained model, and TFLite export under `artifacts_notebook/` (plus optional FastAPI snippet when `fastapi` is installed).

## Repository Structure

```text
reaction-yield-hybrid-nn/
├── hybrid_nn_reaction_yield.py   # Main runnable script (EDA, training, UQ, SHAP, export)
├── data/
│   └── reaction_data.csv         # Input reaction dataset
├── archive/
│   └── previous_version.py       # Earlier iteration kept for reference
└── README.md
```

## Setup & Run

```bash
pip install numpy pandas scikit-learn matplotlib seaborn shap rdkit tensorflow joblib
python hybrid_nn_reaction_yield.py
```

*(Optional for the serving example: `pip install fastapi pydantic uvicorn`.)*
