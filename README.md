# gendynamics-experiments

Expériences sur des modèles de diffusion (`GaussianFlowDDPM` via [`gendynamics`](https://github.com/Diffusion-Research-Lab/gendynamics)) : étude de la courbe d'apprentissage en fonction de la taille du jeu d'entraînement et évaluation sur des métriques de distribution (Sliced Wasserstein, divergence KL, Tail Coverage Error).

## Structure du projet

```text
.
├── configs/
│   └── learning_curve.yaml   # Configuration de référence de l'expérience
├── src/
│   ├── learning_curve.py     # Entraînement, évaluation, reprise et sauvegarde
│   ├── plotting.py           # Tracé des courbes d'apprentissage, KL et TCE
│   ├── utils.py              # Calcul de la divergence KL et de la TCE
├── results/                  # Résultats générés (CSV, PDF, config.yaml)
├── Makefile
└── pyproject.toml
```

## Installation

Prérequis : Python >= 3.10.

```bash
make install
```

Cela crée l'environnement virtuel `.venv/` et installe les dépendances en mode éditable (`pip install -e .`).

## Utilisation

Lancer l'expérience avec la configuration par défaut (`configs/learning_curve.yaml`) :

```bash
.venv/bin/python src/learning_curve.py
```

Options principales :

```bash
.venv/bin/python src/learning_curve.py \
  --config configs/learning_curve.yaml \
  --seed 42 \
  --start 5000 --stop 50000 --step 5000 \
  --plot-kl --plot-tce
```

- `--file` / `--plot` : noms des fichiers CSV et PDF générés dans `results/` (défaut : `learning_curve.csv`, `learning_curve.pdf`).
- `--plot-kl` : génère les histogrammes KL pour chaque `n_samples` dans `results/KL_plots/`.
- `--plot-tce` : génère les courbes TCE pour chaque `n_samples` dans `results/TCE_plots/`.
- **Reprise automatique** : si le CSV cible existe déjà, les `n_samples` déjà calculés sont ignorés.

## Protocole expérimental

- **Données** : dataset synthétique `checker` en dimension 2, avec un jeu de test fixe (`10000` échantillons) et un jeu d'entraînement fixe dont on prend un préfixe croissant (`n_samples` de `5000` à `50000` par pas de `5000`).
- **Modèle & entraînement** : `GaussianFlowDDPM` avec `MLPModel` (`width=128`, `depth=4`, `n_steps=512`, `n_epochs=256`, `batch_size=1024`, `lr=5e-4`, `seed=42`).
- **Métriques** :
  - **Sliced Wasserstein** (`gendynamics.metrics.sliced_wasserstein`)
  - **Divergence KL** sur histogramme 2D
  - **Tail Coverage Error (TCE)** sur la queue supérieure
- **Traçabilité** : la configuration effective est enregistrée dans `results/config.yaml` à chaque exécution.
