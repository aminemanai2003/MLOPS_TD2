# config.py

from sklearn.linear_model import LinearRegression

# Configuration des données
DATA_CONFIG = {
    'file_path': 'insurance.csv',        # chemin vers ton CSV
    'categorical_columns': ['sex', 'smoker', 'region'],  # colonnes catégorielles
    'target_column': 'charges',          # colonne cible
    'test_size': 0.2,
    'random_state': 42
}

# Configuration de l'entraînement
TRAINING_CONFIG = {
    'verbose': True
}

# Chemins pour sauvegarder le modèle
PATHS = {
    'model_file': 'insurance_model.pkl'
}

# Fonction pour récupérer le modèle
def get_model():
    return LinearRegression()

# Nom du modèle (pour affichage)
def get_model_name():
    return "LinearRegression"

