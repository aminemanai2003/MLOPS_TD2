# model_pipeline.py
"""
Pipeline ML réutilisable pour n'importe quel modèle de régression.
Utilise config.py pour la configuration centralisée.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import joblib
import config


def prepare_data(file_path=None):
    if file_path is None:
        file_path = config.DATA_CONFIG['file_path']
    
    df = pd.read_csv(file_path)
    categorical_cols = config.DATA_CONFIG['categorical_columns']
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    target_col = config.DATA_CONFIG['target_column']
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    
    test_size = config.DATA_CONFIG['test_size']
    random_state = config.DATA_CONFIG['random_state']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, model=None):
    if model is None:
        model = config.get_model()
    
    if config.TRAINING_CONFIG['verbose']:
        print(f"🔄 Entraînement avec {config.get_model_name()}...")
    
    model.fit(X_train, y_train)
    
    if config.TRAINING_CONFIG['verbose']:
        print(f"✅ Entraînement terminé avec {config.get_model_name()}")
    
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = mse ** 0.5
    return mse, r2, mae, rmse


def save_model(model, file_name=None):
    if file_name is None:
        file_name = config.PATHS['model_file']
    joblib.dump(model, file_name)
    if config.TRAINING_CONFIG['verbose']:
        print(f"💾 Modèle sauvegardé dans {file_name}")


def load_model(file_name=None):
    if file_name is None:
        file_name = config.PATHS['model_file']
    model = joblib.load(file_name)
    if config.TRAINING_CONFIG['verbose']:
        print(f"📂 Modèle chargé depuis {file_name}")
    return model


def print_metrics(model, X_test, y_test):
    """
    Affiche les métriques du modèle.
    """
    mse, r2, mae, rmse = evaluate_model(model, X_test, y_test)
    print(f"📊 MSE: {mse:.4f}")
    print(f"📈 R²: {r2:.4f}")
    print(f"📉 MAE: {mae:.4f}")
    print(f"✅ RMSE: {rmse:.4f}")

