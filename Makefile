# Makefile - MLOps Insurance Project
# Département Informatique - UP ASI
# Bureau: E204
# 2024/2025 - MLOps - Intégration continue

# Déclaration des variables
PYTHON = python3
ENV_NAME = mlops_env
REQUIREMENTS = requirements.txt
MAIN = main.py
MODEL_FILE = insurance_model.pkl

.PHONY: setup data train test deploy notebook clean

# 1. Configuration de l'environnement
setup:
	@echo "📦 Création de l'environnement virtuel et installation des dépendances..."
	$(PYTHON) -m venv $(ENV_NAME)
	. $(ENV_NAME)/bin/activate && pip install --upgrade pip && pip install -r $(REQUIREMENTS)

# 2. Préparation des données
data:
	@echo "📊 Préparation des données..."
	$(PYTHON) $(MAIN) --prepare

# 3. Entraînement du modèle
train:
	@echo "🤖 Entraînement du modèle..."
	$(PYTHON) $(MAIN) --train

# 4. Tests unitaires
test:
	@echo "🧪 Exécution des tests..."
	$(PYTHON) -m unittest discover -s tests -p "test_*.py"

# 5. Déploiement du modèle
deploy:
	@echo "🚀 Déploiement du modèle..."
	@if [ -f $(MODEL_FILE) ]; then \
		echo "✅ Modèle prêt à être déployé ($(MODEL_FILE))"; \
	else \
		echo "⚠️ Aucun modèle trouvé, exécutez 'make train save' d'abord."; \
	fi

# 6. Démarrage de Jupyter Notebook
notebook:
	@echo "📓 Démarrage de Jupyter Notebook..."
	. $(ENV_NAME)/bin/activate && jupyter notebook

# 7. Nettoyage des fichiers temporaires
clean:
	@echo "🧹 Nettoyage..."
	rm -f $(MODEL_FILE)
	find . -type d -name "__pycache__" -exec rm -rf {} +

