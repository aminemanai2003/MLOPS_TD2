import argparse
from model_pipeline import prepare_data, train_model, evaluate_model, save_model, load_model, print_metrics

def main(args):
    # 1️⃣ Préparer les données si demandé
    if args.prepare:
        X_train, X_test, y_train, y_test = prepare_data("insurance.csv")
        print("✅ Données préparées")
    else:
        # if not prepare, still need variables for training/evaluation
        X_train, X_test, y_train, y_test = prepare_data("insurance.csv")

    # 2️⃣ Entraîner le modèle
    if args.train:
        model = train_model(X_train, y_train)
        print("✅ Modèle entraîné")
    else:
        model = None

    # 3️⃣ Sauvegarder le modèle
    if args.save:
        if model is None:
            print("⚠️ Aucun modèle à sauvegarder, entraînez-le d'abord avec --train")
        else:
            save_model(model, "insurance_model.pkl")
            print("✅ Modèle sauvegardé sous 'insurance_model.pkl'")

    # 4️⃣ Évaluer le modèle
    if args.evaluate:
        try:
            # Load model if not trained in this session
            if model is None:
                model = load_model("insurance_model.pkl")
                print("✅ Modèle chargé pour évaluation")
            print_metrics(model, X_test, y_test)
        except FileNotFoundError:
            print("⚠️ Aucun modèle sauvegardé trouvé, entraînez-le et sauvegardez-le d'abord.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML Insurance Dataset")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument("--train", action="store_true", help="Entraîner le modèle")
    parser.add_argument("--save", action="store_true", help="Sauvegarder le modèle")
    parser.add_argument("--evaluate", action="store_true", help="Évaluer le modèle")
    args = parser.parse_args()
    main(args)

