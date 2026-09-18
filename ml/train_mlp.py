import os
import argparse
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    args = parser.parse_args()

    print(f"Loading dataset from {args.data}...")
    df = pd.read_csv(args.data)
    
    # Text and labels
    X = df['text'].astype(str)
    y = df['label'].astype(int)

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Convert text to TF-IDF features with massive vocabulary
    print("Vectorizing text (TF-IDF with 10,000 features)...")
    vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 3), stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    # Build an Ensemble Architecture for Maximum Strength
    print("Training Ensemble Architecture (Deep NN + Random Forest + LogReg)...")
    
    from sklearn.ensemble import VotingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    # 1. Deeper, wider Neural Network
    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128, 64), 
        activation='relu', 
        solver='adam', 
        max_iter=50,
        early_stopping=True,
        random_state=42
    )

    # 2. Decision Tree Ensemble
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)

    # 3. Robust Linear Baseline
    lr = LogisticRegression(max_iter=1000, C=2.0)

    # Combine them into a single, high-accuracy ensemble
    ensemble = VotingClassifier(
        estimators=[('dnn', mlp), ('rf', rf), ('lr', lr)],
        voting='soft' # Uses probability confidence to vote
    )

    ensemble.fit(X_train_vec, y_train)

    print("\nEvaluating Ultra-Strong Ensemble model...")
    y_pred = ensemble.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"✅ Validation Accuracy: {acc * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

    # Save models
    models_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "backend", "models")
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, "model_mlp.pkl")
    vocab_path = os.path.join(models_dir, "vectorizer.pkl")
    
    joblib.dump(ensemble, model_path)  # Saving the whole ensemble!
    joblib.dump(vectorizer, vocab_path)
    
    print(f"Model saved to: {model_path}")

if __name__ == "__main__":
    main()
