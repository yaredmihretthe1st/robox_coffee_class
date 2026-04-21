import os
import sys
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    ConfusionMatrixDisplay
)

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_loader import load_data

def evaluate_model(test_size=0.25, random_state=42):
    print("🚀 Starting Model Evaluation...\n")
    
    # 1. Load all data
    X_paths, y = load_data("data")
    
    if len(X_paths) == 0:
        print("❌ No images found in data folder!")
        return
    
    print(f"Total images loaded: {len(X_paths)}")
    print(f"Classes: {set(y)}")
    
    # 2. Split into Train and Test
    X_train_paths, X_test_paths, y_train, y_test = train_test_split(
        X_paths, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    print(f"\nTrain set: {len(X_train_paths)} images")
    print(f"Test set : {len(X_test_paths)} images")
    
    # 3. Load the trained Pipeline
    model_path = "models/knn_coffee_classifier.pkl"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please run `python train_model.py` first.")
        return
    
    pipeline = joblib.load(model_path)
    print("✅ Pipeline loaded successfully!")
    
    # 4. Train on train set only (important!)
    print("\nTraining Pipeline on Train set...")
    pipeline.fit(X_train_paths, y_train)
    
    # 5. Predict on Test set
    print("Predicting on Test set...")
    y_pred = pipeline.predict(X_test_paths)
    
    # 6. Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*50)
    print("📊 MODEL EVALUATION RESULTS")
    print("="*50)
    print(f"Test Accuracy          : {accuracy:.1%}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4))
    
    # 7. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=pipeline.classes_)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=pipeline.classes_,
                yticklabels=pipeline.classes_)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.show()
    
    print(f"\n✅ Confusion Matrix saved as 'confusion_matrix.png'")
    print("\nEvaluation Complete! 🎉")

if __name__ == "__main__":
    evaluate_model(test_size=0.25)   # You can change test_size (e.g. 0.2 or 0.3)