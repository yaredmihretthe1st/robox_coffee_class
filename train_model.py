import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from utils.data_loader import load_data
from utils.feature_extraction import CoffeeBeanFeatureExtractor

def train_pipeline():
    print("🚀 Starting Coffee Bean KNN Pipeline Training...\n")
    
    # Step 1: Load images and labels
    X, y = load_data("data")
    if len(X) == 0:
        print("❌ No images found in data/good_coffee or data/bad_coffee!")
        return
    
    # Step 2: Create the full Pipeline (this is the "pipeline format" you asked for)
    pipeline = Pipeline([
        ('feature_extractor', CoffeeBeanFeatureExtractor(image_size=(64, 64), bins=8)),  # Step 2a
        ('scaler', StandardScaler()),                                                   # Step 2b
        ('knn', KNeighborsClassifier(n_neighbors=5, weights='distance'))                # Step 2c
    ])
    
    # Step 3: Train the entire pipeline in one line
    print("Training Pipeline (Feature Extraction + Scaling + KNN)...")
    pipeline.fit(X, y)
    
    # Step 4: Save the trained pipeline as .pkl
    os.makedirs("models", exist_ok=True)
    model_path = "models/knn_coffee_classifier.pkl"
    joblib.dump(pipeline, model_path)
    print(f"✅ Model successfully saved to {model_path}")
    
    # Step 5: Show training accuracy (just for you to see)
    accuracy = pipeline.score(X, y)
    print(f"📊 Training Accuracy: {accuracy:.1%}")
    
    print("\n🎉 Training complete! You can now run the Streamlit app.")

if __name__ == "__main__":
    train_pipeline()