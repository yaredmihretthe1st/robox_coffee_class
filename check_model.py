import joblib
import os

model_path = "models/knn_coffee_classifier.pkl"

if os.path.exists(model_path):
    try:
        model = joblib.load(model_path)
        print("✅ Model loaded successfully!")
        print(f"Type: {type(model)}")
        print(f"Pipeline steps: {list(model.named_steps.keys())}")
        
        # Show the KNN parameters
        print(f"KNN neighbors: {model.named_steps['knn'].n_neighbors}")
        print(f"Classes it knows: {model.classes_}")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print("❌ File not found!")