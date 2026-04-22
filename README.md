# ☕ Coffee Bean Quality Classifier

A machine learning web application that classifies coffee beans as **Premium** or **Defect** using KNN (K-Nearest Neighbors) with a scikit-learn Pipeline.

Built with **Streamlit** for the user interface.

## Features

- Upload coffee bean images and get instant classification
- Uses color statistics and color histograms as features
- Full scikit-learn Pipeline (Feature Extraction → Scaling → KNN)
- Clean and responsive web interface
- Model evaluation with confusion matrix and classification report
- Easy to retrain when you add new images

## Project Structure
> **Note**: Your actual class names may be `'premium'` and `'defect'` depending on your folder names.

## Installation & Setup

### 1. Clone or Download the Project

### 2. Install Dependencies

```bash
pip install -r requirements.txt


##3. Prepare Your Dataset
Put your coffee bean images into the correct folders:
data/good_coffee/ → Premium / Good quality beans
data/bad_coffee/  → Defect / Bad quality beans
(You can also use premium/ and defect/ — the code will detect the folder names automatically.)

##4. Train the Model
Bash python train_model.py
        This will:
Extract features from all images
Train the KNN Pipeline
Save the model as models/knn_coffee_classifier.pkl

5. Evaluate the Model (Recommended)
Bash python evaluate_model.py
            This shows:
Testaccuracy on unseen data
Precision, Recall, and F1-score
ConfusionMatrix  (saved as confusion_matrix.png)

6. Run the Web Application
Bash streamlit run app.py

## How to Use the App
Open the Streamlit app
Upload a clear photo of coffee beans
The model will instantly predict Premium or Defect
It also shows the confidence percentage

## Technologies Used
Python
Streamlit – Web interface
scikit-learn – KNN + Pipeline
OpenCV – Image processing
NumPy – Numerical computations
Joblib – Model saving/loading
Matplotlib + Seaborn – Visualization (evaluation)