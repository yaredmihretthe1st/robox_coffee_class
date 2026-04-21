import os

def load_data(data_dir="data"):
    """
    Scans your good_coffee/ and bad_coffee/ folders.
    Returns:
        X = list of full image paths
        y = list of labels ("good" or "bad")
    """
    X = []
    y = []
    
    for label_folder in ["good_coffee", "bad_coffee"]:
        folder_path = os.path.join(data_dir, label_folder)
        if not os.path.exists(folder_path):
            continue
            
        clean_label = label_folder.replace("_coffee", "")  # "good" or "bad"
        
        for filename in os.listdir(folder_path):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                full_path = os.path.join(folder_path, filename)
                X.append(full_path)
                y.append(clean_label)
    
    print(f"✅ Loaded {len(X)} images → {y.count('good')} good + {y.count('bad')} bad")
    return X, y