import cv2
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class CoffeeBeanFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    This is our custom transformer.
    It turns an image into 30 meaningful numbers that KNN can understand.
    """
    def __init__(self, image_size=(64, 64), bins=8):
        self.image_size = image_size   # All images resized to same size
        self.bins = bins               # How many color bins in histogram

    def fit(self, X, y=None):
        """Pipeline requires a fit method. We have nothing to learn, so just return self."""
        return self

    def transform(self, X):
        """
        X = list of image file paths (during training) or a temp file path (during prediction)
        Returns a numpy array of shape (n_images, 30)
        """
        features = []
        
        for img_path in X:
            # Read image using OpenCV
            img = cv2.imread(img_path)
            if img is None:
                # Safety: if image can't be read, return zeros
                features.append(np.zeros(self.bins * 3 + 6))
                continue
            
            # 1. Resize to fixed size (important for consistent features)
            img = cv2.resize(img, self.image_size)
            
            # 2. Convert BGR (OpenCV default) to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # 3. Color statistics (6 features)
            mean_rgb = np.mean(img, axis=(0, 1))      # average R, G, B
            std_rgb  = np.std(img, axis=(0, 1))       # variation in R, G, B
            color_stats = np.concatenate([mean_rgb, std_rgb])
            
            # 4. Color histogram (24 features)
            # This captures the distribution of colors (very important for coffee beans)
            hist_r = cv2.calcHist([img], [0], None, [self.bins], [0, 256]).flatten()
            hist_g = cv2.calcHist([img], [1], None, [self.bins], [0, 256]).flatten()
            hist_b = cv2.calcHist([img], [2], None, [self.bins], [0, 256]).flatten()
            hist = np.concatenate([hist_r, hist_g, hist_b])
            
            # 5. Combine everything → 30 features
            feature_vector = np.concatenate([color_stats, hist])
            features.append(feature_vector)
        
        return np.array(features)