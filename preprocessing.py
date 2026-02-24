import psutil
import os
from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

def get_memory_usage():
    """Returns the current memory usage of the process in MB."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def load_and_split_data(test_size=0.2, random_state=42):
    """Loads Covertype data and performs a stratified split."""
    data = fetch_covtype()
    X, y = data.data, data.target
    # Shift to 0-indexing for compatibility with XGBoost
    y = y - 1 
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

def get_preprocessor():
    """Returns the ColumnTransformer for scaling numerical features."""
    # Covertype: first 10 columns are numerical, others are binary
    num_features = list(range(10))
    preprocessor = ColumnTransformer([
        ('num_scaler', StandardScaler(), num_features)
    ], remainder='passthrough')
    return preprocessor