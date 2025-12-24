"""
Model Pipeline for Parkinson's Disease Classification
Contains all data processing, feature engineering, and modeling functions
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    balanced_accuracy_score, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, numpy2ri, r, conversion
from rpy2.robjects.packages import importr, isinstalled
import subprocess
import os
import joblib


def setup_r_environment():
    """
    Set up R environment and install RLT package if needed
    """
    print("Setting up R environment...")
    
    try:
        # Import utilities
        utils = importr('utils')
        
        # Install RLT if not available
        if not isinstalled('RLT'):
            print("Installing RLT package...")
            try:
                utils.install_packages('RLT')
            except:
                subprocess.run(['R', '-e', "install.packages('RLT', repos='https://cloud.r-project.org')"])
            print("RLT installed successfully!")
        
        # Import R packages
        RLT = importr('RLT')
        base = importr('base')
        stats = importr('stats')
        
        print("R environment setup complete!")
        return RLT, base, stats
    except Exception as e:
        print(f"Warning during R environment setup: {e}")
        print("Continuing anyway...")
        return None, None, None


def load_data(file_path):
    """
    Load Parkinson's dataset from CSV file
    
    Args:
        file_path: Path to parkinsons.data file
    
    Returns:
        DataFrame with loaded data
    """
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def explore_data(df):
    """
    Perform exploratory data analysis
    
    Args:
        df: Input DataFrame
    """
    print("\n=== Parkinson Classification Dataset ===")
    print(f"Shape: {df.shape}")
    print(f"\nColumn Info:")
    print(df.info())
    print(f"\nMissing Values:\n{df.isna().sum()}")
    print(f"\nClass Distribution:\n{df['status'].value_counts()}")
    print(f"\nDescriptive Statistics:\n{df.describe().T}")


def plot_correlation_heatmap(df, save_path=None):
    """
    Plot correlation heatmap of features
    
    Args:
        df: Input DataFrame
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.drop(columns=['name'], errors='ignore').corr(), 
                cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap - Parkinson Classification")
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"Correlation heatmap saved to {save_path}")
    
    plt.show()


def clean_columns(df):
    """
    Clean column names by replacing special characters
    
    Args:
        df: Input DataFrame
    
    Returns:
        DataFrame with cleaned column names
    """
    df.columns = [
        c.replace(":", "_")
         .replace("(", "")
         .replace(")", "")
         .replace("%", "Pct") 
        for c in df.columns
    ]
    return df


def preprocess_data(df):
    """
    Preprocess data: clean columns, drop identifiers, impute missing values
    
    Args:
        df: Input DataFrame
    
    Returns:
        Preprocessed DataFrame
    """
    print("Preprocessing data...")
    
    # Clean column names
    df = clean_columns(df)
    
    # Drop identifier columns
    df = df.drop(columns=["name"], errors="ignore")
    
    # Impute missing values
    df = df.apply(pd.to_numeric, errors="coerce").fillna(df.mean())
    
    print("Preprocessing complete!")
    return df


def split_features_target(df, target_col="status"):
    """
    Split DataFrame into features and target
    
    Args:
        df: Input DataFrame
        target_col: Name of target column
    
    Returns:
        Tuple of (X, y) where X is features and y is target
    """
    y = df[target_col].astype(int).values
    X = df.drop(columns=[target_col])
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    return X, y


def engineer_features(X, degree=2, n_components=15):
    """
    Apply feature engineering: scaling, polynomial features, and PCA
    
    Args:
        X: Input features DataFrame
        degree: Degree for polynomial features
        n_components: Number of PCA components
    
    Returns:
        DataFrame with engineered features
    """
    print("Engineering features...")
    print(f"  - Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"  - Creating polynomial interactions (degree={degree})...")
    poly = PolynomialFeatures(degree=degree, interaction_only=True, include_bias=False)
    X_poly = poly.fit_transform(X_scaled)
    print(f"    Polynomial features shape: {X_poly.shape}")
    
    print(f"  - Applying PCA (n_components={n_components})...")
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_poly)
    print(f"    PCA features shape: {X_pca.shape}")
    print(f"    Explained variance ratio: {pca.explained_variance_ratio_.sum():.4f}")
    
    return pd.DataFrame(X_pca), scaler, poly, pca


def train_rlt_classifier(X, y, ntrees=150, nmin=30, alpha=0.2, 
                         muting_percent=0.2, protect=3, combsplit=3, 
                         embed_ntrees=10):
    """
    Train RLT (Reinforcement Learning Trees) classifier
    
    Args:
        X: Feature matrix (DataFrame or numpy array)
        y: Target vector
        ntrees: Number of trees
        nmin: Minimum node size
        alpha: Alpha parameter
        muting_percent: Muting percentage
        protect: Protection parameter
        combsplit: Combination split parameter
        embed_ntrees: Number of embedded trees
    
    Returns:
        Trained RLT model
    """
    print("\nTraining RLT Classifier...")
    print(f"  Parameters: ntrees={ntrees}, nmin={nmin}, alpha={alpha}")
    
    # Convert target to R factor
    y_factor = ro.FactorVector(ro.IntVector(y))
    
    # Convert features to R matrix
    X_matrix = ro.r.matrix(
        ro.FloatVector(X.values.flatten()), 
        nrow=X.shape[0], 
        ncol=X.shape[1]
    )
    
    # Train model
    rlt_model = r['RLT'](
        x=X_matrix,
        y=y_factor,
        model="classification",
        ntrees=ntrees,
        nmin=nmin,
        alpha=alpha,
        muting_percent=muting_percent,
        protect=protect,
        combsplit=combsplit,
        reinforcement=True,
        embed_ntrees=embed_ntrees
    )
    
    print("RLT model training complete!")
    return rlt_model


def predict_rlt(model, X):
    """
    Make predictions using trained RLT model
    
    Args:
        model: Trained RLT model
        X: Feature matrix (DataFrame or numpy array)
    
    Returns:
        Numpy array of predictions
    """
    print("Making predictions...")

    # Ensure rpy2 conversion rules are initialized in this thread
    # (Flask can handle requests in separate threads, which do not
    # inherit the ContextVar set at import time.)
    try:
        conversion.set_conversion(ro.default_converter)
    except Exception as e:
        print(f"Warning setting rpy2 conversion: {e}")

    # Ensure X is a numeric 2D numpy array
    if isinstance(X, pd.DataFrame):
        vals = X.to_numpy(dtype=float)
    else:
        vals = np.asarray(X, dtype=float)

    if vals.ndim == 1:
        vals = vals.reshape(1, -1)

    nrow, ncol = vals.shape

    # Build an R numeric matrix from the numpy array (no converters needed)
    X_matrix = ro.r.matrix(
        ro.FloatVector(vals.ravel()),
        nrow=nrow,
        ncol=ncol
    )

    # Call RLT's predict; result is an R list with element "Prediction"
    res = r["predict"](model, X_matrix)
    pred_r = res.rx2("Prediction")

    # Turn the R vector into a plain numpy int array via the Python sequence API
    predictions = np.array(list(pred_r), dtype=int)
    
    print(f"Predictions complete: {len(predictions)} samples")
    return predictions


def evaluate_classifier(y_true, y_pred):
    """
    Evaluate classification model performance
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    
    Returns:
        Dictionary of metrics
    """
    print("\n=== Classification Metrics ===")
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred)
    }
    
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name.replace('_', ' ').title()}: {metric_value:.4f}")
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, save_path=None):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path: Optional path to save the figure
    """
    cm = pd.crosstab(
        pd.Series(y_true, name="Actual"), 
        pd.Series(y_pred, name="Predicted")
    )
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix - RLT Classifier")
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def save_metrics(metrics, output_path):
    """
    Save metrics to a text file
    
    Args:
        metrics: Dictionary of metrics
        output_path: Path to save metrics
    """
    with open(output_path, 'w') as f:
        f.write("=== RLT Classification Metrics ===\n\n")
        for metric_name, metric_value in metrics.items():
            f.write(f"{metric_name.replace('_', ' ').title()}: {metric_value:.4f}\n")
    
    print(f"Metrics saved to {output_path}")


def save_pipeline(model, scaler, poly, pca, output_dir="models"):
    """
    Save the trained model and feature engineering objects
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save R model
    model_path = os.path.join(output_dir, "rlt_model.rds")
    r['saveRDS'](model, model_path)
    
    # Save sklearn objects
    joblib.dump(scaler, os.path.join(output_dir, "scaler.joblib"))
    joblib.dump(poly, os.path.join(output_dir, "poly.joblib"))
    joblib.dump(pca, os.path.join(output_dir, "pca.joblib"))
    
    print(f"Pipeline saved to {output_dir}")


def load_pipeline(model_dir="models"):
    """
    Load the trained model and feature engineering objects
    """
    print(f"Loading pipeline from {model_dir}...")
    
    # Load R model
    model_path = os.path.join(model_dir, "rlt_model.rds")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    rlt_model = r['readRDS'](model_path)
    
    # Load sklearn objects
    scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
    poly = joblib.load(os.path.join(model_dir, "poly.joblib"))
    pca = joblib.load(os.path.join(model_dir, "pca.joblib"))
    
    print("Pipeline loaded successfully!")
    return rlt_model, scaler, poly, pca


def preprocess_single_input(input_data, scaler, poly, pca):
    """
    Preprocess a single input sample or batch for prediction
    
    Args:
        input_data: DataFrame or numpy array with original features
        scaler, poly, pca: Trained transformation objects
        
    Returns:
        Transformed features ready for RLT model
    """
    # Ensure input is 2D
    if isinstance(input_data, list):
        input_data = np.array(input_data).reshape(1, -1)
    elif isinstance(input_data, np.ndarray) and len(input_data.shape) == 1:
        input_data = input_data.reshape(1, -1)
    
    # If scaler has feature names, try to provide them to avoid warnings
    if hasattr(scaler, "feature_names_in_"):
        input_data = pd.DataFrame(input_data, columns=scaler.feature_names_in_)
        
    # Apply transformations
    X_scaled = scaler.transform(input_data)
    X_poly = poly.transform(X_scaled)
    X_pca = pca.transform(X_poly)
    
    return pd.DataFrame(X_pca)
