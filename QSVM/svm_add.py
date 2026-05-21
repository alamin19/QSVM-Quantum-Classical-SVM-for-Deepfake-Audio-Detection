import numpy as np
import os
import argparse
import pandas as pd
from PIL import Image
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, roc_curve, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold
import glob
import warnings
warnings.filterwarnings('ignore')

# Set seeds
np.random.seed(42)

# ------------------------- Argument Parser ------------------------- #
parser = argparse.ArgumentParser(description="SVM Classification with Different Kernels and 5-Fold Cross-Validation")
parser.add_argument("--input_dir", type=str, required=True,
                    help="Path to the directory containing class subfolders with images.")
parser.add_argument("--samples", type=int, default=100, 
                    help="Sample sizes per class (default: 100)")
parser.add_argument("--output_csv", type=str, default="svm_results.csv",
                    help="Output CSV file name (default: svm_results.csv)")

# ------------------------- Load Images ------------------------- #
def load_images_balanced(directory, samples_per_class=50):
    """Load balanced dataset with specified samples per class"""
    images = []
    labels = []
    
    class_dirs = sorted([d for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))])
    print(f"Found classes: {class_dirs}")
    
    for class_id, class_dir in enumerate(class_dirs):
        class_path = os.path.join(directory, class_dir)
        image_files = glob.glob(os.path.join(class_path, "*.jpg")) + glob.glob(os.path.join(class_path, "*.png"))
        
        # Shuffle and limit samples
        np.random.shuffle(image_files)
        image_files = image_files[:samples_per_class]
        
        print(f"Class {class_dir}: Loading {len(image_files)} images")
        
        for img_path in image_files:
            try:
                # Load and preprocess image
                img_pil = Image.open(img_path)
                img_gray = img_pil.convert('L').resize((64, 64))
                img_array = np.array(img_gray).flatten() / 255.0
                images.append(img_array)
                labels.append(class_id)
            except Exception as e:
                print(f"Error with {img_path}: {e}")
    
    return np.array(images), np.array(labels)

# ------------------------- SVM Model ------------------------- #
def train_svm(X_train, y_train, X_val, y_val, kernel='rbf', n_components=10, **kernel_params):
    """Train and evaluate SVM model with specified kernel and parameters"""
    
    # Apply PCA
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_val_pca = pca.transform(X_val)
    
    # Normalize data
    X_train_norm = (X_train_pca - X_train_pca.min()) / (X_train_pca.max() - X_train_pca.min())
    X_val_norm = (X_val_pca - X_train_pca.min()) / (X_train_pca.max() - X_train_pca.min())
    
    # Train SVM
    clf = SVC(kernel=kernel, probability=True, random_state=42, **kernel_params)
    clf.fit(X_train_norm, y_train)
    
    # Predictions
    y_pred = clf.predict(X_val_norm)
    probs = clf.predict_proba(X_val_norm)
    
    return y_pred, probs

# ------------------------- Evaluation Metrics ------------------------- #
def calculate_metrics(y_true, y_pred, probs):
    """Calculate comprehensive evaluation metrics"""
    
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred) * 100
    precision = precision_score(y_true, y_pred, average='weighted') * 100
    recall = recall_score(y_true, y_pred, average='weighted') * 100
    f1 = f1_score(y_true, y_pred, average='weighted') * 100
    
    # Confusion matrix metrics
    cm = confusion_matrix(y_true, y_pred)
    
    # For binary classification
    if cm.shape == (2, 2) and probs is not None:
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # ROC curve and EER
        if probs.shape[1] > 1:
            fpr_vals, tpr_vals, _ = roc_curve(y_true, probs[:, 1])
            fnr_vals = 1 - tpr_vals
            eer_idx = np.nanargmin(np.abs(fpr_vals - fnr_vals))
            eer = fpr_vals[eer_idx] if len(fpr_vals) > 0 else 0
        else:
            eer = 0
        
        # Margin width (confidence measure)
        if probs.shape[1] > 1:
            margin_widths = np.abs(probs[:, 0] - probs[:, 1])
            margin_rate = np.mean(margin_widths)
        else:
            margin_rate = 0
    else:
        fpr = 0
        eer = 0
        margin_rate = 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'fpr': fpr,
        'eer': eer,
        'margin_rate': margin_rate
    }

# ------------------------- Main ------------------------- #
def main():
    args = parser.parse_args()
    
    print(f"Loading images from: {args.input_dir}")
    X, y = load_images_balanced(args.input_dir, samples_per_class=args.samples)
    print(f"Total images loaded: {len(X)}")
    print(f"Classes: {np.unique(y)}")
    
    # Different SVM configurations to test
    svm_configs = [
        # Linear kernels
        {'kernel': 'linear', 'name': 'Linear'},
        {'kernel': 'linear', 'C': 0.1, 'name': 'Linear_C0.1'},
        {'kernel': 'linear', 'C': 10, 'name': 'Linear_C10'},
        
        # RBF kernels
        {'kernel': 'rbf', 'name': 'RBF_default'},
        {'kernel': 'rbf', 'C': 0.1, 'name': 'RBF_C0.1'},
        {'kernel': 'rbf', 'C': 10, 'name': 'RBF_C10'},
        {'kernel': 'rbf', 'gamma': 'scale', 'name': 'RBF_gamma_scale'},
        {'kernel': 'rbf', 'gamma': 'auto', 'name': 'RBF_gamma_auto'},
        {'kernel': 'rbf', 'gamma': 0.001, 'name': 'RBF_gamma0.001'},
        {'kernel': 'rbf', 'gamma': 0.01, 'name': 'RBF_gamma0.01'},
        
        # Polynomial kernels
        {'kernel': 'poly', 'degree': 2, 'name': 'Poly_degree2'},
        {'kernel': 'poly', 'degree': 3, 'name': 'Poly_degree3'},
        {'kernel': 'poly', 'degree': 4, 'name': 'Poly_degree4'},
        {'kernel': 'poly', 'degree': 2, 'C': 0.1, 'name': 'Poly_degree2_C0.1'},
        {'kernel': 'poly', 'degree': 3, 'C': 10, 'name': 'Poly_degree3_C10'},
        
        # Sigmoid kernel
        {'kernel': 'sigmoid', 'name': 'Sigmoid_default'},
        {'kernel': 'sigmoid', 'gamma': 'scale', 'name': 'Sigmoid_gamma_scale'},
        {'kernel': 'sigmoid', 'gamma': 0.01, 'name': 'Sigmoid_gamma0.01'},
    ]
    
    # PCA dimensions to test
    pca_dimensions = [2, 4, 6, 8, 10, 12]
    
    # Initialize results storage
    all_results = []
    
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for n_components in pca_dimensions:
        print(f"\n{'='*80}")
        print(f"TESTING PCA DIMENSION: {n_components}")
        print(f"{'='*80}")
        
        for config in svm_configs:
            config_name = config.pop('name')
            print(f"\n--- Testing {config_name} with PCA={n_components} ---")
            
            # Results for this configuration across all folds
            fold_results = []
            
            for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X, y)):
                print(f"Fold {fold_idx + 1}/5", end=" ")
                
                # Split data
                X_train, X_val = X[train_idx], X[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                try:
                    # Train and evaluate
                    y_pred, probs = train_svm(X_train, y_train, X_val, y_val, 
                                            n_components=n_components, **config)
                    
                    # Calculate metrics
                    metrics = calculate_metrics(y_val, y_pred, probs)
                    fold_results.append(metrics)
                    
                    print(f"- Acc: {metrics['accuracy']:.2f}%")
                    
                except Exception as e:
                    print(f"- Error: {e}")
                    continue
            
            if fold_results:
                # Calculate mean and std across folds
                mean_results = {}
                std_results = {}
                
                for metric in fold_results[0].keys():
                    values = [result[metric] for result in fold_results]
                    mean_results[metric] = np.mean(values)
                    std_results[metric] = np.std(values)
                
                # Store results
                result_row = {
                    'Configuration': config_name,
                    'PCA_Dimension': n_components,
                    'Kernel': config.get('kernel', 'unknown'),
                    'Mean_Accuracy': mean_results['accuracy'],
                    'Std_Accuracy': std_results['accuracy'],
                    'Mean_Precision': mean_results['precision'],
                    'Std_Precision': std_results['precision'],
                    'Mean_Recall': mean_results['recall'],
                    'Std_Recall': std_results['recall'],
                    'Mean_F1_Score': mean_results['f1_score'],
                    'Std_F1_Score': std_results['f1_score'],
                    'Mean_FPR': mean_results['fpr'],
                    'Std_FPR': std_results['fpr'],
                    'Mean_EER': mean_results['eer'],
                    'Std_EER': std_results['eer'],
                    'Mean_Margin_Rate': mean_results['margin_rate'],
                    'Std_Margin_Rate': std_results['margin_rate'],
                    'Num_Folds': len(fold_results)
                }
                
                # Add hyperparameters to the result
                for param, value in config.items():
                    if param != 'kernel':
                        result_row[f'Param_{param}'] = value
                
                all_results.append(result_row)
                
                print(f"Average Results: Acc={mean_results['accuracy']:.2f}±{std_results['accuracy']:.2f}%, "
                      f"F1={mean_results['f1_score']:.2f}±{std_results['f1_score']:.2f}%")
            
            # Add name back to config for next iteration
            config['name'] = config_name
    
    # Save results to CSV
    if all_results:
        df_results = pd.DataFrame(all_results)
        df_results = df_results.sort_values(['Mean_Accuracy'], ascending=False)
        df_results.to_csv(args.output_csv, index=False)
        
        print(f"\n{'='*80}")
        print("RESULTS SAVED TO CSV")
        print(f"{'='*80}")
        print(f"Results saved to: {args.output_csv}")
        print(f"Total configurations tested: {len(all_results)}")
        
        # Display top 10 results
        print(f"\nTop 10 Configurations by Accuracy:")
        top_results = df_results.head(10)
        for idx, row in top_results.iterrows():
            print(f"{row['Configuration']} (PCA={row['PCA_Dimension']}): "
                  f"Acc={row['Mean_Accuracy']:.2f}±{row['Std_Accuracy']:.2f}%, "
                  f"F1={row['Mean_F1_Score']:.2f}±{row['Std_F1_Score']:.2f}%")
    
    else:
        print("No results to save!")

if __name__ == "__main__":
    main()