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

# Quantum SVM imports
try:
    from qiskit.circuit.library import ZZFeatureMap, ZFeatureMap, PauliFeatureMap, RealAmplitudes
    from qiskit.primitives import StatevectorSampler as Sampler
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    from qiskit_machine_learning.state_fidelities import ComputeUncompute
    QISKIT_AVAILABLE = True
    print("Qiskit successfully imported")
except ImportError as e:
    print(f"Warning: Qiskit not available. Error: {e}")
    QISKIT_AVAILABLE = False

# Set seeds
np.random.seed(42)

# ------------------------- Argument Parser ------------------------- #
parser = argparse.ArgumentParser(description="QSVM Classification with Different Quantum Kernels and 5-Fold Cross-Validation")
parser.add_argument("--input_dir", type=str, required=True,
                    help="Path to the directory containing class subfolders with images.")
parser.add_argument("--samples", type=int, default=100, 
                    help="Sample sizes per class (default: 100)")
parser.add_argument("--output_csv", type=str, default="qsvm_results.csv",
                    help="Output CSV file name (default: qsvm_results.csv)")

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

# ------------------------- QSVM Model ------------------------- #
def train_qsvm(X_train, y_train, X_val, y_val, config):
    """Train and evaluate Quantum SVM model with specified configuration"""
    
    if not QISKIT_AVAILABLE:
        print("Qiskit not available, skipping QSVM")
        return None, None
    
    try:
        # Extract configuration parameters
        feature_map_type = config['feature_map_type']
        kernel_type = config.get('kernel_type', 'quantum')
        n_components = config['n_components']
        reps = config.get('reps', 2)
        entanglement = config.get('entanglement', 'linear')
        
        # Apply PCA
        pca = PCA(n_components=n_components)
        X_train_pca = pca.fit_transform(X_train)
        X_val_pca = pca.transform(X_val)
        
        # Normalize data
        X_train_norm = (X_train_pca - X_train_pca.min()) / (X_train_pca.max() - X_train_pca.min())
        X_val_norm = (X_val_pca - X_train_pca.min()) / (X_train_pca.max() - X_train_pca.min())
        
        if kernel_type == 'quantum':
            # Create different feature maps
            if feature_map_type == 'ZZFeatureMap':
                feature_map = ZZFeatureMap(
                    feature_dimension=n_components, 
                    reps=reps,
                    entanglement=entanglement
                )
            elif feature_map_type == 'ZFeatureMap':
                feature_map = ZFeatureMap(
                    feature_dimension=n_components, 
                    reps=reps
                )
            elif feature_map_type == 'PauliFeatureMap':
                feature_map = PauliFeatureMap(
                    feature_dimension=n_components,
                    reps=reps,
                    paulis=['Z', 'ZZ'],
                    entanglement=entanglement
                )
            elif feature_map_type == 'RealAmplitudes':
                feature_map = RealAmplitudes(
                    num_qubits=n_components,
                    reps=reps,
                    entanglement=entanglement
                )
            else:
                raise ValueError(f"Unknown feature map type: {feature_map_type}")
            
            # Create quantum kernel
            fidelity = ComputeUncompute(sampler=Sampler())
            quantum_kernel = FidelityQuantumKernel(fidelity=fidelity, feature_map=feature_map)
            
            # Train quantum SVM with quantum kernel
            qsvm = SVC(kernel=quantum_kernel.evaluate, probability=True, random_state=42, 
                      C=config.get('C', 1.0))
            
        else:
            # Use classical kernels for comparison
            qsvm = SVC(kernel=kernel_type, probability=True, random_state=42,
                      C=config.get('C', 1.0), gamma=config.get('gamma', 'scale'))
        
        # Train the model
        qsvm.fit(X_train_norm, y_train)
        
        # Make predictions
        y_pred = qsvm.predict(X_val_norm)
        probs = qsvm.predict_proba(X_val_norm)
        
        return y_pred, probs
    
    except Exception as e:
        print(f"QSVM training failed with config {config}: {e}")
        return None, None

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
    
    if not QISKIT_AVAILABLE:
        print("Qiskit is not available. Please install qiskit and qiskit-machine-learning.")
        return
    
    print(f"Loading images from: {args.input_dir}")
    X, y = load_images_balanced(args.input_dir, samples_per_class=args.samples)
    print(f"Total images loaded: {len(X)}")
    print(f"Classes: {np.unique(y)}")
    
    # Different QSVM configurations to test
    qsvm_configs = [
        # Classical kernels for comparison
        {'feature_map_type': 'Classical', 'kernel_type': 'rbf', 'n_components': 4, 'name': 'Classical_RBF'},
        {'feature_map_type': 'Classical', 'kernel_type': 'linear', 'n_components': 4, 'name': 'Classical_Linear'},
        {'feature_map_type': 'Classical', 'kernel_type': 'poly', 'n_components': 4, 'name': 'Classical_Poly'},
        
        # ZZFeatureMap configurations
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 1, 'entanglement': 'linear', 'name': 'ZZ_2q_1rep_linear'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 2, 'entanglement': 'linear', 'name': 'ZZ_2q_2rep_linear'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 3, 'entanglement': 'linear', 'name': 'ZZ_2q_3rep_linear'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'linear', 'name': 'ZZ_3q_1rep_linear'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 2, 'entanglement': 'linear', 'name': 'ZZ_3q_2rep_linear'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 4, 'reps': 1, 'entanglement': 'linear', 'name': 'ZZ_4q_1rep_linear'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 4, 'reps': 2, 'entanglement': 'linear', 'name': 'ZZ_4q_2rep_linear'},
        
        # ZZFeatureMap with full entanglement
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 1, 'entanglement': 'full', 'name': 'ZZ_2q_1rep_full'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 2, 'entanglement': 'full', 'name': 'ZZ_2q_2rep_full'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'full', 'name': 'ZZ_3q_1rep_full'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 4, 'reps': 1, 'entanglement': 'full', 'name': 'ZZ_4q_1rep_full'},
        
        # ZZFeatureMap with circular entanglement
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'circular', 'name': 'ZZ_3q_1rep_circular'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 4, 'reps': 1, 'entanglement': 'circular', 'name': 'ZZ_4q_1rep_circular'},
        
        # PauliFeatureMap configurations
        {'feature_map_type': 'PauliFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 1, 'entanglement': 'linear', 'name': 'Pauli_2q_1rep_linear'},
        {'feature_map_type': 'PauliFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 2, 'entanglement': 'linear', 'name': 'Pauli_2q_2rep_linear'},
        {'feature_map_type': 'PauliFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'linear', 'name': 'Pauli_3q_1rep_linear'},
        {'feature_map_type': 'PauliFeatureMap', 'kernel_type': 'quantum', 'n_components': 4, 'reps': 1, 'entanglement': 'linear', 'name': 'Pauli_4q_1rep_linear'},
        {'feature_map_type': 'PauliFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 1, 'entanglement': 'full', 'name': 'Pauli_2q_1rep_full'},
        {'feature_map_type': 'PauliFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'full', 'name': 'Pauli_3q_1rep_full'},
        
        # RealAmplitudes configurations (Variational forms)
        {'feature_map_type': 'RealAmplitudes', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 1, 'entanglement': 'linear', 'name': 'RealAmp_2q_1rep_linear'},
        {'feature_map_type': 'RealAmplitudes', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 2, 'entanglement': 'linear', 'name': 'RealAmp_2q_2rep_linear'},
        {'feature_map_type': 'RealAmplitudes', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'linear', 'name': 'RealAmp_3q_1rep_linear'},
        {'feature_map_type': 'RealAmplitudes', 'kernel_type': 'quantum', 'n_components': 4, 'reps': 1, 'entanglement': 'linear', 'name': 'RealAmp_4q_1rep_linear'},
        {'feature_map_type': 'RealAmplitudes', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 1, 'entanglement': 'full', 'name': 'RealAmp_2q_1rep_full'},
        {'feature_map_type': 'RealAmplitudes', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'full', 'name': 'RealAmp_3q_1rep_full'},
        
        # ZFeatureMap configurations
        {'feature_map_type': 'ZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 1, 'name': 'Z_2q_1rep'},
        {'feature_map_type': 'ZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 2, 'name': 'Z_2q_2rep'},
        {'feature_map_type': 'ZFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'name': 'Z_3q_1rep'},
        {'feature_map_type': 'ZFeatureMap', 'kernel_type': 'quantum', 'n_components': 4, 'reps': 1, 'name': 'Z_4q_1rep'},
        
        # Different C values for quantum kernels
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 2, 'entanglement': 'linear', 'C': 0.1, 'name': 'ZZ_2q_2rep_C0.1'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 2, 'reps': 2, 'entanglement': 'linear', 'C': 10, 'name': 'ZZ_2q_2rep_C10'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'full', 'C': 0.1, 'name': 'ZZ_3q_1rep_full_C0.1'},
        {'feature_map_type': 'ZZFeatureMap', 'kernel_type': 'quantum', 'n_components': 3, 'reps': 1, 'entanglement': 'full', 'C': 10, 'name': 'ZZ_3q_1rep_full_C10'},
    ]
    
    # Initialize results storage
    all_results = []
    
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    print(f"\n{'='*80}")
    print(f"TESTING {len(qsvm_configs)} QSVM CONFIGURATIONS")
    print(f"{'='*80}")
    
    for config_idx, config in enumerate(qsvm_configs):
        config_name = config['name']
        print(f"\n--- Testing Configuration {config_idx + 1}/{len(qsvm_configs)}: {config_name} ---")
        
        # Results for this configuration across all folds
        fold_results = []
        successful_folds = 0
        
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X, y)):
            print(f"Fold {fold_idx + 1}/5", end=" ")
            
            # Split data
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            try:
                # Train and evaluate
                y_pred, probs = train_qsvm(X_train, y_train, X_val, y_val, config)
                
                if y_pred is not None and probs is not None:
                    # Calculate metrics
                    metrics = calculate_metrics(y_val, y_pred, probs)
                    fold_results.append(metrics)
                    successful_folds += 1
                    
                    print(f"- Acc: {metrics['accuracy']:.2f}%")
                else:
                    print("- Failed")
                    
            except Exception as e:
                print(f"- Error: {e}")
                continue
        
        if fold_results and successful_folds >= 3:  # Require at least 3 successful folds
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
                'Feature_Map': config['feature_map_type'],
                'Kernel_Type': config.get('kernel_type', 'quantum'),
                'Num_Qubits': config['n_components'],
                'Repetitions': config.get('reps', 'N/A'),
                'Entanglement': config.get('entanglement', 'N/A'),
                'C_Parameter': config.get('C', 1.0),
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
                'Successful_Folds': successful_folds,
                'Total_Folds': 5
            }
            
            all_results.append(result_row)
            
            print(f"Average Results: Acc={mean_results['accuracy']:.2f}±{std_results['accuracy']:.2f}%, "
                  f"F1={mean_results['f1_score']:.2f}±{std_results['f1_score']:.2f}%, "
                  f"Margin={mean_results['margin_rate']:.4f}±{std_results['margin_rate']:.4f}")
        else:
            print(f"Configuration failed: Only {successful_folds}/5 folds completed successfully")
    
    # Save results to CSV
    if all_results:
        df_results = pd.DataFrame(all_results)
        df_results = df_results.sort_values(['Mean_Accuracy'], ascending=False)
        df_results.to_csv(args.output_csv, index=False)
        
        print(f"\n{'='*80}")
        print("RESULTS SAVED TO CSV")
        print(f"{'='*80}")
        print(f"Results saved to: {args.output_csv}")
        print(f"Total configurations completed: {len(all_results)}")
        
        # Display top 10 results
        print(f"\nTop 10 Configurations by Accuracy:")
        top_results = df_results.head(10)
        for idx, row in top_results.iterrows():
            print(f"{row['Configuration']}: "
                  f"Acc={row['Mean_Accuracy']:.2f}±{row['Std_Accuracy']:.2f}%, "
                  f"F1={row['Mean_F1_Score']:.2f}±{row['Std_F1_Score']:.2f}%, "
                  f"Margin={row['Mean_Margin_Rate']:.4f}±{row['Std_Margin_Rate']:.4f}")
        
        # Summary by feature map type
        print(f"\nResults Summary by Feature Map Type:")
        feature_map_summary = df_results.groupby('Feature_Map').agg({
            'Mean_Accuracy': ['mean', 'std', 'max'],
            'Mean_F1_Score': ['mean', 'std', 'max'],
            'Mean_Margin_Rate': ['mean', 'std', 'max']
        }).round(4)
        print(feature_map_summary)
        
        # Summary by quantum dimensions
        print(f"\nResults Summary by Number of Qubits:")
        qubit_summary = df_results[df_results['Kernel_Type'] == 'quantum'].groupby('Num_Qubits').agg({
            'Mean_Accuracy': ['mean', 'std', 'max'],
            'Mean_F1_Score': ['mean', 'std', 'max'],
            'Mean_Margin_Rate': ['mean', 'std', 'max']
        }).round(4)
        print(qubit_summary)
        
    else:
        print("No results to save!")

if __name__ == "__main__":
    main()