import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN, KMeans
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
import joblib
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UnsupervisedModels:
    def __init__(self, model_dir="../models"):
        self.model_dir = model_dir
        self.models = {}
        self.model_performance = {}
        
        # Create model directory if it doesn't exist
        import os
        os.makedirs(model_dir, exist_ok=True)
    
    def train_isolation_forest(self, X_train, y_train, X_test, y_test, dataset_name, contamination=0.1):
        """Train Isolation Forest for anomaly detection"""
        logger.info(f"Training Isolation Forest for {dataset_name}...")
        
        # Isolation Forest
        iso_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=100,
            max_samples='auto'
        )
        
        # Fit the model (only on training data)
        iso_forest.fit(X_train)
        
        # Predict anomalies (-1 for anomalies, 1 for inliers)
        y_pred_train = iso_forest.predict(X_train)
        y_pred_test = iso_forest.predict(X_test)
        
        # Convert to binary (1 for anomaly, 0 for normal)
        y_pred_train_binary = (y_pred_train == -1).astype(int)
        y_pred_test_binary = (y_pred_test == -1).astype(int)
        
        # Get anomaly scores
        anomaly_scores_train = iso_forest.decision_function(X_train)
        anomaly_scores_test = iso_forest.decision_function(X_test)
        
        # Evaluate
        performance = self._evaluate_unsupervised_model(
            y_test, y_pred_test_binary, anomaly_scores_test, "Isolation Forest"
        )
        
        # Save model and performance
        model_key = f"{dataset_name}_isolation_forest"
        self.models[model_key] = iso_forest
        self.model_performance[model_key] = performance
        
        # Save to disk
        joblib.dump(iso_forest, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"Isolation Forest trained for {dataset_name}. AUC: {performance.get('auc', 'N/A')}")
        
        return iso_forest, performance
    
    def train_dbscan(self, X_train, y_train, X_test, y_test, dataset_name, eps=0.5, min_samples=5):
        """Train DBSCAN clustering for anomaly detection"""
        logger.info(f"Training DBSCAN for {dataset_name}...")
        
        # DBSCAN
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        
        # Fit and predict
        y_pred_train = dbscan.fit_predict(X_train)
        y_pred_test = dbscan.fit_predict(X_test)
        
        # Convert to binary (1 for anomaly/noise, 0 for normal/cluster)
        y_pred_train_binary = (y_pred_train == -1).astype(int)
        y_pred_test_binary = (y_pred_test == -1).astype(int)
        
        # For DBSCAN, we'll use distance to nearest cluster as anomaly score
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_train)
        distances, indices = nbrs.kneighbors(X_test)
        anomaly_scores = distances[:, -1]  # Distance to kth neighbor
        
        # Evaluate
        performance = self._evaluate_unsupervised_model(
            y_test, y_pred_test_binary, -anomaly_scores, "DBSCAN"
        )
        
        # Save model and performance
        model_key = f"{dataset_name}_dbscan"
        self.models[model_key] = dbscan
        self.model_performance[model_key] = performance
        
        # Save to disk
        joblib.dump(dbscan, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"DBSCAN trained for {dataset_name}")
        
        return dbscan, performance
    
    def train_one_class_svm(self, X_train, y_train, X_test, y_test, dataset_name, nu=0.1):
        """Train One-Class SVM for anomaly detection"""
        logger.info(f"Training One-Class SVM for {dataset_name}...")
        
        # One-Class SVM
        oc_svm = OneClassSVM(kernel='rbf', nu=nu, gamma='scale')
        
        # Fit on normal data only (assuming majority are normal)
        normal_indices = y_train == 0
        X_train_normal = X_train[normal_indices]
        
        oc_svm.fit(X_train_normal)
        
        # Predict
        y_pred_train = oc_svm.predict(X_train)
        y_pred_test = oc_svm.predict(X_test)
        
        # Convert to binary (1 for anomaly, 0 for normal)
        y_pred_train_binary = (y_pred_train == -1).astype(int)
        y_pred_test_binary = (y_pred_test == -1).astype(int)
        
        # Get decision function scores
        anomaly_scores_train = oc_svm.decision_function(X_train)
        anomaly_scores_test = oc_svm.decision_function(X_test)
        
        # Evaluate
        performance = self._evaluate_unsupervised_model(
            y_test, y_pred_test_binary, anomaly_scores_test, "One-Class SVM"
        )
        
        # Save model and performance
        model_key = f"{dataset_name}_one_class_svm"
        self.models[model_key] = oc_svm
        self.model_performance[model_key] = performance
        
        # Save to disk
        joblib.dump(oc_svm, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"One-Class SVM trained for {dataset_name}")
        
        return oc_svm, performance
    
    def train_local_outlier_factor(self, X_train, y_train, X_test, y_test, dataset_name, contamination=0.1):
        """Train Local Outlier Factor for anomaly detection"""
        logger.info(f"Training Local Outlier Factor for {dataset_name}...")
        
        # Local Outlier Factor
        lof = LocalOutlierFactor(
            n_neighbors=20,
            contamination=contamination,
            novelty=True  # Use novelty=True for prediction on new data
        )
        
        # Fit on training data
        lof.fit(X_train)
        
        # Predict
        y_pred_train = lof.predict(X_train)
        y_pred_test = lof.predict(X_test)
        
        # Convert to binary (1 for anomaly, 0 for normal)
        y_pred_train_binary = (y_pred_train == -1).astype(int)
        y_pred_test_binary = (y_pred_test == -1).astype(int)
        
        # Get outlier scores (negative LOF scores)
        anomaly_scores_train = -lof.decision_function(X_train)
        anomaly_scores_test = -lof.decision_function(X_test)
        
        # Evaluate
        performance = self._evaluate_unsupervised_model(
            y_test, y_pred_test_binary, anomaly_scores_test, "Local Outlier Factor"
        )
        
        # Save model and performance
        model_key = f"{dataset_name}_lof"
        self.models[model_key] = lof
        self.model_performance[model_key] = performance
        
        # Save to disk
        joblib.dump(lof, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"Local Outlier Factor trained for {dataset_name}")
        
        return lof, performance
    
    def train_gaussian_mixture(self, X_train, y_train, X_test, y_test, dataset_name, n_components=5):
        """Train Gaussian Mixture Model for anomaly detection"""
        logger.info(f"Training Gaussian Mixture Model for {dataset_name}...")
        
        # Gaussian Mixture Model
        gmm = GaussianMixture(
            n_components=n_components,
            covariance_type='full',
            random_state=42
        )
        
        # Fit on training data
        gmm.fit(X_train)
        
        # Get log-likelihood scores
        log_likelihood_train = gmm.score_samples(X_train)
        log_likelihood_test = gmm.score_samples(X_test)
        
        # Set threshold based on training data (e.g., 5th percentile)
        threshold = np.percentile(log_likelihood_train, 5)
        
        # Predict anomalies (low log-likelihood = anomaly)
        y_pred_train_binary = (log_likelihood_train < threshold).astype(int)
        y_pred_test_binary = (log_likelihood_test < threshold).astype(int)
        
        # Use negative log-likelihood as anomaly scores
        anomaly_scores_train = -log_likelihood_train
        anomaly_scores_test = -log_likelihood_test
        
        # Evaluate
        performance = self._evaluate_unsupervised_model(
            y_test, y_pred_test_binary, anomaly_scores_test, "Gaussian Mixture Model"
        )
        
        # Save model and performance
        model_key = f"{dataset_name}_gmm"
        self.models[model_key] = gmm
        self.model_performance[model_key] = performance
        
        # Save threshold
        joblib.dump({'model': gmm, 'threshold': threshold}, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"Gaussian Mixture Model trained for {dataset_name}")
        
        return gmm, performance
    
    def train_all_unsupervised_models(self, X_train, y_train, X_test, y_test, dataset_name):
        """Train all unsupervised models for a dataset"""
        logger.info(f"Training all unsupervised models for {dataset_name}...")
        
        results = {}
        
        # Train Isolation Forest
        iso_model, iso_performance = self.train_isolation_forest(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['isolation_forest'] = {
            'model': iso_model,
            'performance': iso_performance
        }
        
        # Train DBSCAN
        dbscan_model, dbscan_performance = self.train_dbscan(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['dbscan'] = {
            'model': dbscan_model,
            'performance': dbscan_performance
        }
        
        # Train One-Class SVM
        svm_model, svm_performance = self.train_one_class_svm(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['one_class_svm'] = {
            'model': svm_model,
            'performance': svm_performance
        }
        
        # Train Local Outlier Factor
        lof_model, lof_performance = self.train_local_outlier_factor(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['local_outlier_factor'] = {
            'model': lof_model,
            'performance': lof_performance
        }
        
        # Train Gaussian Mixture Model
        gmm_model, gmm_performance = self.train_gaussian_mixture(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['gaussian_mixture'] = {
            'model': gmm_model,
            'performance': gmm_performance
        }
        
        return results
    
    def _evaluate_unsupervised_model(self, y_true, y_pred, anomaly_scores, model_name):
        """Evaluate unsupervised model performance"""
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        
        # AUC-ROC (if anomaly scores are available)
        try:
            auc_roc = roc_auc_score(y_true, anomaly_scores)
        except:
            auc_roc = 0.0
        
        # AUC-PR (Precision-Recall AUC)
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, anomaly_scores)
            auc_pr = auc(recall_curve, precision_curve)
        except:
            auc_pr = 0.0
        
        # Confusion Matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(y_true, y_pred)
        
        performance = {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc_roc,
            'auc_pr': auc_pr,
            'confusion_matrix': cm,
            'true_negatives': cm[0, 0],
            'false_positives': cm[0, 1],
            'false_negatives': cm[1, 0],
            'true_positives': cm[1, 1]
        }
        
        return performance
    
    def predict_anomaly(self, model_key, X):
        """Make anomaly predictions using a specific model"""
        if model_key in self.models:
            model = self.models[model_key]
        else:
            model_data = joblib.load(f"{self.model_dir}/{model_key}.pkl")
            if isinstance(model_data, dict) and 'model' in model_data:
                model = model_data['model']
                threshold = model_data.get('threshold')
            else:
                model = model_data
                threshold = None
        
        if model is None:
            return None, None
        
        # Make predictions based on model type
        if isinstance(model, IsolationForest):
            y_pred = model.predict(X)
            anomaly_scores = model.decision_function(X)
            y_pred_binary = (y_pred == -1).astype(int)
        
        elif isinstance(model, DBSCAN):
            y_pred = model.fit_predict(X)
            y_pred_binary = (y_pred == -1).astype(int)
            # For DBSCAN, compute distance to nearest neighbors as score
            from sklearn.neighbors import NearestNeighbors
            nbrs = NearestNeighbors(n_neighbors=5).fit(X)
            distances, _ = nbrs.kneighbors(X)
            anomaly_scores = distances[:, -1]
        
        elif isinstance(model, OneClassSVM):
            y_pred = model.predict(X)
            anomaly_scores = model.decision_function(X)
            y_pred_binary = (y_pred == -1).astype(int)
        
        elif isinstance(model, LocalOutlierFactor):
            y_pred = model.predict(X)
            anomaly_scores = -model.decision_function(X)
            y_pred_binary = (y_pred == -1).astype(int)
        
        elif isinstance(model, GaussianMixture):
            log_likelihood = model.score_samples(X)
            if threshold is not None:
                y_pred_binary = (log_likelihood < threshold).astype(int)
            else:
                # Use 5th percentile as default threshold
                threshold = np.percentile(log_likelihood, 5)
                y_pred_binary = (log_likelihood < threshold).astype(int)
            anomaly_scores = -log_likelihood
        
        else:
            return None, None
        
        return y_pred_binary, anomaly_scores
    
    def get_unsupervised_model_comparison(self, dataset_name):
        """Get comparison of all unsupervised models for a dataset"""
        dataset_models = {k: v for k, v in self.model_performance.items() if k.startswith(dataset_name)}
        
        comparison = []
        for model_key, performance in dataset_models.items():
            model_name = model_key.replace(f"{dataset_name}_", "")
            comparison.append({
                'model': model_name,
                'accuracy': performance['accuracy'],
                'precision': performance['precision'],
                'recall': performance['recall'],
                'f1_score': performance['f1_score'],
                'auc': performance['auc'],
                'auc_pr': performance['auc_pr']
            })
        
        return pd.DataFrame(comparison)
