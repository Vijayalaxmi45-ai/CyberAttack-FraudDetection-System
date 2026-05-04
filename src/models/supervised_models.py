import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, precision_recall_curve, auc
import xgboost as xgb
import joblib
import logging
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, GridSearchCV
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SupervisedModels:
    def __init__(self, model_dir="../models"):
        self.model_dir = model_dir
        self.models = {}
        self.model_performance = {}
        
        # Create model directory if it doesn't exist
        import os
        os.makedirs(model_dir, exist_ok=True)
    
    def train_logistic_regression(self, X_train, y_train, X_test, y_test, dataset_name):
        """Train Logistic Regression model"""
        logger.info(f"Training Logistic Regression for {dataset_name}...")
        
        # Basic Logistic Regression
        lr = LogisticRegression(
            random_state=42,
            max_iter=1000,
            class_weight='balanced',
            solver='liblinear'
        )
        
        # Fit the model
        lr.fit(X_train, y_train)
        
        # Make predictions
        y_pred = lr.predict(X_test)
        y_pred_proba = lr.predict_proba(X_test)[:, 1]
        
        # Evaluate
        performance = self._evaluate_model(y_test, y_pred, y_pred_proba, "Logistic Regression")
        
        # Save model and performance
        model_key = f"{dataset_name}_logistic_regression"
        self.models[model_key] = lr
        self.model_performance[model_key] = performance
        
        # Save to disk
        joblib.dump(lr, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"Logistic Regression trained for {dataset_name}. AUC: {performance['auc']:.4f}")
        
        return lr, performance
    
    def train_random_forest(self, X_train, y_train, X_test, y_test, dataset_name):
        """Train Random Forest model"""
        logger.info(f"Training Random Forest for {dataset_name}...")
        
        # Random Forest with balanced class weights
        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2
        )
        
        # Fit the model
        rf.fit(X_train, y_train)
        
        # Make predictions
        y_pred = rf.predict(X_test)
        y_pred_proba = rf.predict_proba(X_test)[:, 1]
        
        # Evaluate
        performance = self._evaluate_model(y_test, y_pred, y_pred_proba, "Random Forest")
        
        # Get feature importance
        feature_importance = rf.feature_importances_
        
        # Save model and performance
        model_key = f"{dataset_name}_random_forest"
        self.models[model_key] = rf
        self.model_performance[model_key] = performance
        
        # Save to disk
        joblib.dump(rf, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"Random Forest trained for {dataset_name}. AUC: {performance['auc']:.4f}")
        
        return rf, performance, feature_importance
    
    def train_xgboost(self, X_train, y_train, X_test, y_test, dataset_name):
        """Train XGBoost model"""
        logger.info(f"Training XGBoost for {dataset_name}...")
        
        # XGBoost with scale_pos_weight for class imbalance
        # Calculate scale_pos_weight
        scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
        
        xgb_model = xgb.XGBClassifier(
            n_estimators=100,
            random_state=42,
            scale_pos_weight=scale_pos_weight,
            learning_rate=0.1,
            max_depth=6,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            eval_metric='auc'
        )
        
        # Fit the model
        xgb_model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = xgb_model.predict(X_test)
        y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
        
        # Evaluate
        performance = self._evaluate_model(y_test, y_pred, y_pred_proba, "XGBoost")
        
        # Get feature importance
        feature_importance = xgb_model.feature_importances_
        
        # Save model and performance
        model_key = f"{dataset_name}_xgboost"
        self.models[model_key] = xgb_model
        self.model_performance[model_key] = performance
        
        # Save to disk
        joblib.dump(xgb_model, f"{self.model_dir}/{model_key}.pkl")
        
        logger.info(f"XGBoost trained for {dataset_name}. AUC: {performance['auc']:.4f}")
        
        return xgb_model, performance, feature_importance
    
    def train_all_models(self, X_train, y_train, X_test, y_test, dataset_name):
        """Train all supervised models for a dataset"""
        logger.info(f"Training all supervised models for {dataset_name}...")
        
        results = {}
        
        # Train Logistic Regression
        lr_model, lr_performance = self.train_logistic_regression(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['logistic_regression'] = {
            'model': lr_model,
            'performance': lr_performance
        }
        
        # Train Random Forest
        rf_model, rf_performance, rf_importance = self.train_random_forest(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['random_forest'] = {
            'model': rf_model,
            'performance': rf_performance,
            'feature_importance': rf_importance
        }
        
        # Train XGBoost
        xgb_model, xgb_performance, xgb_importance = self.train_xgboost(
            X_train, y_train, X_test, y_test, dataset_name
        )
        results['xgboost'] = {
            'model': xgb_model,
            'performance': xgb_performance,
            'feature_importance': xgb_importance
        }
        
        return results
    
    def _evaluate_model(self, y_true, y_pred, y_pred_proba, model_name):
        """Evaluate model performance"""
        # Basic metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        # AUC-ROC
        try:
            auc_roc = roc_auc_score(y_true, y_pred_proba)
        except:
            auc_roc = 0.0
        
        # AUC-PR (Precision-Recall AUC)
        try:
            precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_pred_proba)
            auc_pr = auc(recall_curve, precision_curve)
        except:
            auc_pr = 0.0
        
        # Confusion Matrix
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
    
    def get_best_model(self, dataset_name, metric='auc'):
        """Get the best performing model for a dataset"""
        dataset_models = {k: v for k, v in self.model_performance.items() if k.startswith(dataset_name)}
        
        if not dataset_models:
            return None, None
        
        best_model_key = max(dataset_models.keys(), key=lambda k: dataset_models[k][metric])
        best_model = self.models[best_model_key]
        best_performance = self.model_performance[best_model_key]
        
        return best_model, best_performance
    
    def load_model(self, model_key):
        """Load a saved model"""
        try:
            model_path = f"{self.model_dir}/{model_key}.pkl"
            model = joblib.load(model_path)
            return model
        except Exception as e:
            logger.error(f"Error loading model {model_key}: {e}")
            return None
    
    def predict_with_model(self, model_key, X):
        """Make predictions using a specific model"""
        if model_key in self.models:
            model = self.models[model_key]
        else:
            model = self.load_model(model_key)
        
        if model is None:
            return None, None
        
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
        
        return y_pred, y_pred_proba
    
    def get_model_comparison(self, dataset_name):
        """Get comparison of all models for a dataset"""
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
    
    def save_performance_report(self, dataset_name):
        """Save performance report to CSV"""
        comparison_df = self.get_model_comparison(dataset_name)
        report_path = f"{self.model_dir}/{dataset_name}_performance_report.csv"
        comparison_df.to_csv(report_path, index=False)
        logger.info(f"Performance report saved to {report_path}")
        
        return comparison_df
