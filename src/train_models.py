import pandas as pd
import numpy as np
import logging
import os
import sys
from datetime import datetime

# Add the src directory to the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.data_loader import DataLoader
from data_processing.preprocessor import DataPreprocessor
from models.supervised_models import SupervisedModels
from models.unsupervised_models import UnsupervisedModels

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelTrainer:
    def __init__(self):
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.supervised_models = SupervisedModels()
        self.unsupervised_models = UnsupervisedModels()
        self.results = {}
    
    def train_all_models(self):
        """Train all models for both datasets"""
        logger.info("Starting comprehensive model training...")
        
        # Load datasets
        credit_card_data, nsl_kdd_data = self.data_loader.load_datasets()
        
        if credit_card_data is None or nsl_kdd_data is None:
            logger.error("Failed to load datasets")
            return
        
        # Train models for Credit Card Fraud Detection
        logger.info("=" * 60)
        logger.info("TRAINING CREDIT CARD FRAUD DETECTION MODELS")
        logger.info("=" * 60)
        
        credit_card_results = self._train_credit_card_models(credit_card_data)
        self.results['credit_card'] = credit_card_results
        
        # Train models for NSL-KDD
        logger.info("=" * 60)
        logger.info("TRAINING NSL-KDD CYBERSECURITY MODELS")
        logger.info("=" * 60)
        
        nsl_kdd_results = self._train_nsl_kdd_models(nsl_kdd_data)
        self.results['nsl_kdd'] = nsl_kdd_results
        
        # Generate comprehensive report
        self._generate_final_report()
        
        logger.info("Model training completed successfully!")
    
    def _train_credit_card_models(self, data):
        """Train models for credit card fraud detection"""
        logger.info("Preprocessing credit card data...")
        
        # Preprocess data
        processed_data = self.preprocessor.preprocess_credit_card_data(data)
        
        X_train = processed_data['X_train']
        X_test = processed_data['X_test']
        y_train = processed_data['y_train']
        y_test = processed_data['y_test']
        
        logger.info(f"Training set shape: {X_train.shape}")
        logger.info(f"Test set shape: {X_test.shape}")
        logger.info(f"Training fraud cases: {y_train.sum()} ({y_train.mean():.4%})")
        logger.info(f"Test fraud cases: {y_test.sum()} ({y_test.mean():.4%})")
        
        # Train supervised models
        logger.info("Training supervised models...")
        supervised_results = self.supervised_models.train_all_models(
            X_train, y_train, X_test, y_test, "credit_card"
        )
        
        # Train unsupervised models
        logger.info("Training unsupervised models...")
        unsupervised_results = self.unsupervised_models.train_all_unsupervised_models(
            X_train, y_train, X_test, y_test, "credit_card"
        )
        
        # Save performance reports
        supervised_report = self.supervised_models.save_performance_report("credit_card")
        unsupervised_report = self.unsupervised_models.get_unsupervised_model_comparison("credit_card")
        
        return {
            'supervised': supervised_results,
            'unsupervised': unsupervised_results,
            'supervised_report': supervised_report,
            'unsupervised_report': unsupervised_report,
            'processed_data': processed_data
        }
    
    def _train_nsl_kdd_models(self, data):
        """Train models for NSL-KDD cybersecurity data"""
        logger.info("Preprocessing NSL-KDD data...")
        
        # Preprocess data
        processed_data = self.preprocessor.preprocess_nsl_kdd_data(data)
        
        X_train = processed_data['X_train']
        X_test = processed_data['X_test']
        y_train = processed_data['y_train']
        y_test = processed_data['y_test']
        
        logger.info(f"Training set shape: {X_train.shape}")
        logger.info(f"Test set shape: {X_test.shape}")
        logger.info(f"Training attack cases: {y_train.sum()} ({y_train.mean():.4%})")
        logger.info(f"Test attack cases: {y_test.sum()} ({y_test.mean():.4%})")
        
        # Train supervised models
        logger.info("Training supervised models...")
        supervised_results = self.supervised_models.train_all_models(
            X_train, y_train, X_test, y_test, "nsl_kdd"
        )
        
        # Train unsupervised models
        logger.info("Training unsupervised models...")
        unsupervised_results = self.unsupervised_models.train_all_unsupervised_models(
            X_train, y_train, X_test, y_test, "nsl_kdd"
        )
        
        # Save performance reports
        supervised_report = self.supervised_models.save_performance_report("nsl_kdd")
        unsupervised_report = self.unsupervised_models.get_unsupervised_model_comparison("nsl_kdd")
        
        return {
            'supervised': supervised_results,
            'unsupervised': unsupervised_results,
            'supervised_report': supervised_report,
            'unsupervised_report': unsupervised_report,
            'processed_data': processed_data
        }
    
    def _generate_final_report(self):
        """Generate a comprehensive final report"""
        logger.info("Generating final report...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = f"../models/final_report_{timestamp}.txt"
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("AI-BASED CYBER ATTACK & FRAUD DETECTION SYSTEM\n")
            f.write("COMPREHENSIVE MODEL TRAINING REPORT\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            # Credit Card Results
            f.write("CREDIT CARD FRAUD DETECTION RESULTS\n")
            f.write("-" * 50 + "\n")
            
            if 'credit_card' in self.results:
                cc_results = self.results['credit_card']
                
                f.write("\nSUPERVISED MODELS:\n")
                if 'supervised_report' in cc_results:
                    f.write(cc_results['supervised_report'].to_string())
                
                f.write("\n\nUNSUPERVISED MODELS:\n")
                if 'unsupervised_report' in cc_results:
                    f.write(cc_results['unsupervised_report'].to_string())
                
                # Best models
                best_cc_supervised = self.supervised_models.get_best_model("credit_card", "auc")
                best_cc_unsupervised = self._get_best_unsupervised_model("credit_card")
                
                f.write(f"\n\nBEST SUPERVISED MODEL: {best_cc_supervised[1]['model_name'] if best_cc_supervised[1] else 'N/A'}")
                f.write(f"\n  AUC: {best_cc_supervised[1]['auc']:.4f}" if best_cc_supervised[1] else "")
                f.write(f"\n  F1-Score: {best_cc_supervised[1]['f1_score']:.4f}" if best_cc_supervised[1] else "")
                
                f.write(f"\n\nBEST UNSUPERVISED MODEL: {best_cc_unsupervised['model_name'] if best_cc_unsupervised else 'N/A'}")
                f.write(f"\n  AUC: {best_cc_unsupervised['auc']:.4f}" if best_cc_unsupervised else "")
                f.write(f"\n  F1-Score: {best_cc_unsupervised['f1_score']:.4f}" if best_cc_unsupervised else "")
            
            # NSL-KDD Results
            f.write("\n\n" + "=" * 50 + "\n")
            f.write("NSL-KDD CYBERSECURITY RESULTS\n")
            f.write("-" * 50 + "\n")
            
            if 'nsl_kdd' in self.results:
                nsl_results = self.results['nsl_kdd']
                
                f.write("\nSUPERVISED MODELS:\n")
                if 'supervised_report' in nsl_results:
                    f.write(nsl_results['supervised_report'].to_string())
                
                f.write("\n\nUNSUPERVISED MODELS:\n")
                if 'unsupervised_report' in nsl_results:
                    f.write(nsl_results['unsupervised_report'].to_string())
                
                # Best models
                best_nsl_supervised = self.supervised_models.get_best_model("nsl_kdd", "auc")
                best_nsl_unsupervised = self._get_best_unsupervised_model("nsl_kdd")
                
                f.write(f"\n\nBEST SUPERVISED MODEL: {best_nsl_supervised[1]['model_name'] if best_nsl_supervised[1] else 'N/A'}")
                f.write(f"\n  AUC: {best_nsl_supervised[1]['auc']:.4f}" if best_nsl_supervised[1] else "")
                f.write(f"\n  F1-Score: {best_nsl_supervised[1]['f1_score']:.4f}" if best_nsl_supervised[1] else "")
                
                f.write(f"\n\nBEST UNSUPERVISED MODEL: {best_nsl_unsupervised['model_name'] if best_nsl_unsupervised else 'N/A'}")
                f.write(f"\n  AUC: {best_nsl_unsupervised['auc']:.4f}" if best_nsl_unsupervised else "")
                f.write(f"\n  F1-Score: {best_nsl_unsupervised['f1_score']:.4f}" if best_nsl_unsupervised else "")
            
            f.write("\n\n" + "=" * 80 + "\n")
            f.write("TRAINING COMPLETED SUCCESSFULLY!\n")
            f.write("=" * 80 + "\n")
        
        logger.info(f"Final report saved to {report_path}")
    
    def _get_best_unsupervised_model(self, dataset_name):
        """Get the best performing unsupervised model"""
        dataset_models = {k: v for k, v in self.unsupervised_models.model_performance.items() 
                        if k.startswith(dataset_name)}
        
        if not dataset_models:
            return None
        
        best_model_key = max(dataset_models.keys(), key=lambda k: dataset_models[k]['auc'])
        return dataset_models[best_model_key]
    
    def get_results_summary(self):
        """Get a summary of all results"""
        summary = {}
        
        for dataset_name, dataset_results in self.results.items():
            summary[dataset_name] = {
                'best_supervised': None,
                'best_unsupervised': None,
                'total_models_trained': 0
            }
            
            # Get best supervised model
            best_supervised = self.supervised_models.get_best_model(dataset_name, "auc")
            if best_supervised[1]:
                summary[dataset_name]['best_supervised'] = {
                    'name': best_supervised[1]['model_name'],
                    'auc': best_supervised[1]['auc'],
                    'f1_score': best_supervised[1]['f1_score'],
                    'precision': best_supervised[1]['precision'],
                    'recall': best_supervised[1]['recall']
                }
            
            # Get best unsupervised model
            best_unsupervised = self._get_best_unsupervised_model(dataset_name)
            if best_unsupervised:
                summary[dataset_name]['best_unsupervised'] = {
                    'name': best_unsupervised['model_name'],
                    'auc': best_unsupervised['auc'],
                    'f1_score': best_unsupervised['f1_score'],
                    'precision': best_unsupervised['precision'],
                    'recall': best_unsupervised['recall']
                }
            
            # Count total models
            summary[dataset_name]['total_models_trained'] = (
                len(dataset_results.get('supervised', {})) + 
                len(dataset_results.get('unsupervised', {}))
            )
        
        return summary

if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_all_models()
    
    # Print summary
    summary = trainer.get_results_summary()
    print("\n" + "=" * 60)
    print("TRAINING SUMMARY")
    print("=" * 60)
    
    for dataset, results in summary.items():
        print(f"\n{dataset.upper()}:")
        print(f"  Total models trained: {results['total_models_trained']}")
        
        if results['best_supervised']:
            print(f"  Best supervised: {results['best_supervised']['name']} (AUC: {results['best_supervised']['auc']:.4f})")
        
        if results['best_unsupervised']:
            print(f"  Best unsupervised: {results['best_unsupervised']['name']} (AUC: {results['best_unsupervised']['auc']:.4f})")
    
    print("\n" + "=" * 60)
