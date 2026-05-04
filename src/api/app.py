from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import logging
from datetime import datetime
import os
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_processing.preprocessor import DataPreprocessor
from models.supervised_models import SupervisedModels
from models.unsupervised_models import UnsupervisedModels

app = Flask(__name__)
CORS(app)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize components
preprocessor = DataPreprocessor()
supervised_models = SupervisedModels()
unsupervised_models = UnsupervisedModels()

# Global variables for loaded models
models_loaded = False

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'models_loaded': models_loaded
    })

@app.route('/predict/fraud', methods=['POST'])
def predict_fraud():
    """Predict credit card fraud"""
    try:
        data = request.get_json()
        
        if not data or 'transactions' not in data:
            return jsonify({'error': 'No transaction data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(data['transactions'])
        
        # Preprocess the data
        processed_data = preprocessor.transform_new_data(df, 'credit_card')
        
        # Get predictions from best model
        best_model, _ = supervised_models.get_best_model('credit_card')
        
        if best_model is None:
            return jsonify({'error': 'No trained model available'}), 500
        
        # Make predictions
        predictions = best_model.predict(processed_data)
        probabilities = best_model.predict_proba(processed_data)[:, 1]
        
        # Prepare results
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                'transaction_id': i,
                'prediction': int(pred),
                'fraud_probability': float(prob),
                'risk_level': 'High' if prob > 0.7 else 'Medium' if prob > 0.3 else 'Low',
                'timestamp': datetime.now().isoformat()
            })
        
        return jsonify({
            'predictions': results,
            'model_used': 'best_supervised_credit_card',
            'total_transactions': len(results),
            'fraud_detected': sum([r['prediction'] for r in results])
        })
        
    except Exception as e:
        logger.error(f"Error in fraud prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict/cyberattack', methods=['POST'])
def predict_cyberattack():
    """Predict cyber attacks"""
    try:
        data = request.get_json()
        
        if not data or 'network_data' not in data:
            return jsonify({'error': 'No network data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(data['network_data'])
        
        # Preprocess the data
        processed_data = preprocessor.transform_new_data(df, 'nsl_kdd')
        
        # Get predictions from best model
        best_model, _ = supervised_models.get_best_model('nsl_kdd')
        
        if best_model is None:
            return jsonify({'error': 'No trained model available'}), 500
        
        # Make predictions
        predictions = best_model.predict(processed_data)
        probabilities = best_model.predict_proba(processed_data)[:, 1]
        
        # Prepare results
        results = []
        for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
            results.append({
                'connection_id': i,
                'prediction': int(pred),
                'attack_probability': float(prob),
                'risk_level': 'High' if prob > 0.7 else 'Medium' if prob > 0.3 else 'Low',
                'timestamp': datetime.now().isoformat()
            })
        
        return jsonify({
            'predictions': results,
            'model_used': 'best_supervised_nsl_kdd',
            'total_connections': len(results),
            'attacks_detected': sum([r['prediction'] for r in results])
        })
        
    except Exception as e:
        logger.error(f"Error in cyber attack prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict/anomaly', methods=['POST'])
def predict_anomaly():
    """Predict anomalies using unsupervised models"""
    try:
        data = request.get_json()
        
        if not data or 'data' not in data or 'dataset_type' not in data:
            return jsonify({'error': 'Missing required fields'}), 400
        
        dataset_type = data['dataset_type']
        df = pd.DataFrame(data['data'])
        
        if dataset_type not in ['credit_card', 'nsl_kdd']:
            return jsonify({'error': 'Invalid dataset type'}), 400
        
        # Preprocess the data
        processed_data = preprocessor.transform_new_data(df, dataset_type)
        
        # Get anomaly predictions from best unsupervised model
        model_key = f"{dataset_type}_isolation_forest"
        predictions, scores = unsupervised_models.predict_anomaly(model_key, processed_data)
        
        if predictions is None:
            return jsonify({'error': 'No trained anomaly model available'}), 500
        
        # Prepare results
        results = []
        for i, (pred, score) in enumerate(zip(predictions, scores)):
            results.append({
                'data_id': i,
                'is_anomaly': int(pred),
                'anomaly_score': float(score),
                'risk_level': 'High' if score > np.percentile(scores, 90) else 'Medium' if score > np.percentile(scores, 75) else 'Low',
                'timestamp': datetime.now().isoformat()
            })
        
        return jsonify({
            'predictions': results,
            'model_used': model_key,
            'total_records': len(results),
            'anomalies_detected': sum([r['is_anomaly'] for r in results])
        })
        
    except Exception as e:
        logger.error(f"Error in anomaly prediction: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/models/performance', methods=['GET'])
def get_model_performance():
    """Get performance metrics for all models"""
    try:
        dataset_type = request.args.get('dataset', 'all')
        
        if dataset_type == 'all':
            supervised_cc = supervised_models.get_model_comparison('credit_card')
            supervised_nsl = supervised_models.get_model_comparison('nsl_kdd')
            unsupervised_cc = unsupervised_models.get_unsupervised_model_comparison('credit_card')
            unsupervised_nsl = unsupervised_models.get_unsupervised_model_comparison('nsl_kdd')
            
            return jsonify({
                'credit_card': {
                    'supervised': supervised_cc.to_dict('records') if not supervised_cc.empty else [],
                    'unsupervised': unsupervised_cc.to_dict('records') if not unsupervised_cc.empty else []
                },
                'nsl_kdd': {
                    'supervised': supervised_nsl.to_dict('records') if not supervised_nsl.empty else [],
                    'unsupervised': unsupervised_nsl.to_dict('records') if not unsupervised_nsl.empty else []
                }
            })
        else:
            if dataset_type not in ['credit_card', 'nsl_kdd']:
                return jsonify({'error': 'Invalid dataset type'}), 400
            
            supervised = supervised_models.get_model_comparison(dataset_type)
            unsupervised = unsupervised_models.get_unsupervised_model_comparison(dataset_type)
            
            return jsonify({
                'supervised': supervised.to_dict('records') if not supervised.empty else [],
                'unsupervised': unsupervised.to_dict('records') if not unsupervised.empty else []
            })
        
    except Exception as e:
        logger.error(f"Error getting model performance: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/stats/summary', methods=['GET'])
def get_stats_summary():
    """Get summary statistics"""
    try:
        # Load sample data for statistics
        credit_card_data = pd.read_csv('../data/creditcard_fraud.csv')
        nsl_kdd_data = pd.read_csv('../data/nsl_kdd.csv')
        
        stats = {
            'credit_card': {
                'total_transactions': len(credit_card_data),
                'fraud_cases': int(credit_card_data['Class'].sum()),
                'fraud_percentage': float(credit_card_data['Class'].mean() * 100),
                'avg_amount': float(credit_card_data['Amount'].mean()),
                'max_amount': float(credit_card_data['Amount'].max()),
                'min_amount': float(credit_card_data['Amount'].min())
            },
            'nsl_kdd': {
                'total_connections': len(nsl_kdd_data),
                'attack_cases': int(nsl_kdd_data['Class'].sum()),
                'attack_percentage': float(nsl_kdd_data['Class'].mean() * 100),
                'attack_types': nsl_kdd_data['attack_type'].value_counts().to_dict(),
                'protocol_distribution': nsl_kdd_data['protocol_type'].value_counts().to_dict()
            },
            'system': {
                'models_trained': len(supervised_models.models) + len(unsupervised_models.models),
                'api_uptime': 'N/A',
                'timestamp': datetime.now().isoformat()
            }
        }
        
        return jsonify(stats)
        
    except Exception as e:
        logger.error(f"Error getting stats summary: {str(e)}")
        return jsonify({'error': str(e)}), 500

def load_models():
    """Load pre-trained models"""
    global models_loaded
    
    try:
        # Try to load models from disk
        model_files = [
            'credit_card_logistic_regression',
            'credit_card_random_forest', 
            'credit_card_xgboost',
            'nsl_kdd_logistic_regression',
            'nsl_kdd_random_forest',
            'nsl_kdd_xgboost',
            'credit_card_isolation_forest',
            'nsl_kdd_isolation_forest'
        ]
        
        for model_file in model_files:
            try:
                model = supervised_models.load_model(model_file) if 'logistic' in model_file or 'random' in model_file or 'xgboost' in model_file else unsupervised_models.load_model(model_file)
                if model is not None:
                    if 'logistic' in model_file or 'random' in model_file or 'xgboost' in model_file:
                        supervised_models.models[model_file] = model
                    else:
                        unsupervised_models.models[model_file] = model
                    logger.info(f"Loaded model: {model_file}")
            except Exception as e:
                logger.warning(f"Could not load model {model_file}: {e}")
        
        models_loaded = True
        logger.info("Models loading completed")
        
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        models_loaded = False

if __name__ == '__main__':
    load_models()
    app.run(host='0.0.0.0', port=5000, debug=True)
