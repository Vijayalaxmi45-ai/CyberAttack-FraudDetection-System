import os
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from datetime import datetime

app = Flask(__name__)
CORS(app)

@app.route('/')
def serve_frontend():
    """Serve the frontend HTML file"""
    return send_from_directory('.', 'index.html')

@app.route('/api/')
def home():
    return jsonify({
        'message': '🛡️ AI-Based Cyber Attack & Fraud Detection System',
        'status': 'running',
        'version': '1.0.0',
        'endpoints': {
            '/': 'Frontend',
            '/api/': 'API Home',
            '/api/health': 'Health check',
            '/api/predict/fraud': 'Fraud prediction',
            '/api/predict/cyberattack': 'Cyber attack prediction',
            '/api/stats': 'System statistics'
        }
    })

@app.route('/api/health')
def health():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'service': 'Cyber Attack & Fraud Detection API'
    })

@app.route('/api/predict/fraud', methods=['POST'])
def predict_fraud():
    try:
        data = request.get_json()
        
        if not data or 'transactions' not in data:
            return jsonify({'error': 'No transaction data provided'}), 400
        
        # Simulate fraud detection logic
        transactions = data['transactions']
        results = []
        
        for i, tx in enumerate(transactions):
            amount = tx.get('amount', 0)
            time = tx.get('time', 0)
            
            # Simple rule-based fraud detection
            fraud_probability = 0.0
            
            # High amount transactions are suspicious
            if amount > 1000:
                fraud_probability += 0.3
            
            # Very high amount transactions are very suspicious
            if amount > 10000:
                fraud_probability += 0.4
            
            # Unusual timing (late night)
            hour = (time / 3600) % 24
            if hour < 6 or hour > 22:
                fraud_probability += 0.2
            
            # Random factor for simulation
            fraud_probability += np.random.uniform(0, 0.3)
            
            # Cap at 1.0
            fraud_probability = min(fraud_probability, 1.0)
            
            is_fraud = fraud_probability > 0.5
            
            risk_level = 'High' if fraud_probability > 0.7 else 'Medium' if fraud_probability > 0.3 else 'Low'
            
            results.append({
                'transaction_id': i,
                'prediction': int(is_fraud),
                'fraud_probability': round(fraud_probability, 4),
                'risk_level': risk_level,
                'timestamp': datetime.now().isoformat()
            })
        
        return jsonify({
            'predictions': results,
            'model_used': 'rule_based_fraud_detector',
            'total_transactions': len(results),
            'fraud_detected': sum([r['prediction'] for r in results]),
            'note': 'This is a demo version using rule-based logic for Vercel deployment'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict/cyberattack', methods=['POST'])
def predict_cyberattack():
    try:
        data = request.get_json()
        
        if not data or 'network_data' not in data:
            return jsonify({'error': 'No network data provided'}), 400
        
        # Simulate cyber attack detection
        connections = data['network_data']
        results = []
        
        for i, conn in enumerate(connections):
            duration = conn.get('duration', 0)
            src_bytes = conn.get('src_bytes', 0)
            dst_bytes = conn.get('dst_bytes', 0)
            protocol = conn.get('protocol_type', 'tcp')
            
            # Simple rule-based attack detection
            attack_probability = 0.0
            
            # Long connections are suspicious
            if duration > 1000:
                attack_probability += 0.2
            
            # High data transfer
            if src_bytes > 1000000 or dst_bytes > 1000000:
                attack_probability += 0.3
            
            # Certain protocols are more suspicious
            if protocol == 'icmp':
                attack_probability += 0.2
            elif protocol == 'udp':
                attack_probability += 0.1
            
            # Failed login attempts
            failed_logins = conn.get('num_failed_logins', 0)
            if failed_logins > 0:
                attack_probability += min(failed_logins * 0.1, 0.4)
            
            # Random factor for simulation
            attack_probability += np.random.uniform(0, 0.3)
            
            # Cap at 1.0
            attack_probability = min(attack_probability, 1.0)
            
            is_attack = attack_probability > 0.5
            
            risk_level = 'High' if attack_probability > 0.7 else 'Medium' if attack_probability > 0.3 else 'Low'
            
            results.append({
                'connection_id': i,
                'prediction': int(is_attack),
                'attack_probability': round(attack_probability, 4),
                'risk_level': risk_level,
                'timestamp': datetime.now().isoformat()
            })
        
        return jsonify({
            'predictions': results,
            'model_used': 'rule_based_attack_detector',
            'total_connections': len(results),
            'attacks_detected': sum([r['prediction'] for r in results]),
            'note': 'This is a demo version using rule-based logic for Vercel deployment'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats')
def get_stats():
    return jsonify({
        'system_info': {
            'name': 'AI-Based Cyber Attack & Fraud Detection System',
            'version': '1.0.0',
            'deployment': 'Vercel',
            'status': 'active'
        },
        'models': {
            'fraud_detection': 'Rule-based (Demo)',
            'cyber_attack_detection': 'Rule-based (Demo)',
            'note': 'Full ML models available in local deployment'
        },
        'statistics': {
            'total_predictions_made': 'N/A',
            'uptime': 'N/A',
            'last_updated': datetime.now().isoformat()
        }
    })

if __name__ == "__main__":
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
