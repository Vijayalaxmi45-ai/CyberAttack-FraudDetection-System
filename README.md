# 🛡️ AI-Based Cyber Attack & Fraud Detection System

A comprehensive machine learning system for detecting fraudulent financial transactions and cyber attacks through behavioral pattern analysis and anomaly detection.

## 🏗️ Project Structure

```
CyberAttackAndFraudDetectionSystem/
├── data/                   # Datasets (Credit Card Fraud, NSL-KDD)
├── models/                 # Trained ML models
├── src/                    # Core ML and backend code
│   ├── data_processing/    # Data preprocessing and feature engineering
│   ├── models/            # ML model implementations
│   ├── api/               # REST API endpoints
│   └── utils/             # Utility functions
├── frontend/              # Dashboard and visualization
├── logs/                  # System logs and alerts
├── tests/                 # Unit and integration tests
└── requirements.txt       # Python dependencies
```

## 🚀 Features

- **Multi-Dataset Support**: Credit Card Fraud Detection + NSL-KDD Cybersecurity
- **Supervised Learning**: Logistic Regression, Random Forest, XGBoost
- **Unsupervised Anomaly Detection**: Isolation Forest, Clustering
- **Real-time Detection**: Live transaction and network traffic monitoring
- **Interactive Dashboard**: Real-time visualizations and alerts
- **Comprehensive Evaluation**: Precision, Recall, F1-score metrics
- **Alert System**: Automated fraud/attack notifications

## 📊 Datasets

1. **Credit Card Fraud Detection**: Transaction data with amount, time, and fraud labels
2. **NSL-KDD**: Network traffic features with attack classifications

## 🛠️ Installation

```bash
pip install -r requirements.txt
```

## 🏃‍♂️ Usage

1. **Data Preparation**: Run data preprocessing scripts
2. **Model Training**: Train and evaluate ML models
3. **Start Backend**: Launch Flask API server
4. **Launch Dashboard**: Open web-based monitoring interface

## 📈 System Architecture

```
Data Input → Preprocessing → Feature Engineering → ML Models → Predictions → Dashboard/Alerts
```

## 🔧 ML Pipeline

- **Data Cleaning**: Handle missing values, normalize features
- **Feature Engineering**: Transaction frequency, spending patterns, network behavior
- **Class Imbalance**: Resampling and weighting techniques
- **Model Training**: Multiple algorithms with hyperparameter tuning
- **Evaluation**: Comprehensive metrics with focus on recall/precision
