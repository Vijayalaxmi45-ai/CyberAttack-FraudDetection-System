import pandas as pd
import numpy as np
import os
from urllib.request import urlretrieve
import zipfile
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    def __init__(self, data_dir="../data"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
    
    def download_credit_card_fraud_data(self):
        """Download Credit Card Fraud Detection dataset from Kaggle"""
        try:
            # For this demo, we'll create a synthetic dataset that mimics the credit card fraud data
            logger.info("Creating synthetic credit card fraud dataset...")
            
            np.random.seed(42)
            n_samples = 100000
            
            # Generate synthetic features
            data = {
                'Time': np.random.uniform(0, 172800, n_samples),  # 2 days in seconds
                'Amount': np.concatenate([
                    np.random.lognormal(3, 1.5, int(n_samples * 0.99)),  # Normal transactions
                    np.random.lognormal(5, 1.2, int(n_samples * 0.01))   # Fraud transactions
                ]),
            }
            
            # Generate V1-V28 features (PCA transformed features)
            for i in range(1, 29):
                data[f'V{i}'] = np.random.normal(0, 1, n_samples)
            
            # Create class labels (0: Normal, 1: Fraud)
            data['Class'] = np.concatenate([
                np.zeros(int(n_samples * 0.992)),  # Normal transactions
                np.ones(int(n_samples * 0.008))     # Fraud transactions (0.8%)
            ])
            
            df = pd.DataFrame(data)
            
            # Add some correlation between amount and fraud
            fraud_indices = df[df['Class'] == 1].index
            df.loc[fraud_indices, 'Amount'] *= np.random.uniform(2, 10, len(fraud_indices))
            
            # Save the dataset
            filepath = os.path.join(self.data_dir, 'creditcard_fraud.csv')
            df.to_csv(filepath, index=False)
            logger.info(f"Credit card fraud dataset saved to {filepath}")
            logger.info(f"Dataset shape: {df.shape}")
            logger.info(f"Fraud cases: {df['Class'].sum()} ({df['Class'].mean():.4%})")
            
            return df
            
        except Exception as e:
            logger.error(f"Error creating credit card fraud dataset: {e}")
            return None
    
    def download_nsl_kdd_data(self):
        """Download and prepare NSL-KDD dataset"""
        try:
            logger.info("Creating synthetic NSL-KDD dataset...")
            
            np.random.seed(42)
            n_samples = 50000
            
            # Protocol types
            protocols = ['tcp', 'udp', 'icmp']
            protocol_data = np.random.choice(protocols, n_samples, p=[0.8, 0.15, 0.05])
            
            # Services
            services = ['http', 'ftp', 'smtp', 'ssh', 'telnet', 'dns', 'other']
            service_data = np.random.choice(services, n_samples, p=[0.4, 0.1, 0.1, 0.1, 0.05, 0.15, 0.1])
            
            # Flag types
            flags = ['SF', 'REJ', 'RSTR', 'RSTO', 'S0', 'S1', 'S2', 'S3']
            flag_data = np.random.choice(flags, n_samples, p=[0.7, 0.1, 0.05, 0.05, 0.05, 0.025, 0.025, 0.0])
            
            # Basic features
            data = {
                'duration': np.concatenate([
                    np.random.exponential(100, int(n_samples * 0.9)),  # Normal connections
                    np.random.exponential(1000, int(n_samples * 0.1))  # Attack connections
                ]),
                'protocol_type': protocol_data,
                'service': service_data,
                'flag': flag_data,
                'src_bytes': np.concatenate([
                    np.random.lognormal(6, 2, int(n_samples * 0.9)),    # Normal
                    np.random.lognormal(9, 2, int(n_samples * 0.1))     # Attack
                ]),
                'dst_bytes': np.concatenate([
                    np.random.lognormal(5, 2, int(n_samples * 0.9)),    # Normal
                    np.random.lognormal(8, 2, int(n_samples * 0.1))     # Attack
                ]),
                'land': np.random.choice([0, 1], n_samples, p=[0.999, 0.001]),
                'wrong_fragment': np.random.choice([0, 1, 2, 3], n_samples, p=[0.95, 0.03, 0.015, 0.005]),
                'urgent': np.random.choice([0, 1, 2], n_samples, p=[0.98, 0.015, 0.005]),
                'hot': np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.7, 0.15, 0.08, 0.04, 0.02, 0.01]),
                'num_failed_logins': np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.9, 0.05, 0.03, 0.015, 0.003, 0.002]),
                'logged_in': np.random.choice([0, 1], n_samples, p=[0.3, 0.7]),
                'num_compromised': np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.85, 0.1, 0.03, 0.015, 0.003, 0.002]),
                'root_shell': np.random.choice([0, 1], n_samples, p=[0.99, 0.01]),
                'su_attempted': np.random.choice([0, 1, 2], n_samples, p=[0.98, 0.015, 0.005]),
                'num_root': np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.9, 0.07, 0.02, 0.007, 0.002, 0.001]),
                'num_file_creations': np.random.choice([0, 1, 2, 3], n_samples, p=[0.92, 0.05, 0.025, 0.005]),
                'num_shells': np.random.choice([0, 1, 2], n_samples, p=[0.99, 0.008, 0.002]),
                'num_access_files': np.random.choice([0, 1, 2, 3], n_samples, p=[0.9, 0.07, 0.025, 0.005]),
                'num_outbound_cmds': np.zeros(n_samples),  # Always 0 in NSL-KDD
                'is_host_login': np.random.choice([0, 1], n_samples, p=[0.999, 0.001]),
                'is_guest_login': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
                'count': np.random.poisson(50, n_samples),
                'srv_count': np.random.poisson(30, n_samples),
                'serror_rate': np.random.beta(2, 10, n_samples),
                'srv_serror_rate': np.random.beta(2, 10, n_samples),
                'rerror_rate': np.random.beta(1, 20, n_samples),
                'srv_rerror_rate': np.random.beta(1, 20, n_samples),
                'same_srv_rate': np.random.beta(10, 2, n_samples),
                'diff_srv_rate': np.random.beta(2, 10, n_samples),
                'srv_diff_host_rate': np.random.beta(1, 15, n_samples),
                'dst_host_count': np.random.poisson(100, n_samples),
                'dst_host_srv_count': np.random.poisson(50, n_samples),
                'dst_host_same_srv_rate': np.random.beta(8, 3, n_samples),
                'dst_host_diff_srv_rate': np.random.beta(2, 8, n_samples),
                'dst_host_same_src_port_rate': np.random.beta(5, 5, n_samples),
                'dst_host_srv_diff_host_rate': np.random.beta(1, 20, n_samples),
                'dst_host_serror_rate': np.random.beta(2, 10, n_samples),
                'dst_host_srv_serror_rate': np.random.beta(2, 10, n_samples),
                'dst_host_rerror_rate': np.random.beta(1, 20, n_samples),
                'dst_host_srv_rerror_rate': np.random.beta(1, 20, n_samples),
            }
            
            df = pd.DataFrame(data)
            
            # Create attack labels (0: Normal, 1: Attack)
            attack_types = ['normal', 'dos', 'probe', 'r2l', 'u2r']
            attack_labels = np.random.choice(attack_types, n_samples, p=[0.8, 0.12, 0.05, 0.02, 0.01])
            df['attack_type'] = attack_labels
            df['Class'] = (attack_labels != 'normal').astype(int)
            
            # Make attacks more extreme in some features
            attack_indices = df[df['Class'] == 1].index
            df.loc[attack_indices, 'duration'] *= np.random.uniform(2, 20, len(attack_indices))
            df.loc[attack_indices, 'src_bytes'] *= np.random.uniform(5, 50, len(attack_indices))
            df.loc[attack_indices, 'num_failed_logins'] = np.random.poisson(3, len(attack_indices))
            
            # Save the dataset
            filepath = os.path.join(self.data_dir, 'nsl_kdd.csv')
            df.to_csv(filepath, index=False)
            logger.info(f"NSL-KDD dataset saved to {filepath}")
            logger.info(f"Dataset shape: {df.shape}")
            logger.info(f"Attack cases: {df['Class'].sum()} ({df['Class'].mean():.4%})")
            logger.info(f"Attack distribution: {df['attack_type'].value_counts().to_dict()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error creating NSL-KDD dataset: {e}")
            return None
    
    def load_datasets(self):
        """Load both datasets"""
        credit_card_data = self.download_credit_card_fraud_data()
        nsl_kdd_data = self.download_nsl_kdd_data()
        
        return credit_card_data, nsl_kdd_data
