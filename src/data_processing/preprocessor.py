import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
import logging
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        self.feature_names = {}
    
    def preprocess_credit_card_data(self, df, test_size=0.2, random_state=42):
        """Preprocess credit card fraud detection dataset"""
        logger.info("Preprocessing credit card fraud dataset...")
        
        # Make a copy to avoid modifying original data
        data = df.copy()
        
        # Check for missing values
        missing_values = data.isnull().sum()
        if missing_values.sum() > 0:
            logger.warning(f"Missing values found: {missing_values[missing_values > 0].to_dict()}")
            # Fill missing values with median for numerical columns
            numerical_cols = data.select_dtypes(include=[np.number]).columns
            for col in numerical_cols:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].median(), inplace=True)
        
        # Feature engineering for credit card data
        data = self._engineer_credit_card_features(data)
        
        # Separate features and target
        X = data.drop('Class', axis=1)
        y = data['Class']
        
        # Store feature names
        self.feature_names['credit_card'] = X.columns.tolist()
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale numerical features
        numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        # StandardScaler for most features, MinMaxScaler for Amount
        scaler_standard = StandardScaler()
        scaler_minmax = MinMaxScaler()
        
        # Scale V1-V28 and Time with StandardScaler
        standard_features = [col for col in numerical_features if col.startswith('V') or col == 'Time']
        if standard_features:
            X_train[standard_features] = scaler_standard.fit_transform(X_train[standard_features])
            X_test[standard_features] = scaler_standard.transform(X_test[standard_features])
            self.scalers['credit_card_standard'] = scaler_standard
        
        # Scale Amount with MinMaxScaler
        if 'Amount' in numerical_features:
            X_train[['Amount']] = scaler_minmax.fit_transform(X_train[['Amount']])
            X_test[['Amount']] = scaler_minmax.transform(X_test[['Amount']])
            self.scalers['credit_card_amount'] = scaler_minmax
        
        # Handle class imbalance using SMOTE
        logger.info("Applying SMOTE to handle class imbalance...")
        smote = SMOTE(random_state=random_state)
        X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
        
        logger.info(f"Original training set shape: {X_train.shape}")
        logger.info(f"Resampled training set shape: {X_train_resampled.shape}")
        logger.info(f"Original fraud cases: {y_train.sum()}")
        logger.info(f"Resampled fraud cases: {y_train_resampled.sum()}")
        
        return {
            'X_train': X_train_resampled,
            'X_test': X_test,
            'y_train': y_train_resampled,
            'y_test': y_test,
            'X_train_original': X_train,
            'y_train_original': y_train
        }
    
    def preprocess_nsl_kdd_data(self, df, test_size=0.2, random_state=42):
        """Preprocess NSL-KDD cybersecurity dataset"""
        logger.info("Preprocessing NSL-KDD dataset...")
        
        # Make a copy to avoid modifying original data
        data = df.copy()
        
        # Check for missing values
        missing_values = data.isnull().sum()
        if missing_values.sum() > 0:
            logger.warning(f"Missing values found: {missing_values[missing_values > 0].to_dict()}")
            # Fill missing values
            numerical_cols = data.select_dtypes(include=[np.number]).columns
            categorical_cols = data.select_dtypes(include=['object']).columns
            
            for col in numerical_cols:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].median(), inplace=True)
            
            for col in categorical_cols:
                if data[col].isnull().sum() > 0:
                    data[col].fillna(data[col].mode()[0], inplace=True)
        
        # Encode categorical variables
        categorical_columns = ['protocol_type', 'service', 'flag']
        
        for col in categorical_columns:
            if col in data.columns:
                le = LabelEncoder()
                data[col] = le.fit_transform(data[col])
                self.encoders[f'nsl_kdd_{col}'] = le
        
        # Feature engineering for network data
        data = self._engineer_network_features(data)
        
        # Separate features and target
        X = data.drop(['Class', 'attack_type'], axis=1)
        y = data['Class']
        
        # Store feature names
        self.feature_names['nsl_kdd'] = X.columns.tolist()
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale numerical features
        numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        scaler = StandardScaler()
        X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
        X_test[numerical_features] = scaler.transform(X_test[numerical_features])
        self.scalers['nsl_kdd'] = scaler
        
        # Handle class imbalance using a combination of SMOTE and Tomek links
        logger.info("Applying SMOTETomek to handle class imbalance...")
        smote_tomek = SMOTETomek(random_state=random_state)
        X_train_resampled, y_train_resampled = smote_tomek.fit_resample(X_train, y_train)
        
        logger.info(f"Original training set shape: {X_train.shape}")
        logger.info(f"Resampled training set shape: {X_train_resampled.shape}")
        logger.info(f"Original attack cases: {y_train.sum()}")
        logger.info(f"Resampled attack cases: {y_train_resampled.sum()}")
        
        return {
            'X_train': X_train_resampled,
            'X_test': X_test,
            'y_train': y_train_resampled,
            'y_test': y_test,
            'X_train_original': X_train,
            'y_train_original': y_train
        }
    
    def _engineer_credit_card_features(self, df):
        """Engineer additional features for credit card fraud detection"""
        logger.info("Engineering credit card features...")
        
        # Time-based features
        df['Hour'] = (df['Time'] / 3600) % 24
        df['Day'] = (df['Time'] / (3600 * 24)) % 7
        
        # Amount-based features
        df['Amount_log'] = np.log1p(df['Amount'])
        df['Amount_sqrt'] = np.sqrt(df['Amount'])
        
        # Interaction features
        df['Amount_hour_ratio'] = df['Amount'] / (df['Hour'] + 1)
        
        # V-features interactions (select a few important ones)
        if 'V1' in df.columns and 'V2' in df.columns:
            df['V1_V2_ratio'] = df['V1'] / (df['V2'].abs() + 1e-8)
        
        if 'V3' in df.columns and 'Amount' in df.columns:
            df['V3_Amount_interaction'] = df['V3'] * df['Amount']
        
        # Binning features
        df['Amount_bin'] = pd.cut(df['Amount'], bins=10, labels=False)
        df['Hour_bin'] = pd.cut(df['Hour'], bins=4, labels=False)
        
        return df
    
    def _engineer_network_features(self, df):
        """Engineer additional features for network intrusion detection"""
        logger.info("Engineering network features...")
        
        # Ratio features
        df['src_dst_bytes_ratio'] = df['src_bytes'] / (df['dst_bytes'] + 1)
        df['src_bytes_per_second'] = df['src_bytes'] / (df['duration'] + 1)
        df['dst_bytes_per_second'] = df['dst_bytes'] / (df['duration'] + 1)
        
        # Log transformations for skewed features
        df['src_bytes_log'] = np.log1p(df['src_bytes'])
        df['dst_bytes_log'] = np.log1p(df['dst_bytes'])
        df['duration_log'] = np.log1p(df['duration'])
        
        # Interaction features
        df['count_duration_ratio'] = df['count'] / (df['duration'] + 1)
        df['srv_count_duration_ratio'] = df['srv_count'] / (df['duration'] + 1)
        
        # Error rate combinations
        df['total_error_rate'] = df['serror_rate'] + df['rerror_rate']
        df['total_srv_error_rate'] = df['srv_serror_rate'] + df['srv_rerror_rate']
        
        # Host-based features
        df['dst_host_count_ratio'] = df['dst_host_count'] / (df['count'] + 1)
        df['dst_host_srv_count_ratio'] = df['dst_host_srv_count'] / (df['srv_count'] + 1)
        
        # Binary features for suspicious behavior
        df['high_src_bytes'] = (df['src_bytes'] > df['src_bytes'].quantile(0.95)).astype(int)
        df['high_duration'] = (df['duration'] > df['duration'].quantile(0.95)).astype(int)
        df['multiple_failures'] = (df['num_failed_logins'] > 1).astype(int)
        df['compromised_system'] = (df['num_compromised'] > 0).astype(int)
        
        return df
    
    def transform_new_data(self, data, dataset_type):
        """Transform new data using fitted scalers and encoders"""
        if dataset_type == 'credit_card':
            # Apply feature engineering
            data = self._engineer_credit_card_features(data)
            
            # Apply scaling
            if 'credit_card_standard' in self.scalers:
                standard_features = [col for col in data.columns if col.startswith('V') or col == 'Time']
                data[standard_features] = self.scalers['credit_card_standard'].transform(data[standard_features])
            
            if 'credit_card_amount' in self.scalers:
                data[['Amount']] = self.scalers['credit_card_amount'].transform(data[['Amount']])
            
        elif dataset_type == 'nsl_kdd':
            # Apply categorical encoding
            categorical_columns = ['protocol_type', 'service', 'flag']
            for col in categorical_columns:
                if col in data.columns and f'nsl_kdd_{col}' in self.encoders:
                    # Handle unseen categories
                    le = self.encoders[f'nsl_kdd_{col}']
                    data[col] = data[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                    data[col] = le.transform(data[col])
            
            # Apply feature engineering
            data = self._engineer_network_features(data)
            
            # Apply scaling
            if 'nsl_kdd' in self.scalers:
                numerical_features = data.select_dtypes(include=[np.number]).columns
                data[numerical_features] = self.scalers['nsl_kdd'].transform(data[numerical_features])
        
        return data
    
    def get_feature_importance_data(self, dataset_type):
        """Get feature names for importance analysis"""
        return self.feature_names.get(dataset_type, [])
