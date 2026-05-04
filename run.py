#!/usr/bin/env python3
"""
Main entry point for the AI-Based Cyber Attack & Fraud Detection System
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path

def install_dependencies():
    """Install required dependencies"""
    print("Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("Dependencies installed successfully!")

def train_models():
    """Train all models"""
    print("Training models...")
    from src.train_models import ModelTrainer
    trainer = ModelTrainer()
    trainer.train_all_models()
    print("Model training completed!")

def start_backend():
    """Start the Flask backend API"""
    print("Starting backend API...")
    os.chdir("src/api")
    subprocess.call([sys.executable, "app.py"])

def start_frontend():
    """Start the Dash frontend dashboard"""
    print("Starting frontend dashboard...")
    os.chdir("frontend")
    subprocess.call([sys.executable, "app.py"])

def main():
    parser = argparse.ArgumentParser(description="AI-Based Cyber Attack & Fraud Detection System")
    parser.add_argument("--install", action="store_true", help="Install dependencies")
    parser.add_argument("--train", action="store_true", help="Train all models")
    parser.add_argument("--backend", action="store_true", help="Start backend API server")
    parser.add_argument("--frontend", action="store_true", help="Start frontend dashboard")
    parser.add_argument("--full", action="store_true", help="Run complete pipeline (install, train, start services)")
    
    args = parser.parse_args()
    
    if args.full:
        install_dependencies()
        train_models()
        print("\nStarting complete system...")
        print("Backend API will start on http://localhost:5000")
        print("Frontend Dashboard will start on http://localhost:8050")
        print("\nPress Ctrl+C to stop the services")
        
        # Start backend in background
        import threading
        backend_thread = threading.Thread(target=start_backend, daemon=True)
        backend_thread.start()
        
        # Give backend time to start
        import time
        time.sleep(3)
        
        # Start frontend in main thread
        start_frontend()
    
    elif args.install:
        install_dependencies()
    
    elif args.train:
        train_models()
    
    elif args.backend:
        start_backend()
    
    elif args.frontend:
        start_frontend()
    
    else:
        print("AI-Based Cyber Attack & Fraud Detection System")
        print("=" * 50)
        print("Usage:")
        print("  python run.py --install     # Install dependencies")
        print("  python run.py --train       # Train models")
        print("  python run.py --backend     # Start backend API")
        print("  python run.py --frontend    # Start frontend dashboard")
        print("  python run.py --full        # Run complete system")
        print("\nQuick Start:")
        print("  python run.py --full")

if __name__ == "__main__":
    main()
