#!/usr/bin/env python3
"""
P22 Encrypted Traffic IDS - Main Entry Point

Machine Learning-based Intrusion Detection System for Encrypted Network Traffic.

This is the primary entry point for the P22 IDS system, implementing the complete
workflow from the architecture diagrams:

Pipeline Phases:
1. Data Loading & Preprocessing (CSV/PCAP/ARFF)
2. Feature Engineering (Base + Novel: TLS Entropy, Temporal Invariant)
3. Time Series Conversion (Sliding window, sequences)
4. Model Training (Hybrid CNN-BiLSTM-Attention)
5. Ensemble Classification (RF, XGBoost, Gradient Boosting)
6. Adversarial Training (FGSM, PGD, C&W)
7. Evaluation (Metrics, KPIs)
8. Output Generation (Reports, Alerts)

KPI Targets:
- Accuracy ≥ 95%
- False Alarm Rate ≤ 2%
- Detection Rate ≥ 95%
- F1 Score ≥ 0.90
- Adversarial Robustness ≥ 90%

Usage:
    python main.py --help
    python main.py init
    python main.py run --data <file>
    python main.py train --data <file>
    python main.py predict <data_file> --model <model_path>
    python main.py adversarial --model <model_path> --data <file>
    python main.py evaluate --model <model_path> --test-data <file>
    python main.py status

Examples:
    # Initialize the system
    python main.py init
    
    # Run complete pipeline
    python main.py run --data data/traffic.csv --epochs 100
    
    # Train only
    python main.py train --data data/traffic.csv --model-type hybrid
    
    # Adversarial training
    python main.py adversarial --model outputs/model_best.pth --data data/traffic.csv --attack pgd

Author: P22 Research Team
Version: 1.0.0
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import CLI
from encryptedTrafficIDS.cli.cliInterface import cli


def main():
    """Main entry point."""
    cli(obj={})


if __name__ == '__main__':
    main()
