# 🚀 P22 Encrypted Traffic IDS - Quick Start Guide

## Overview

Advanced ML-based Intrusion Detection System for encrypted and unencrypted network traffic using:

- **Hybrid CNN-BiLSTM-Attention** architecture
- **Ensemble Methods** (Random Forest, XGBoost, LightGBM)
- **Novel Features** (TLS Entropy, Temporal Invariant, Hurst Exponent)
- **Interactive CLI** with typer and rich
- **Modular Architecture** for easy customization

## Installation

```bash
# Clone repository
cd "IDS for Encrypted Traffic with ML (Encrypted IDS)/encryptedTrafficIDS"

# Install dependencies
pip install -r requirements.txt

# Initialize system
python main.py init
```

## Quick Start Commands

### 1. Initialize System

```bash
python main.py init
```

Creates all necessary directories and sample configuration files.

### 2. Data Operations

**Load Data:**

```bash
# Auto-detect format
python main.py data load data/raw/csv/traffic.csv

# Specify format
python main.py data load data/raw/pcap/capture.pcap --type pcap

# Show statistics
python main.py data load data.csv --stats
```

**Preprocess Data:**

```bash
# Full preprocessing
python main.py data preprocess input.csv --output processed.csv

# Custom steps
python main.py data preprocess data.csv --clean --scale --balance
```

**Validate Data:**

```bash
python main.py data validate data.csv --details
```

**Data Info:**

```bash
python main.py data info data.csv --samples 10
```

### 3. Feature Engineering

**Extract Features:**

```bash
# Extract all features
python main.py features extract data.csv --methods all

# Specific methods
python main.py features extract data.csv --methods statistical,network,tls
```

**Select Features:**

```bash
# Mutual Information
python main.py features select features.csv --method mutual_info --k 100

# Random Forest Importance
python main.py features select features.csv --method rf --k 50

# Ensemble voting
python main.py features select features.csv --method ensemble --k 75
```

**Analyze Features:**

```bash
python main.py features analyze features.csv --top 20 --importance --correlation
```

**List Available Methods:**

```bash
python main.py features list-methods
```

### 4. Model Training

**Train Model:**

```bash
# Default (Hybrid CNN-BiLSTM-Attention)
python main.py train run data/training.csv --epochs 100

# Specific model
python main.py train run data.csv --model rf --epochs 50

# With hyperparameter tuning
python main.py train run data.csv --model hybrid_cnn_bilstm_attention --tune --trials 50

# With cross-validation
python main.py train run data.csv --cv --folds 5

# Full configuration
python main.py train run data.csv \
    --model hybrid_cnn_bilstm_attention \
    --epochs 100 \
    --batch-size 64 \
    --lr 0.001 \
    --device cuda \
    --tune \
    --tuning-method optuna \
    --trials 50 \
    --cv \
    --folds 5
```

**List Available Models:**

```bash
python main.py train list-models
```

**Evaluate Model:**

```bash
python main.py train evaluate model.pth test.csv --output results/

python main.py train evaluate model.pth test.csv --metrics accuracy,f1,roc_auc
```

**Run Predictions:**

```bash
# JSON output
python main.py train predict model.pth data.csv --output predictions.json

# CSV output
python main.py train predict model.pth data.csv --format csv

# Both formats
python main.py train predict model.pth data.csv --format both
```

### 5. Complete Pipeline

**Run Full Pipeline from Config:**

```bash
# Create sample config first
python main.py init --config

# Run pipeline
python main.py pipeline configs/pipeline_sample.yaml

# Run specific stage
python main.py pipeline config.yaml --stage train
```

### 6. System Status

**Check System Status:**

```bash
python main.py status
```

Shows:

- Available data files
- Trained models
- System resources (GPU, CPU)

**Version Info:**

```bash
python main.py version
```

## Pipeline Configuration Example

Create `configs/pipeline_config.yaml`:

```yaml
pipeline:
  name: "IDS Training Pipeline"

data:
  path: "data/raw/csv/Darknet.csv"
  type: "csv"

preprocessing:
  clean: true
  encode: true
  scale: true
  balance: false

features:
  extract: true
  methods: ["statistical", "network", "temporal", "tls"]
  select: true  selection_method: "mutual_info"
  max_features: 100

model:
  type: "hybrid_cnn_bilstm_attention"

training:
  epochs: 100
  batch_size: 64
  learning_rate: 0.001
  device: "auto"

  tuning:
    enabled: false
    method: "optuna"
    trials: 50

  cross_validation:
    enabled: true
    method: "stratified_kfold"
    folds: 5

evaluation:
  metrics: ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
  generate_plots: true
  generate_report: true

output:
  directory: "outputs"
  save_model: true
  save_checkpoints: true
```

Then run:

```bash
python main.py pipeline configs/pipeline_config.yaml
```

## Available Models

### Deep Learning Models

- `hybrid_cnn_bilstm_attention` - Hybrid CNN-BiLSTM-Attention (RECOMMENDED)
- `cnn` - 1D CNN for sequential data
- `lstm` - LSTM recurrent network
- `bilstm` - Bidirectional LSTM
- `gru` - GRU (faster than LSTM)
- `transformer` - Transformer encoder

### Traditional ML Models

- `rf` - Random Forest
- `xgboost` - XGBoost Gradient Boosting
- `lightgbm` - LightGBM Gradient Boosting
- `catboost` - CatBoost Gradient Boosting
- `svm` - Support Vector Machine

### Ensemble Models

- `voting` - Voting ensemble
- `stacking` - Stacking ensemble with meta-learner
- `bagging` - Bagging ensemble

## Feature Engineering Methods

### Extraction Methods

- **statistical**: Basic statistical features (mean, std, variance, etc.)
- **network**: Network-specific features (packet counts, bytes, flows)
- **temporal**: Temporal patterns and time-based features
- **tls**: TLS entropy and handshake features

### Selection Methods

- **mutual_info**: Mutual Information (Filter)
- **chi2**: Chi-square test (Filter)
- **rf**: Random Forest importance (Embedded)
- **lasso**: L1 regularization (Embedded)
- **rfe**: Recursive Feature Elimination (Wrapper)
- **boruta**: Boruta algorithm (Wrapper)
- **ensemble**: Ensemble voting (Hybrid)

## KPI Targets

- **Accuracy**: ≥ 95%
- **False Alarm Rate**: ≤ 2%
- **Detection Rate**: ≥ 95%
- **F1 Score**: ≥ 0.90
- **Adversarial Robustness**: ≥ 90%

## Directory Structure

```
encryptedTrafficIDS/
├── main.py                    # Main CLI entry point
├── cli/                       # CLI commands
│   ├── commands/
│   │   ├── dataCommands.py   # Data operations
│   │   ├── featureCommands.py# Feature engineering
│   │   └── trainCommands.py  # Training & evaluation
│   └── cliInterface.py       # CLI interface
├── pipelines/                 # Pipeline orchestrators
│   ├── trainingPipeline/
│   └── inferencePipeline/
├── dataLoaders/              # Data loading
├── preprocessing/            # Data preprocessing
├── features/                 # Feature engineering
├── models/                   # Model architectures
├── training/                 # Training logic
├── evaluation/               # Evaluation & metrics
├── configs/                  # Configuration files
├── data/                     # Data storage
│   ├── raw/
│   └── processed/
└── outputs/                  # Results
    ├── models/
    ├── checkpoints/
    ├── reports/
    └── visualizations/
```

## Example Workflow

### End-to-End Training

```bash
# 1. Initialize
python main.py init

# 2. Load and explore data
python main.py data info data/raw/csv/Darknet.csv

# 3. Preprocess data
python main.py data preprocess data/raw/csv/Darknet.csv \
    --output data/processed/darknet_clean.csv \
    --clean --encode --scale

# 4. Extract features
python main.py features extract data/processed/darknet_clean.csv \
    --methods all \
    --output data/processed/darknet_features.csv

# 5. Select features
python main.py features select data/processed/darknet_features.csv \
    --method ensemble \
    --k 100 \
    --output data/processed/darknet_selected.csv

# 6. Train model
python main.py train run data/processed/darknet_selected.csv \
    --model hybrid_cnn_bilstm_attention \
    --epochs 100 \
    --batch-size 64 \
    --cv --folds 5 \
    --output outputs/darknet_model

# 7. Evaluate
python main.py train evaluate \
    outputs/darknet_model/models/hybrid_cnn_bilstm_attention_best.pth \
    data/processed/darknet_selected.csv \
    --output outputs/darknet_evaluation

# 8. Run predictions
python main.py train predict \
    outputs/darknet_model/models/hybrid_cnn_bilstm_attention_best.pth \
    data/test.csv \
    --output outputs/predictions.json
```

### Using Pipeline Config

```bash
# 1. Create config
python main.py init --config

# 2. Edit configs/pipeline_sample.yaml (update paths, parameters)

# 3. Run complete pipeline
python main.py pipeline configs/pipeline_sample.yaml
```

## Getting Help

Use `--help` on any command:

```bash
python main.py --help
python main.py data --help
python main.py features extract --help
python main.py train run --help
```

## Troubleshooting

**GPU not detected:**

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU usage
python main.py train run data.csv --device cpu
```

**Out of memory:**

```bash
# Reduce batch size
python main.py train run data.csv --batch-size 32

# Use gradient accumulation (implement in training config)
```

**Slow training:**

```bash
# Check if using GPU
python main.py status

# Reduce model complexity
python main.py train run data.csv --model lstm  # Instead of hybrid
```

## Advanced Features

### Custom Feature Engineering

Edit `features/featureEngineering/` modules to add custom features.

### Custom Models

Add models in `models/architectures/` and register in `architectureService.py`.

### Custom Metrics

Add metrics in `evaluation/metrics/` and register in `evaluationService.py`.

## Support

For issues, refer to:

- Architecture diagrams in `docs/architectureDiagrams/`
- Documentation in `docs/`
- Configuration examples in `configs/`

---

**Happy IDS Building! 🚀**
