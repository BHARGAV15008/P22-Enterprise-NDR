#!/usr/bin/env python3
"""
Advanced CLI Interface for P22 Encrypted Traffic IDS
====================================================
Implements complete workflow from architecture diagrams.

Features:
- Interactive commands with rich output
- Complete pipeline orchestration
- Data loading and preprocessing
- Feature engineering (extraction, selection)
- Model training with tuning and CV
- Evaluation and visualization
- Inference (batch and real-time)
- Deployment management

Architecture: 01_master_workflow.mmd, 07_execution_sequence.mmd
"""

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint
import sys
from pathlib import Path
import logging
from typing import Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import command groups
from encryptedTrafficIDS.cli.commands.dataCommands import dataApp
from encryptedTrafficIDS.cli.commands.featureCommands import featuresApp
from encryptedTrafficIDS.cli.commands.trainCommands import trainApp
from encryptedTrafficIDS.cli.commands.ndrCommands import ndrApp
from encryptedTrafficIDS.cli.commands.benchmarkCommands import benchmarkApp

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('P22.CLI')

# Initialize CLI app
console = Console()
cli = typer.Typer(
    name="P22 Encrypted Traffic IDS",
    help="""
    🚀 Advanced ML-based Intrusion Detection System for Encrypted Network Traffic
    
    KPI Targets:
    • Accuracy ≥ 95%
    • False Alarm Rate ≤ 2%
    • Detection Rate ≥ 95%
    • F1 Score ≥ 0.90
    • Adversarial Robustness ≥ 90%
    
    Use --help on any command for more information.
    """,
    add_completion=False,
    rich_markup_mode="rich"
)

# Register command groups
cli.add_typer(dataApp, name="data", help="📥 Data loading and preprocessing")
cli.add_typer(featuresApp, name="features", help="🎯 Feature engineering operations")
cli.add_typer(trainApp, name="train", help="🧠 Model training and evaluation")
cli.add_typer(ndrApp, name="ndr", help="🛡️ Enterprise NDR (ETA, UEBA, Correlation, SOAR)")
cli.add_typer(benchmarkApp, name="benchmark", help="⚡ Enterprise-Scale Traffic & SLA Benchmarking")


@cli.command()
def init(
    output_dir: str = typer.Option("outputs", "--output", "-o", help="Output directory"),
    create_sample_config: bool = typer.Option(True, "--config/--no-config", help="Create sample config files")
):
    """
    Initialize the IDS system and create directory structure.
    
    Creates all necessary directories for the ML pipeline:
    - Data directories (raw, processed, interim)
    - Output directories (models, checkpoints, logs, reports)
    - Config directories (if enabled)
    
    Examples:
        python main.py init
        python main.py init --output custom_outputs
    """
    console.print("\n[bold cyan]🚀 Initializing P22 Encrypted Traffic IDS[/bold cyan]\n")
    
    # Define directory structure
    directories = {
        "Data": [
            "data/raw/csv",
            "data/raw/arff",
            "data/raw/pcap",
            "data/processed",
            "data/interim"
        ],
        "Outputs": [
            f"{output_dir}/models",
            f"{output_dir}/checkpoints",
            f"{output_dir}/logs",
            f"{output_dir}/predictions",
            f"{output_dir}/visualizations",
            f"{output_dir}/reports",
            f"{output_dir}/evaluation"
        ],
        "Model Registry": [
            "modelRegistry/bestModels",
            "modelRegistry/checkpoints",
            "modelRegistry/savedModels"
        ]
    }
    
    # Create directories
    for category, dirs in directories.items():
        console.print(f"[bold]{category}:[/bold]")
        for d in dirs:
            path = Path(d)
            path.mkdir(parents=True, exist_ok=True)
            console.print(f"  [green]✓[/green] {path}")
        console.print()
    
    # Create sample config if requested
    if create_sample_config:
        _createSampleConfigs()
    
    console.print("[bold green]✅ System initialized successfully![/bold green]")
    console.print(f"   Output directory: [cyan]{output_dir}[/cyan]\n")


@cli.command()
def pipeline(
    config: str = typer.Argument(..., help="Path to pipeline configuration file"),
    stage: Optional[str] = typer.Option(None, "--stage", "-s", help="Run specific stage: data, features, train, evaluate"),
    output_dir: str = typer.Option("outputs", "--output", "-o", help="Output directory"),
    verbose: bool = typer.Option(True, "--verbose/--quiet", "-v", help="Verbose output")
):
    """
    Run complete ML pipeline from configuration file.
    
    Executes the full workflow: Data → Preprocessing → Features → Training → Evaluation
    
    Examples:
        python main.py pipeline configs/pipeline_config.yaml
        python main.py pipeline configs/pipeline_config.yaml --stage train
    """
    console.print("\n[bold cyan]🚀 Running Complete ML Pipeline[/bold cyan]\n")
    console.print(f"Configuration: [cyan]{config}[/cyan]\n")
    
    try:
        # Load pipeline config
        import yaml
        with open(config, 'r') as f:
            pipelineConfig = yaml.safe_load(f)
        
        # Display pipeline stages
        table = Table(title="Pipeline Stages")
        table.add_column("Stage", style="cyan")
        table.add_column("Status", style="yellow")
        table.add_column("Description", style="green")
        
        stages = [
            ("1. Data Loading", "Pending", "Load and preprocess data"),
            ("2. Feature Engineering", "Pending", "Extract and select features"),
            ("3. Model Training", "Pending", "Train ML/DL model"),
            ("4. Evaluation", "Pending", "Evaluate performance"),
            ("5. Output Generation", "Pending", "Save models and reports")
        ]
        
        for stage_name, status, desc in stages:
            table.add_row(stage_name, status, desc)
        
        console.print(table)
        
        if not typer.confirm("\nProceed with pipeline execution?", default=True):
            console.print("[yellow]Pipeline cancelled[/yellow]")
            raise typer.Exit(0)
        
        # Execute pipeline
        from encryptedTrafficIDS.pipelines.trainingPipeline.trainingPipeline import (
            TrainingPipeline,
            TrainingPipelineConfig
        )
        
        # Build config from YAML
        trainingConfig = TrainingPipelineConfig(
            dataPath=pipelineConfig.get('data', {}).get('path'),
            modelType=pipelineConfig.get('model', {}).get('type', 'hybrid_cnn_bilstm_attention'),
            epochs=pipelineConfig.get('training', {}).get('epochs', 100),
            outputDir=output_dir,
            verbose=verbose
        )
        
        # Run pipeline
        pipeline = TrainingPipeline(trainingConfig)
        result = pipeline.run()
        
        if result.success:
            console.print("\n[bold green]✅ Pipeline completed successfully![/bold green]")
        else:
            console.print(f"\n[red]✗ Pipeline failed:[/red] {result.message}")
            raise typer.Exit(code=1)
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        if verbose:
            console.print_exception()
        raise typer.Exit(code=1)


@cli.command()
def status():
    """
    Display system status and available resources.
    
    Shows:
    - Available data files
    - Trained models
    - System resources (GPU, CPU, memory)
    - Recent training runs
    """
    console.print("\n[bold cyan]📊 System Status[/bold cyan]\n")
    
    # Check data availability
    dataTable = Table(title="Available Data")
    dataTable.add_column("Type", style="cyan")
    dataTable.add_column("Location", style="green")
    dataTable.add_column("Files", style="yellow")
    
    dataDirs = [
        ("CSV", "data/raw/csv"),
        ("ARFF", "data/raw/arff"),
        ("PCAP", "data/raw/pcap"),
        ("Processed", "data/processed")
    ]
    
    for dtype, location in dataDirs:
        path = Path(location)
        if path.exists():
            files = list(path.glob("*"))
            dataTable.add_row(dtype, location, str(len(files)))
        else:
            dataTable.add_row(dtype, location, "N/A")
    
    console.print(dataTable)
    console.print()
    
    # Check models
    modelsTable = Table(title="Trained Models")
    modelsTable.add_column("Model", style="cyan")
    modelsTable.add_column("Location", style="green")
    modelsTable.add_column("Size", style="yellow")
    
    modelsDir = Path("outputs/models")
    if modelsDir.exists():
        for model in modelsDir.glob("*.pth"):
            size = model.stat().st_size / (1024 * 1024)  # MB
            modelsTable.add_row(model.name, str(model), f"{size:.2f} MB")
    
    console.print(modelsTable)
    console.print()
    
    # System resources
    console.print("[bold]System Resources:[/bold]")
    try:
        import torch
        if torch.cuda.is_available():
            console.print(f"  [green]✓[/green] GPU: {torch.cuda.get_device_name(0)}")
            console.print(f"  [green]✓[/green] CUDA Version: {torch.version.cuda}")
        else:
            console.print(f"  [yellow]⚠[/yellow] GPU: Not available (using CPU)")
    except:
        console.print(f"  [yellow]⚠[/yellow] PyTorch not installed")
    
    import multiprocessing
    console.print(f"  [green]✓[/green] CPU Cores: {multiprocessing.cpu_count()}")
    
    console.print()


@cli.command()
def version():
    """Display version information."""
    console.print("\n[bold cyan]P22 Encrypted Traffic IDS[/bold cyan]")
    console.print("Version: [green]1.0.0[/green]")
    console.print("Architecture: [cyan]Hybrid CNN-BiLSTM-Attention + Ensemble[/cyan]")
    console.print("Author: [yellow]P22 Research Team[/yellow]\n")


def _createSampleConfigs():
    """Create sample configuration files."""
    configDir = Path("configs")
    
    samplePipelineConfig = """# P22 IDS - Pipeline Configuration
pipeline:
  name: "IDS Training Pipeline"
  
data:
  path: "data/raw/csv/traffic.csv"
  type: "csv"  # csv, arff, pcap, auto
  
preprocessing:
  clean: true
  encode: true
  scale: true
  balance: false
  
features:
  extract: true
  methods: ["statistical", "network", "temporal", "tls"]
  select: true
  selection_method: "mutual_info"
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
"""
    
    samplePath = configDir / "pipeline_sample.yaml"
    configDir.mkdir(exist_ok=True)
    
    with open(samplePath, 'w') as f:
        f.write(samplePipelineConfig)
    
    console.print(f"  [green]✓[/green] Created sample config: {samplePath}")


if __name__ == "__main__":
    cli()

