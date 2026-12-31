"""
Advanced CLI Commands - Feature Engineering
===========================================
Commands for feature extraction, engineering, and selection.
"""

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
from rich import print as rprint
from pathlib import Path
from typing import Optional, List
import sys

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from encryptedTrafficIDS.dataLoaders.loaderServices.loaderService import LoaderService
from encryptedTrafficIDS.features.featureServices.featureEngineeringService import FeatureEngineeringService
from encryptedTrafficIDS.features.featureExtraction.extractionService.extractionService import ExtractionService
from encryptedTrafficIDS.features.featureSelection.selectionService.selectionService import SelectionService

console = Console()
featuresApp = typer.Typer(help="Feature engineering commands")


@featuresApp.command("extract")
def extractFeatures(
    input_path: str = typer.Argument(..., help="Input data file"),
    output: str = typer.Option("data/processed/features.csv", "--output", "-o", help="Output file path"),
    methods: str = typer.Option("all", "--methods", "-m", help="Extraction methods: statistical,network,temporal,tls (comma-separated)"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Configuration file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output")
):
    """
    Extract features from processed data.
    
    Available methods:
    - statistical: Basic statistical features (mean, std, var, etc.)
    - network: Network-specific features (packet counts, bytes, etc.)
    - temporal: Temporal patterns and time-based features
    - tls: TLS entropy and handshake features
    - all: Extract all available features
    
    Examples:
        python main.py features extract data.csv --methods statistical,network
        python main.py features extract data.csv --methods all
        python main.py features extract data.csv --config configs/feature_config.yaml
    """
    console.print("\n[bold cyan]🎯 Feature Extraction[/bold cyan]\n")
    
    try:
        # Load data
        with console.status(f"Loading data from {input_path}..."):
            loaderService = LoaderService()
            loadResult = loaderService.load(input_path)
            
            if not loadResult.success:
                console.print(f"[red]✗[/red] Failed to load data")
                raise typer.Exit(code=1)
            
            data = loadResult.data
            console.print(f"[green]✓[/green] Loaded data: {data.shape}")
        
        # Parse methods
        if methods.lower() == "all":
            extractionMethods = ["statistical", "network", "temporal", "tls"]
        else:
            extractionMethods = [m.strip() for m in methods.split(",")]
        
        console.print(f"Extraction methods: [cyan]{', '.join(extractionMethods)}[/cyan]")
        
        # Extract features
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task("Extracting features...", total=len(extractionMethods))
            
            featureService = FeatureEngineeringService()
            features = data.copy()
            
            for method in extractionMethods:
                if method == "statistical":
                    features = featureService.statisticalExtractor.extract(features)
                elif method == "network":
                    # Extract network features (implement based on your extractors)
                    pass
                elif method == "temporal":
                    features = featureService.temporalExtractor.extract(features)
                elif method == "tls":
                    features = featureService.tlsAnalyzer.extract(features)
                
                progress.update(task, advance=1)
        
        console.print(f"[green]✓[/green] Feature extraction completed!")
        console.print(f"   Original features: [cyan]{data.shape[1]}[/cyan]")
        console.print(f"   Total features: [cyan]{features.shape[1]}[/cyan]")
        console.print(f"   New features: [cyan]{features.shape[1] - data.shape[1]}[/cyan]")
        
        # Save features
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        features.to_csv(output, index=False)
        console.print(f"[green]✓[/green] Saved to: {output}")
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        if verbose:
            console.print_exception()
        raise typer.Exit(code=1)


@featuresApp.command("select")
def selectFeatures(
    input_path: str = typer.Argument(..., help="Input data file with features"),
    output: str = typer.Option("data/processed/selected_features.csv", "--output", "-o", help="Output file path"),
    method: str = typer.Option("mutual_info", "--method", "-m", help="Selection method: mutual_info, rf, chi2, lasso, boruta"),
    k_features: int = typer.Option(100, "--k", "-k", help="Number of features to select"),
    target: str = typer.Option("label", "--target", "-t", help="Target column name"),
    save_feature_list: bool = typer.Option(True, "--save-list/--no-save-list", help="Save selected feature names"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output")
):
    """
    Select most important features using various methods.
    
    Available methods:
    - mutual_info: Mutual Information
    - rf: Random Forest Importance
    - chi2: Chi-Square test
    - lasso: L1 Regularization
    - boruta: Boruta algorithm
    - ensemble: Ensemble voting of multiple methods
    
    Examples:
        python main.py features select features.csv --method mutual_info --k 100
        python main.py features select features.csv --method rf --k 50
        python main.py features select features.csv --method ensemble --k 75
    """
    console.print("\n[bold cyan]🎯 Feature Selection[/bold cyan]\n")
    
    try:
        # Load data
        with console.status(f"Loading data from {input_path}..."):
            loaderService = LoaderService()
            loadResult = loaderService.load(input_path)
            
            if not loadResult.success:
                console.print(f"[red]✗[/red] Failed to load data")
                raise typer.Exit(code=1)
            
            data = loadResult.data
            console.print(f"[green]✓[/green] Loaded data: {data.shape}")
        
        # Validate target column
        if target not in data.columns:
            console.print(f"[red]✗[/red] Target column '{target}' not found in data")
            raise typer.Exit(code=1)
        
        # Select features
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task(f"Selecting features using {method}...", total=None)
            
            selectionService = SelectionService()
            
            # Separate features and target
            X = data.drop(columns=[target])
            y = data[target]
            
            # Run selection based on method
            if method == "mutual_info":
                selectedFeatures = selectionService.selectMutualInfo(X, y, k=k_features)
            elif method == "rf":
                selectedFeatures = selectionService.selectRandomForest(X, y, k=k_features)
            elif method == "chi2":
                selectedFeatures = selectionService.selectChi2(X, y, k=k_features)
            elif method == "lasso":
                selectedFeatures = selectionService.selectLasso(X, y, k=k_features)
            elif method == "boruta":
                selectedFeatures = selectionService.selectBoruta(X, y, k=k_features)
            elif method == "ensemble":
                selectedFeatures = selectionService.selectEnsemble(X, y, k=k_features)
            else:
                console.print(f"[red]✗[/red] Unknown method: {method}")
                raise typer.Exit(code=1)
            
            progress.update(task, completed=True)
        
        console.print(f"[green]✓[/green] Feature selection completed!")
        console.print(f"   Original features: [cyan]{len(X.columns)}[/cyan]")
        console.print(f"   Selected features: [cyan]{len(selectedFeatures)}[/cyan]")
        console.print(f"   Reduction: [cyan]{(1 - len(selectedFeatures)/len(X.columns)) * 100:.1f}%[/cyan]")
        
        # Create output dataframe with selected features + target
        selectedData = data[selectedFeatures + [target]]
        
        # Save selected data
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        selectedData.to_csv(output, index=False)
        console.print(f"[green]✓[/green] Saved to: {output}")
        
        # Save feature list
        if save_feature_list:
            featureListPath = Path(output).parent / "selected_features.txt"
            with open(featureListPath, 'w') as f:
                for feat in selectedFeatures:
                    f.write(f"{feat}\n")
            console.print(f"[green]✓[/green] Feature list saved to: {featureListPath}")
        
        # Display top features
        console.print("\n[bold]Top 20 Selected Features:[/bold]")
        for i, feat in enumerate(selectedFeatures[:20], 1):
            console.print(f"  {i:2d}. [cyan]{feat}[/cyan]")
        
        if len(selectedFeatures) > 20:
            console.print(f"  ... and {len(selectedFeatures) - 20} more")
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        if verbose:
            console.print_exception()
        raise typer.Exit(code=1)


@featuresApp.command("analyze")
def analyzeFeatures(
    input_path: str = typer.Argument(..., help="Input data file with features"),
    target: str = typer.Option("label", "--target", "-t", help="Target column name"),
    show_importance: bool = typer.Option(True, "--importance/--no-importance", help="Show feature importance"),
    show_correlation: bool = typer.Option(True, "--correlation/--no-correlation", help="Show feature correlations"),
    top_k: int = typer.Option(20, "--top", "-k", help="Number of top features to show"),
    save_plots: bool = typer.Option(False, "--save-plots", "-s", help="Save visualization plots")
):
    """
    Analyze features importance and correlations.
    
    Examples:
        python main.py features analyze features.csv
        python main.py features analyze features.csv --top 30 --save-plots
    """
    console.print("\n[bold cyan]📊 Feature Analysis[/bold cyan]\n")
    
    try:
        # Load data
        with console.status(f"Loading data from {input_path}..."):
            loaderService = LoaderService()
            loadResult = loaderService.load(input_path)
            
            if not loadResult.success:
                console.print(f"[red]✗[/red] Failed to load data")
                raise typer.Exit(code=1)
            
            data = loadResult.data
            console.print(f"[green]✓[/green] Loaded data: {data.shape}")
        
        # Analyze importance
        if show_importance:
            from sklearn.ensemble import RandomForestClassifier
            
            console.print("\n[bold]Computing feature importance...[/bold]")
            
            X = data.drop(columns=[target])
            y = data[target]
            
            rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            rf.fit(X, y)
            
            importance = sorted(
                zip(X.columns, rf.feature_importances_),
                key=lambda x: x[1],
                reverse=True
            )
            
            # Display table
            table = Table(title=f"Top {top_k} Most Important Features")
            table.add_column("Rank", style="cyan")
            table.add_column("Feature", style="green")
            table.add_column("Importance", style="yellow")
            table.add_column("Bar", style="magenta")
            
            for i, (feat, imp) in enumerate(importance[:top_k], 1):
                bar = "█" * int(imp * 100)
                table.add_row(
                    str(i),
                    feat,
                    f"{imp:.4f}",
                    bar
                )
            
            console.print(table)
        
        # Analyze correlations
        if show_correlation:
            console.print("\n[bold]Analyzing correlations...[/bold]")
            
            numericCols = data.select_dtypes(include=['number']).columns
            if target in numericCols:
                correlations = data[numericCols].corr()[target].abs().sort_values(ascending=False)
                
                table = Table(title=f"Top {top_k} Correlations with Target")
                table.add_column("Rank", style="cyan")
                table.add_column("Feature", style="green")
                table.add_column("Correlation", style="yellow")
                
                for i, (feat, corr) in enumerate(list(correlations.items())[1:top_k+1], 1):
                    table.add_row(str(i), feat, f"{corr:.4f}")
                
                console.print(table)
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        raise typer.Exit(code=1)


@featuresApp.command("list-methods")
def listMethods():
    """
    List all available feature extraction and selection methods.
    """
    console.print("\n[bold cyan]🎯 Available Feature Engineering Methods[/bold cyan]\n")
    
    # Extraction methods
    extractionTable = Table(title="Feature Extraction Methods")
    extractionTable.add_column("Method", style="cyan")
    extractionTable.add_column("Description", style="green")
    
    extractionTable.add_row("statistical", "Basic statistical features (mean, std, variance, etc.)")
    extractionTable.add_row("network", "Network-specific features (packet counts, bytes, flows)")
    extractionTable.add_row("temporal", "Temporal patterns and time-based features")
    extractionTable.add_row("tls", "TLS entropy and handshake features")
    
    console.print(extractionTable)
    console.print()
    
    # Selection methods
    selectionTable = Table(title="Feature Selection Methods")
    selectionTable.add_column("Method", style="cyan")
    selectionTable.add_column("Type", style="magenta")
    selectionTable.add_column("Description", style="green")
    
    selectionTable.add_row("mutual_info", "Filter", "Mutual Information between features and target")
    selectionTable.add_row("chi2", "Filter", "Chi-square statistical test")
    selectionTable.add_row("rf", "Embedded", "Random Forest feature importance")
    selectionTable.add_row("lasso", "Embedded", "L1 regularization (Lasso)")
    selectionTable.add_row("rfe", "Wrapper", "Recursive Feature Elimination")
    selectionTable.add_row("boruta", "Wrapper", "Boruta algorithm (all-relevant)")
    selectionTable.add_row("ensemble", "Hybrid", "Ensemble voting of multiple methods")
    
    console.print(selectionTable)
