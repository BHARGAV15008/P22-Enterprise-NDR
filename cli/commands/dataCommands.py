"""
Advanced CLI Commands - Data Operations
========================================
Commands for data loading, preprocessing, and validation.
"""

import typer
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn
from rich import print as rprint
from pathlib import Path
from typing import Optional
import sys

# Add parent to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from encryptedTrafficIDS.dataLoaders.loaderServices.loaderService import LoaderService
from encryptedTrafficIDS.preprocessing.preprocessingServices.preprocessingService import PreprocessingService
try:
    from encryptedTrafficIDS.utils.fileUtils import FileUtils
except ImportError:
    FileUtils = None

console = Console()
dataApp = typer.Typer(help="Data loading and preprocessing commands")


@dataApp.command("load")
def loadData(
    path: str = typer.Argument(..., help="Path to data file or directory"),
    data_type: Optional[str] = typer.Option(None, "--type", "-t", help="Data type: csv, arff, pcap, or auto-detect"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Output path for loaded data"),
    show_stats: bool = typer.Option(True, "--stats/--no-stats", help="Show data statistics"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output")
):
    """
    Load data from various file formats.
    
    Supports: CSV, ARFF, PCAP files with automatic format detection.
    
    Examples:
        python main.py data load data/raw/csv/traffic.csv
        python main.py data load pcap/capture.pcap --type pcap
        python main.py data load data/ --type auto
    """
    console.print("\n[bold cyan]📥 Data Loading[/bold cyan]\n")
    
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task(f"Loading data from {path}...", total=None)
            
            # Initialize loader service
            loaderService = LoaderService()
            
            # Load data
            result = loaderService.load(
                source=path,
                loaderType=data_type
            )
            
            progress.update(task, completed=True)
        
        if result.success:
            console.print(f"[green]✓[/green] Data loaded successfully!")
            console.print(f"   Shape: [cyan]{result.data.shape}[/cyan]")
            console.print(f"   Format: [cyan]{result.metadata.get('format', 'unknown')}[/cyan]")
            
            if show_stats:
                _displayDataStats(result.data)
            
            # Save if output specified
            if output:
                FileUtils.saveDataFrame(result.data, output)
                console.print(f"[green]✓[/green] Saved to: {output}")
            
        else:
            console.print(f"[red]✗[/red] Loading failed: {result.message}")
            if result.errors:
                for error in result.errors:
                    console.print(f"   [red]•[/red] {error}")
            raise typer.Exit(code=1)
            
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        if verbose:
            console.print_exception()
        raise typer.Exit(code=1)


@dataApp.command("preprocess")
def preprocessData(
    input_path: str = typer.Argument(..., help="Input data file"),
    output: str = typer.Option("data/processed/preprocessed.csv", "--output", "-o", help="Output file path"),
    clean: bool = typer.Option(True, "--clean/--no-clean", help="Clean data (handle missing, outliers)"),
    encode: bool = typer.Option(True, "--encode/--no-encode", help="Encode categorical features"),
    scale: bool = typer.Option(True, "--scale/--no-scale", help="Scale numerical features"),
    balance: bool = typer.Option(False, "--balance", "-b", help="Balance classes with SMOTE"),
    config: Optional[str] = typer.Option(None, "--config", "-c", help="Configuration file path"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Verbose output")
):
    """
    Preprocess data with cleaning, encoding, scaling, and balancing.
    
    Examples:
        python main.py data preprocess input.csv --output cleaned.csv
        python main.py data preprocess data.csv --balance --scale
        python main.py data preprocess data.csv --config configs/preprocessing.yaml
    """
    console.print("\n[bold cyan]🔄 Data Preprocessing[/bold cyan]\n")
    
    try:
        # Load data
        with console.status(f"Loading data from {input_path}..."):
            loaderService = LoaderService()
            loadResult = loaderService.load(input_path)
            
            if not loadResult.success:
                console.print(f"[red]✗[/red] Failed to load data: {loadResult.message}")
                raise typer.Exit(code=1)
            
            data = loadResult.data
            console.print(f"[green]✓[/green] Loaded data: {data.shape}")
        
        # Preprocess
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            console=console
        ) as progress:
            
            task = progress.add_task("Preprocessing data...", total=None)
            
            preprocessingService = PreprocessingService()
            result = preprocessingService.preprocess(data)
            
            progress.update(task, completed=True)
        
        if result.success:
            console.print(f"[green]✓[/green] Preprocessing completed!")
            console.print(f"   Original shape: [cyan]{result.originalShape}[/cyan]")
            console.print(f"   Processed shape: [cyan]{result.processedShape}[/cyan]")
            console.print(f"   Steps applied: [cyan]{', '.join(result.stepsApplied)}[/cyan]")
            
            # Save preprocessed data
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            result.data.to_csv(output, index=False)
            console.print(f"[green]✓[/green] Saved to: {output}")
            
        else:
            console.print(f"[red]✗[/red] Preprocessing failed")
            if result.errors:
                for error in result.errors:
                    console.print(f"   [red]•[/red] {error}")
            raise typer.Exit(code=1)
            
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        if verbose:
            console.print_exception()
        raise typer.Exit(code=1)


@dataApp.command("validate")
def validateData(
    path: str = typer.Argument(..., help="Path to data file"),
    schema: Optional[str] = typer.Option(None, "--schema", "-s", help="Schema file for validation"),
    show_details: bool = typer.Option(True, "--details/--no-details", help="Show detailed validation results")
):
    """
    Validate data quality and schema.
    
    Examples:
        python main.py data validate data.csv
        python main.py data validate data.csv --schema schema.json
    """
    console.print("\n[bold cyan]✓ Data Validation[/bold cyan]\n")
    
    try:
        # Load data
        with console.status(f"Loading data from {path}..."):
            loaderService = LoaderService()
            result = loaderService.load(path)
            
            if not result.success:
                console.print(f"[red]✗[/red] Failed to load data")
                raise typer.Exit(code=1)
            
            data = result.data
        
        # Validate
        from encryptedTrafficIDS.preprocessing.validators import DataValidator
        validator = DataValidator()
        validationResult = validator.validate(data)
        
        # Display results
        if validationResult.isValid:
            console.print("[green]✓[/green] Data validation passed!")
        else:
            console.print("[yellow]⚠[/yellow] Data validation found issues:")
            
            for issue in validationResult.issues:
                console.print(f"   [yellow]•[/yellow] {issue}")
        
        if show_details:
            _displayValidationDetails(validationResult)
            
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        raise typer.Exit(code=1)


@dataApp.command("info")
def dataInfo(
    path: str = typer.Argument(..., help="Path to data file"),
    show_samples: int = typer.Option(5, "--samples", "-n", help="Number of sample rows to show")
):
    """
    Display detailed information about a dataset.
    
    Examples:
        python main.py data info data.csv
        python main.py data info data.csv --samples 10
    """
    console.print("\n[bold cyan]ℹ️  Dataset Information[/bold cyan]\n")
    
    try:
        # Load data
        with console.status(f"Loading data from {path}..."):
            loaderService = LoaderService()
            result = loaderService.load(path)
            
            if not result.success:
                console.print(f"[red]✗[/red] Failed to load data")
                raise typer.Exit(code=1)
            
            data = result.data
        
        # Display info
        console.print(Panel.fit(
            f"[cyan]Shape:[/cyan] {data.shape}\n"
            f"[cyan]Columns:[/cyan] {len(data.columns)}\n"
            f"[cyan]Rows:[/cyan] {len(data)}\n"
            f"[cyan]Memory:[/cyan] {data.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB",
            title="📊 Basic Info"
        ))
        
        # Column info table
        table = Table(title="Column Information")
        table.add_column("Column", style="cyan")
        table.add_column("Type", style="magenta")
        table.add_column("Non-Null", style="green")
        table.add_column("Unique", style="yellow")
        
        for col in data.columns:
            table.add_row(
                col,
                str(data[col].dtype),
                str(data[col].count()),
                str(data[col].nunique())
            )
        
        console.print(table)
        
        # Sample data
        if show_samples > 0:
            console.print(f"\n[bold]Sample Data (first {show_samples} rows):[/bold]")
            console.print(data.head(show_samples).to_string())
        
    except Exception as e:
        console.print(f"[red]Error:[/red] {str(e)}")
        raise typer.Exit(code=1)


def _displayDataStats(data):
    """Display data statistics."""
    console.print("\n[bold]📊 Data Statistics:[/bold]")
    
    # Numerical stats
    numericCols = data.select_dtypes(include=['number']).columns
    if len(numericCols) > 0:
        table = Table(title="Numerical Features")
        table.add_column("Feature", style="cyan")
        table.add_column("Mean", style="green")
        table.add_column("Std", style="yellow")
        table.add_column("Min", style="magenta")
        table.add_column("Max", style="magenta")
        
        for col in numericCols[:10]:  # Limit to first 10
            stats = data[col].describe()
            table.add_row(
                col,
                f"{stats['mean']:.2f}",
                f"{stats['std']:.2f}",
                f"{stats['min']:.2f}",
                f"{stats['max']:.2f}"
            )
        
        console.print(table)
    
    # Categorical stats
    categoricalCols = data.select_dtypes(include=['object', 'category']).columns
    if len(categoricalCols) > 0:
        console.print("\n[bold]Categorical Features:[/bold]")
        for col in categoricalCols[:5]:  # Limit to first 5
            console.print(f"  [cyan]{col}:[/cyan] {data[col].nunique()} unique values")


def _displayValidationDetails(validationResult):
    """Display detailed validation results."""
    console.print("\n[bold]Validation Details:[/bold]")
    
    table = Table()
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Details", style="yellow")
    
    for check, result in validationResult.checks.items():
        status = "[green]✓[/green]" if result['passed'] else "[red]✗[/red]"
        details = result.get('message', '')
        table.add_row(check, status, details)
    
    console.print(table)
