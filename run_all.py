import os
import subprocess
import glob
import json
import pandas as pd
import shlex
from pathlib import Path

def main():
    base_dir = Path(__file__).parent
    csv_dir = base_dir / "data" / "raw" / "csv"
    csv_files = list(csv_dir.rglob("*.csv"))
    
    results = []
    
    for csv_file in csv_files:
        rel_path = csv_file.relative_to(csv_dir)
        filename = str(rel_path)
        print(f"\n========================================================")
        print(f"Running pipeline on {filename}...")
        print(f"========================================================\n")
        
        # We specify output dir unique to this dataset using the relative path
        dataset_name = str(rel_path.with_suffix('')).replace(os.sep, "_")
        out_dir = base_dir / "outputs" / f"batch_{dataset_name}"
        
        cmd = [
            "python", "main.py", "train", "run",
            str(csv_file),
            "--model", "hybrid_cnn_bilstm_attention",
            "--epochs", "1",
            "--batch-size", "64",
            "--output", str(out_dir)
        ]
        
        results_file = out_dir / "results.json"
        
        if results_file.exists():
            print(f"Results already exist for {filename}. Skipping training.")
        else:
            try:
                # We use yes 'y' to bypass the confirmation prompt
                quoted_cmd = ' '.join(shlex.quote(c) for c in cmd)
                process = subprocess.run(
                    ["sh", "-c", f"yes y | {quoted_cmd}"],
                    cwd=str(base_dir),
                    capture_output=True,
                    text=True,
                    check=False
                )
            except Exception as e:
                print(f"Error processing {filename}: {e}")
            
        # Check results.json
        if results_file.exists():
            with open(results_file, "r") as f:
                data = json.load(f)
                
                test_metrics = data.get("test_metrics") or data.get("testMetrics") or {}
                # test_metrics may have nested 'classification' or flat keys
                if "classification" in test_metrics:
                    metrics = test_metrics["classification"]
                else:
                    metrics = test_metrics
                    
                results.append({
                    "File Name": filename,
                    "Accuracy": metrics.get("accuracy", 0),
                    "Recall": metrics.get("recall_macro", metrics.get("recall", 0)),
                    "Precision": metrics.get("precision_macro", metrics.get("precision", 0)),
                    "F1-Score": metrics.get("f1_macro", metrics.get("f1", 0))
                })
            print(f"✓ Successfully processed {filename}")
        else:
            print(f"✗ Failed to find results for {filename}")
            if 'process' in locals():
                print(process.stderr)
            
    # Generate report
    if results:
        df = pd.DataFrame(results)
        
        report_dir = base_dir / "outputs" / "batch_summary"
        report_dir.mkdir(parents=True, exist_ok=True)
        
        csv_path = report_dir / "batch_summary_report.csv"
        df.to_csv(csv_path, index=False)
        
        md_path = report_dir / "batch_summary_report.md"
        with open(md_path, "w") as f:
            f.write("# Batch Evaluation Summary\n\n")
            f.write(df.to_markdown(index=False))
            
        print(f"\n========================================================")
        print(f"Report generated at {csv_path}")
        print(df.to_markdown(index=False))
        print(f"========================================================\n")
    else:
        print("\nNo results to generate report.")

if __name__ == "__main__":
    main()
