"""Run the original pipeline."""
import subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    for name in ('inspect_data.py','build_soh_dataset.py','eda.py','train_models.py','report_results.py'):
        print(f'=== V1: {name} ===', flush=True)
        subprocess.run([sys.executable,'-u',str(ROOT/'src'/name)],cwd=ROOT,check=True)
    print('V1 complete: results/v1')
