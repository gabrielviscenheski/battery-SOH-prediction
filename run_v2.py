"""Launch the V2 experiments from the repository root."""
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
if __name__ == '__main__':
    script = ROOT / 'src' / 'experiments_v2.py'
    if not script.is_file():
        raise SystemExit(f'Missing script: {script}')
    (ROOT / 'results' / 'v2').mkdir(parents=True, exist_ok=True)
    if '--help' not in sys.argv and '-h' not in sys.argv and not (ROOT / 'data/processed/nasa_discharge.csv').is_file():
        subprocess.run([sys.executable, '-u', str(ROOT / 'src/inspect_data.py')], cwd=ROOT, check=True)
    print('=== V2: experiments_v2.py ===', flush=True)
    subprocess.run([sys.executable, '-u', str(script), *sys.argv[1:]], cwd=ROOT, check=True)
    print('V2 process completed; check configured output directory.', flush=True)
