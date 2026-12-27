# Execução

Extraia NASA_Dados.zip na pasta codigo (contém data/raw).

```bash
python -m pip install -r requirements.txt
python src/inspect_data.py
python run_v2.py --experiment nested --quick --seeds 42
python run_v2.py --experiment all --seeds 42,123,2026
```

Para reproduzir a V1: `python run_v1.py`. Resultados históricos em results/v1. A V2 não foi reexecutada nesta entrega.
