# Recreate experimental figures

From the repository root, after installing the Python plotting requirements:

```bash
python STARS/figures/generate_experimental_figures.py
python STARS/figures/generate_embedded_efficiency.py
```

The scripts read the committed aggregate evidence. They generate `prediction_metrics.pdf`, `sync_tradeoffs.pdf`, the individual ablation and CPU-frequency plots, and the combined `STARS_Embedded_Efficiency.pdf` (plus PNG). The combined plot deliberately keeps the two physical campaigns separate.
