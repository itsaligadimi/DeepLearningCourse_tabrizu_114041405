## HW05 — XO classifier (with drawing app)

This homework trains a small feed-forward neural network to classify **X vs O** using the provided XO dataset CSVs, and can optionally open a window to draw an input and get a live prediction.

### Data format

CSV must look like:

- **features**: `p0,p1,...,p99` (for a 10×10 grid)
- **label**: `label` column containing `x` or `o`

The values can be either **-1/1** (bipolar) or **0/1** (binary). The live drawing app outputs **-1/1**; if your CSV is **0/1**, `hw_05/app.py` will auto-convert live input to match.

### Run (train + test)

From the repo root:

```bash
python homeworks/hw_05/app.py --data data/xo/data/manual_full.csv --epochs 200 --lr 0.1 --hidden 20 --plot
```

You can also use the automatic dataset:

```bash
python homeworks/hw_05/app.py --data data/xo/data/automatic_full.csv
```

### Live drawing prediction

```bash
python homeworks/hw_05/app.py --data data/xo/data/manual_full.csv --live
```

Close the window / press Esc to stop live mode.

### (Optional) Collect more manual samples

The manual dataset generator uses the same drawing window and appends new rows to a CSV:

```bash
python data/xo/xo_manual_generator.py --out data/xo/data/manual_full.csv
```


