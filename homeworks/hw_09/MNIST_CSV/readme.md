The format is
    label, pix-11, pix-12, pix-13, ...

Refer to [MNIST in CSV](https://pjreddie.com/projects/mnist-in-csv/)

## Not in git

`mnist_train.csv` and `mnist_test.csv` are large (~120MB) and are **not** committed.

They are downloaded and generated automatically by `homeworks/hw_09/mnist_data.py` on first run (from the official MNIST idx files).

```bash
python homeworks/hw_09/app.py
# or
python -c "from homeworks.hw_09.mnist_data import ensure_mnist_csv; ensure_mnist_csv()"
```
