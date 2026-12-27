# CNN-LSTM and multiple regression for cloud CPU workload forecasting

Code, data and results for the study "CNN-LSTM and Multiple Regression for Cloud CPU Workload Forecasting and Proactive Resource Allocation: What the Network Adds" (Lavanya J, Kavi Priya S).

## Run

    pip install -r requirements.txt
    python run_experiments.py Alibaba Google Azure   # about 1.5 hours on two CPU cores
    python evaluate.py                               # accuracy, tests, reservation replay -> result_summary.json
    python figures.py                                # fig1.png to fig7.png
    python timing.py                                 # training and inference time

The result files of the paper are included, so `evaluate.py` and `figures.py` can be run at once.
The `*_grid.json` files store the window and width search. Delete them to repeat it.
Network results can differ slightly between processors and library versions.

## Files

| File | Content |
|---|---|
| config.py | Data files, blocks, search ranges, seeds |
| data.py | Loading, standardisation, windows |
| models.py | CNN, LSTM, CNN-LSTM, multiple regression, fusion rules |
| run_experiments.py | Training and forecasts |
| evaluate.py | RMSE, MAE, MASE, R2, Diebold-Mariano tests, reservation replay |
| figures.py, timing.py | Figures and run times |
| *.csv | Input data |
| result_*.npz, result_*.json | Forecasts, logs and summary |

## Data

Three unmodified files from: A. Fernández-Montes and D. Fernández Cerero, DataCenter-Traces-Datasets, Zenodo, 2024, https://doi.org/10.5281/zenodo.14564935 (CC BY 4.0). They are derived from public traces of Alibaba (2018), Google (2019) and Microsoft Azure.
