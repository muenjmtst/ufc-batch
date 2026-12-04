## Batch Prediction Pipeline

- `batch/init_db.py` — creates SQLite database (`data/ufc_predictions.db`) with `input_data` and `predictions` tables and seeds initial fights.
- `batch/batch_predict.py` — reads unscored rows from `input_data`, runs `models/ufc_logistic_regression.joblib`, and writes results (`id`, `prediction`, `prediction_timestamp`) to `predictions`.
- `batch/scheduler.py` — runs `batch_predict.py` automatically every 5 minutes using `schedule`.

### Run
```bash
python -m pip install -r requirements.txt
python batch/init_db.py --rows 20
python batch/batch_predict.py
python -m batch.scheduler
```
