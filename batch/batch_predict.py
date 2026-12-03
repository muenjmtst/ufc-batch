from pathlib import Path
import joblib
import sqlite3
import pandas as pd
from datetime import datetime, timezone


BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "ufc_predictions.db"
MODEL_PATH = BASE_DIR / "models" / "ufc_logistic_regression.joblib"

bundle = joblib.load(MODEL_PATH)

model = bundle['model']
threshold = bundle['threshold']
feature_columns = bundle['feture_columns']

#Чтение только новых боёв из БД

def run_batch_prediction():
    with sqlite3.connect(DB_PATH) as conn:

        query = """
        SELECT * FROM input_data
                WHERE id NOT IN (SELECT id FROM predictions);
        """

        df = pd.read_sql_query(query, conn)
        if df.empty:
            print("No new fights to predict.")
            return

        ids = df["id"]
        X = df[feature_columns]
        probas = model.predict_proba(X)[:, 1]
        predictions = ["Red" if p >= threshold else "Blue" for p in probas]

        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")

        result_df = pd.DataFrame({ "id": ids,"prediction": predictions,"prediction_timestamp": timestamp,})
        result_df.to_sql("predictions", conn, if_exists="append", index=False)
        
        print(f"Saved {len(result_df)} predictions.")

    
    
if __name__ == "__main__":
    run_batch_prediction()
