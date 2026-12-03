import time
import schedule
from batch.batch_predict import run_batch_prediction

schedule.every(5).minutes.do(run_batch_prediction)

run_batch_prediction()

while True:
    schedule.run_pending()
    time.sleep(1)