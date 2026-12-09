import pandas as pd
import pickle
import yaml
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, root_mean_squared_error
import os
import mlflow
from urllib.parse import urlparse

os.environ['MLFLOW_TRACKING_URL'] = 'http://127.0.0.1:5000'

params = yaml.safe_load(open('params.yaml'))['train']

def evaluate(data_path, model_path):
    data = pd.read_csv(data_path)
    X = data.drop('value', axis=1)
    y = data['value']

    mlflow.set_tracking_uri('http://127.0.0.1:5000')

    model = pickle.load(open(model_path, 'rb'))
    predictions = model.predict(X)

    rmse = root_mean_squared_error(y, predictions)
    mae = mean_absolute_error(y, predictions)
    r2 = r2_score(y, predictions)

    mlflow.log_metric('rmse', rmse)
    mlflow.log_metric('mae', mae)
    mlflow.log_metric('r2', r2)

    print("  RMSE: %s" % rmse)
    print("  MAE: %s" % mae)
    print("  R2: %s" % r2)

if __name__=='__main__':
    evaluate(params['data'], params['model'])