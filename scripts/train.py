import pandas as pd
import numpy as np
import yaml
import pickle
import os
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from urllib.parse import urlparse
import mlflow
from sklearn.metrics import root_mean_squared_error, r2_score, mean_absolute_error

os.environ['MLFLOW_TRACKING_URI'] = 'http://127.0.0.1:5000'

def hyperparameter_tuning(X_train, y_train, param_grid):
    model = RandomForestRegressor()
    grid_search = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
    grid_search.fit(X_train, y_train)
    return grid_search

params = yaml.safe_load(open('params.yaml'))['train']

def train(data_path ,model_path,random_state,n_estimators,max_depth):
    data = pd.read_csv(data_path)
    X = data.drop('value', axis=1)
    y=data['value']

    mlflow.set_tracking_uri('http://127.0.0.1:5000')

    with mlflow.start_run():
        X_train,X_test,y_train,y_test = train_test_split(X,y, test_size=0.2, random_state=42)
        signature = infer_signature(X_train, y_train)

        param_grid = {
            'n_estimators': [100,200],
            'max_depth': [5,10,None],
            'min_samples_split':[2,5],
            'min_samples_leaf':[1,2]
            }


        grid_search = hyperparameter_tuning(X_train, y_train, param_grid)

        best_model = grid_search.best_estimator_

        predictions = best_model.predict(X_test)

        #Metrics:
        rmse = root_mean_squared_error(y_test, predictions)
        mae = mean_absolute_error(y_test, predictions)
        r2 = r2_score(y_test, predictions)

        print("  RMSE: %s" % rmse)
        print("  MAE: %s" % mae)
        print("  R2: %s" % r2)

        mlflow.log_metric('rmse', rmse)
        mlflow.log_metric('mae', mae)
        mlflow.log_metric('r2', r2)
        mlflow.log_param('best_n_estimators', grid_search.best_params_['n_estimators'])
        mlflow.log_param('best_max_depth', grid_search.best_params_['max_depth'])
        mlflow.log_param('best_samples_split', grid_search.best_params_['min_samples_split'])
        mlflow.log_param('best_samples_leaf', grid_search.best_params_['min_samples_leaf'])

        tracking_url_type_store = urlparse(mlflow.get_tracking_uri()).scheme

        if tracking_url_type_store != "file":
            mlflow.sklearn.log_model(best_model, "model", registered_model_name='Best model', signature=signature, skops_trusted_types=['sklearn.tree._tree.Tree'])

        else:
            mlflow.sklearn.log_model(best_model, "model", signature=signature, skops_trusted_types=['sklearn.tree._tree.Tree'])

        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        file_name = model_path
        pickle.dump(best_model, open(file_name, 'wb'))
        print(f"Model saved to {model_path}")

if __name__=='__main__':
    train(params['data'], params['model'], params['random_state'], params['n_estimators'], params['max_depth'])

