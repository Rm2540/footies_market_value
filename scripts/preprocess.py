import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import sys
import yaml
import os
print(f'Libraries imported successfully')

#Loading the preprocess parameter from the params files
params = yaml.safe_load(open('params.yaml'))['preprocess']

#Data cleaning and preprocessing function
def preprocess(input_path, output_path):
    raw_data = pd.read_csv(input_path)

    X = raw_data.drop('value', axis=1)

    #Extracting numeric and categorical features
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_features = X.select_dtypes(include=['str']).columns

    #Creating the preprocessing pipeline
    preprocessor = ColumnTransformer([
        ('numeric',
        Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())]),
        numeric_features),

        ('categorical',
        Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', drop='first'))]),
        categorical_features)
        ])

    pipeline = Pipeline([
    ('preprocessing', preprocessor),
    ])

    #Fitting and transforming the data
    preprocessed_data = pipeline.fit_transform(X)
    if hasattr(preprocessed_data, "toarray"):
        preprocessed_data = preprocessed_data.toarray()

    data = pd.DataFrame(preprocessed_data, columns=pipeline.get_feature_names_out())
    data['value'] = raw_data['value']
    print('Data transformed successfully!')

    os.makedirs(os.path.dirname('data/preprocessed/preprocessed_data.csv'), exist_ok=True)
    data.to_csv('data/preprocessed/preprocessed_data.csv', index=False)
    print(f"Preprocessed data successfully saved at {output_path}")

if __name__=="__main__":
    preprocess(params['input'], params['output'])





