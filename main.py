import os
import pandas as pd
import numpy as np
import joblib
 
from sklearn.model_selection import StratifiedShuffleSplit,cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

  
MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_columns,ordinal_columns,onehot_columns):
    # numerical pipeline
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # ordinal pipeline
    ordinal_pipeline = Pipeline([
        ("ordinal", OrdinalEncoder())
    ])

    # one-hot pipeline
    onehot_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])


    # full pipeline
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_columns),
        ("ordinal", ordinal_pipeline, ordinal_columns),
        ("onehot", onehot_pipeline, onehot_columns)
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    # 1. get the data
    Housing = pd.read_csv("Housing.csv")


    # 2. create stratified test set
    Housing["area_cat"] = pd.cut(
        Housing["area"],
        bins=[0, 3000, 6000, 9000, 12000, np.inf],
        labels=[1, 2, 3, 4, 5]
    )

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index, test_index in split.split(Housing, Housing["area_cat"]):
        Housing.loc[test_index].drop("area_cat", axis=1).to_csv("input.csv",index=False)
        strat_train_set = Housing.loc[train_index].drop("area_cat", axis=1)

    # 4. separate features and labels
    Housing_labels = Housing["price"].copy()
    Housing_features = Housing.drop("price", axis=1) 

    # 5. separate numerical and categorical columns
    num_columns = Housing_features.select_dtypes(include=[np.number]).columns
    ordinal_columns = ["guestroom", "basement", "airconditioning"]
    onehot_columns = ["furnishingstatus"]

    pipeline=build_pipeline(num_columns,ordinal_columns,onehot_columns)
    Housing_prepared=pipeline.fit_transform(Housing_features)
    
    model=RandomForestRegressor(random_state=42)
    model.fit(Housing_prepared,Housing_labels)

    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    print("model is trained, congrats!")

else:
    # let's do inference
    model=joblib.load(MODEL_FILE)
    pipeline=joblib.load(PIPELINE_FILE)

    input_data=pd.read_csv("input.csv")
    transformed_input=pipeline.transform(input_data)
    predictions=model.predict(transformed_input)
    input_data["price"]=predictions


    input_data.to_csv("output.csv",index=False)
    print("inference is complete, results saved in output.csv,")
