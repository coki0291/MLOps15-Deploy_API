from fastapi import FastAPI, HTTPException,UploadFile,File
from Houses import House
from joblib import load
from io import StringIO
import pandas as pd

app = FastAPI()


@app.get("/")
def read_root():
    return {"message": "hello world"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    classifier = load('linear_regression.joblib')

    features= pd.read_csv('selected_features.csv')

    features= features['0'].to_list()

    content = await file.read()

    df = pd.read_csv(StringIO(content.decode('utf-8')))

    df = df[features]

    predictions= classifier.predict(df)

    return{
        'predictions':predictions.tolist()
    }
   