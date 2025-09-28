from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
from tensorflow.keras.models import load_model


model = load_model("saved_models/lstm_demand_model.keras")
scaler_X = joblib.load("scalers/scaler_X.pkl")
scaler_y = joblib.load("scalers/scaler_y.pkl")


app = FastAPI(title="LSTM Demand Forecasting API (TFT-style)")


class ForecastQuarter(BaseModel):
    year: int
    quarter: int
    total_quarter_sales: float
    prev_quarter_sales: float
    avg_quarterly_sales: float
    is_diwali: int
    is_ganesh_chaturthi: int
    is_gudi_padwa: int
    is_eid: int
    is_akshay_tritiya: int
    is_dussehra_navratri: int
    is_onam: int
    is_christmas: int

class ForecastRequest(BaseModel):
    distributor_id: str
    sku: str
    last_n_quarters: list[ForecastQuarter]  


def preprocess_last_seq(last_n_quarters: list):
    df = pd.DataFrame([q.dict() for q in last_n_quarters])
    
    df['quarter_sin'] = np.sin(2 * np.pi * df['quarter']/4)
    df['quarter_cos'] = np.cos(2 * np.pi * df['quarter']/4)
    
    feature_cols = ['year','quarter_sin','quarter_cos',
                    'total_quarter_sales','prev_quarter_sales','avg_quarterly_sales',
                    'is_diwali','is_ganesh_chaturthi','is_gudi_padwa','is_eid',
                    'is_akshay_tritiya','is_dussehra_navratri','is_onam','is_christmas']
    
    X = df[feature_cols].values.astype(np.float32)
    
    numeric_feature_cols = ['year','quarter_sin','quarter_cos','total_quarter_sales','prev_quarter_sales','avg_quarterly_sales']
    X[:, :len(numeric_feature_cols)] = scaler_X.transform(X[:, :len(numeric_feature_cols)])
    
    X_seq = X.reshape(1, X.shape[0], X.shape[1])
    return X_seq


@app.post("/predict")
def predict_next_quarter(request: ForecastRequest):
    last_seq = preprocess_last_seq(request.last_n_quarters)
    
    pred_scaled = model.predict(last_seq)
    pred_sales = scaler_y.inverse_transform([[pred_scaled[0][0]]])[0,0]
    
    return [{
        "distributor_id": request.distributor_id,
        "sku": request.sku,
        "prediction": round(float(pred_sales), 2)
    }]
