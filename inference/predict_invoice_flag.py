from joblib import load
import os
import pandas as pd
import pickle

MODEL_PATH = "models/predict_flag_invoice.pkl"

def load_model(model_path: str = MODEL_PATH):
    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, "models", "predict_flag_invoice.pkl")

    model = load(model_path)

    return model

def predict_invoice_flag(input_data):

    model = load_model()
    input_df = pd.DataFrame(input_data)
    input_df['Predicted_Flag'] = model.predict(input_df).round()
    return input_df

if __name__ == "__main__":

    sample_data = {
        "invoice_quantity":[6,15,5],
        "invoice_dollars":[214.26,140.55,106.60],
        "freight":[3.47,8.57,4.61],
        "total_item_quantity":[6,15,5],
        "total_item_dollars":[214.26,140.55,106.60]
    }
    prediction = predict_invoice_flag(sample_data)
    print(prediction)
