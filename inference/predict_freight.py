import joblib
import os
import pickle
import pandas as pd

MODEL_PATH = "models/predict_freight_model.pkl"

def load_model(model_path: str = MODEL_PATH):

    base_dir = os.path.dirname(os.path.dirname(__file__))  # go to ML-Project
    model_path = os.path.join(base_dir, "models", "predict_freight_model.pkl")

    model = joblib.load(model_path)


    return model

def predict_freight_cost(input_data):

    model = load_model()
    input_df = pd.DataFrame(input_data)
    prediction = model.predict(input_df)
    input_df['Predicted_Freight'] = prediction.round()
    return input_df

if __name__ == "__main__":

    sample_data = {
        "Dollars":[10500,9000,3000]
    }
    prediction = predict_freight_cost(sample_data)
    print(prediction)
    

    