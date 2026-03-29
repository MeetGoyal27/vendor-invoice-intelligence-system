from model_evaluation import train_random_forest,evaluate_classifier
from data_preprocessing import (
    load_invoice_data,
    apply_labels,
    split_data,
    scale_features
)
import joblib
import os

FEATURES = [
    "invoice_quantity",
    "invoice_dollars",
    "freight",
    "total_item_quantity",
    "total_item_dollars",
]

TARGET = "flag_invoice"

def main():

    df = load_invoice_data()
    df = apply_labels(df)

    X_train,X_test,y_train,y_test = split_data(df,FEATURES,TARGET)
    base_dir = os.path.dirname(os.path.dirname(__file__))
    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    
    X_train_scaled,X_test_scaled = scale_features(
        X_train,X_test,scaler_path
    )

    grid_search = train_random_forest(X_train_scaled,y_train)

    evaluate_classifier(
        grid_search.best_estimator_,
        X_test_scaled,
        y_test,
        'Random Forest Classifier'
    )
    model_path = os.path.join(base_dir, "models", "predict_flag_invoice.pkl")
    joblib.dump(grid_search.best_estimator_,model_path)
    print("Model saved at:", model_path)

if __name__ == "__main__":
    main()

