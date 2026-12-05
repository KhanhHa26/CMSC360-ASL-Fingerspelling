import numpy as np
import pandas as pd
from preprocessing import get_datasets, TARGET
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

default_params_rf = {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
    }

default_params_MLP = {
        "hidden_layer_sizes":(100,),
        "alpha":0.0001, 
        "learning_rate_init":0.001,
    }

search_space_rf = {
    "n_estimators": list(range(50, 251)),
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
    "max_features": ["sqrt", None, 8],
}

search_space_MLP = {
    "hidden_layer_sizes": [(64,), (128,), (256,), (128, 64), (256, 128)],
    "alpha": [0.0001, 0.001, 0.01, 0.1],
    "learning_rate_init": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1],
}
#Calculate baseline model, which is the letter with the highest frequency
#Return the accuracy of the baseline model
def baseline(train):
    _, count = np.unique(train, return_counts=True) #Letter -> frequency
    print("Baseline accuracy:", round(count.max() / count.sum(), 4)) #Baseline accuracy
    return round(count.max() / count.sum(), 4)

def split_features_labels(train_landmarks, val_landmarks, feature_cols):
    X_train = train_landmarks[feature_cols]
    y_train = train_landmarks[TARGET]
        
    X_val = val_landmarks[feature_cols]
    y_val = val_landmarks[TARGET]

    return X_train, y_train, X_val, y_val

def make_candidates(default_params, search_space, n=20, seed=1):
    #choose the candidate models
    rng=np.random.default_rng(seed)
    candidates = [default_params]
    for _ in range(n):
        candidates.append({
            name: options[int(rng.integers(0, len(options)))]
            for name, options in search_space.items()
        })
    return candidates

def training_sweep(X_train, y_train, X_val, y_val, candidates, name):   
    #find the model with best performance on validation sets 
    best_accuracy, best_params, best_model = -1, None, None
    for candidate in candidates:
        if(name=="Random Forest"):
            model = RandomForestClassifier(**candidate, random_state=42)
            model.fit(X_train, y_train)
        if(name=="MLP"):
            model = make_pipeline(StandardScaler(), MLPClassifier(**candidate, max_iter=2000, random_state=42))
            model.fit(X_train, y_train)
        
        y_val_pred = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, y_val_pred)        
        if val_accuracy > best_accuracy:
            best_accuracy, best_params, best_model = val_accuracy, candidate, model

    return best_accuracy, best_params, best_model

def print_result(test_landmarks, feature_cols, best_accuracy, best_params, best_model, name):
    #report model's result
    print(f"\nResult for {name}:\n" "Best Settings:", best_params, "\nValidation Accuracy", round(best_accuracy, 4))
    X_test = test_landmarks[feature_cols]
    y_test = test_landmarks[TARGET]
    y_test_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)     
    print("Test accuracy:", round(test_accuracy, 4))  

def random_forest(train_landmarks, test_landmarks, val_landmarks, feature_cols):
    #Run sklearn's RandomForestClassifier and find the best settings
    X_train, y_train, X_val, y_val = split_features_labels(train_landmarks, val_landmarks, feature_cols)
    candidates = make_candidates(default_params_rf, search_space_rf)
    best_accuracy, best_params, best_model = training_sweep(X_train, y_train, X_val, y_val, candidates, "Random Forest")
    print_result(test_landmarks, feature_cols, best_accuracy, best_params, best_model, "Random Forest")

def MLP(train_landmarks, test_landmarks, val_landmarks, feature_cols):
    #Run sklearn's MLPClassifier and find the best settings
    X_train, y_train, X_val, y_val = split_features_labels(train_landmarks, val_landmarks, feature_cols)
    candidates = make_candidates(default_params_MLP, search_space_MLP)
    best_accuracy, best_params, best_model = training_sweep(X_train, y_train, X_val, y_val, candidates, "MLP")
    print_result(test_landmarks, feature_cols, best_accuracy, best_params, best_model, "MLP")
     

def main():
    train_ds, val_ds, test_ds = get_datasets()

    #run the baseline model
    baseline(val_ds[TARGET].to_numpy())

    #retrieve the datasets of landmarks
    landmarks = pd.read_csv("landmarks.csv")
    train_landmarks = landmarks[(landmarks["split"] == "train") & landmarks["detected"]]
    test_landmarks = landmarks[(landmarks["split"] == "test") & landmarks["detected"]]
    val_landmarks = landmarks[(landmarks["split"] == "validation") & landmarks["detected"]]

    #get x0,y0,z0 -> x20, y20,z20
    feature_cols = [
        f"{axis}{i}"
        for i in range(21)
        for axis in ("x", "y", "z")
    ]  

    #run random forest classifiers and MLP classifiers
    random_forest(train_landmarks, test_landmarks, val_landmarks, feature_cols)
    MLP(train_landmarks, test_landmarks, val_landmarks, feature_cols)
    
if __name__ == "__main__":
    main()