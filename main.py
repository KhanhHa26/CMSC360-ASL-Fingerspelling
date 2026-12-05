import numpy as np
import pandas as pd
from preprocessing import get_datasets, TARGET
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

#Calculate baseline model, which is the letter with the highest frequency
#Return the accuracy of the baseline model
def baseline(train):
    _, count = np.unique(train, return_counts=True) #Letter -> frequency
    print("Baseline accuracy:", round(count.max() / count.sum(), 4)) #Baseline accuracy
    return round(count.max() / count.sum(), 4)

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

    #Run sklearn's RandomForestClassifier and find the best settings
    X_train = train_landmarks[feature_cols]
    y_train = train_landmarks[TARGET]

    X_val = val_landmarks[feature_cols]
    y_val = val_landmarks[TARGET]

    rng = np.random.default_rng(1)
    default_params = {
        "n_estimators": 100,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
    }
    candidates = [default_params]
    for _ in range(20):
        candidates.append({
            "n_estimators": int(rng.integers(50, 251)),
            "max_depth": [None, 5, 10, 20][int(rng.integers(0, 4))],
            "min_samples_split": [2, 5, 10, 20][int(rng.integers(0, 4))],
            "min_samples_leaf": [1, 2, 4, 8][int(rng.integers(0, 4))],
            "max_features": ["sqrt", None, 8][int(rng.integers(0, 3))],
        })

    best_accuracy, best_params, best_model = -1, None, None
    for candidate in candidates:
        clf = RandomForestClassifier(**candidate, random_state=42)
        clf.fit(X_train, y_train)

        y_val_pred = clf.predict(X_val)
        val_accuracy = accuracy_score(y_val, y_val_pred)        
        if val_accuracy > best_accuracy:
            best_accuracy, best_params, best_model = val_accuracy, candidate, clf

    print("Best settings:", best_params, "\nValidation accuracy:", round(best_accuracy, 4))    

    X_test = test_landmarks[feature_cols]
    y_test = test_landmarks[TARGET]
    y_test_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)     
    print("Test accuracy:", round(test_accuracy, 4))   

    #Run sklearn's MLPClassifier and find the best settings
    default_params_MLP = {
        "hidden_layer_sizes":(100,),
        "alpha":0.0001, 
        "learning_rate_init":0.001,
    }
    candidates_MLP = [default_params_MLP]
    for _ in range(20):
        candidates_MLP.append({
            "hidden_layer_sizes": [(64,),(128,),(256,),(128,64),(256,128)][int(rng.integers(0,5))],
            "alpha": [0.0001, 0.001, 0.01, 0.1][int(rng.integers(0,4))],
            "learning_rate_init":[0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1][int(rng.integers(0,9))],
        })

    best_mlp_accuracy, best_mlp_params, best_mlp_model = -1, None, None
    for candidate in candidates_MLP:
        mlp = make_pipeline(StandardScaler(), MLPClassifier(**candidate, max_iter=2000, random_state=42))
        mlp.fit(X_train, y_train)

        y_val_pred = mlp.predict(X_val)
        val_accuracy = accuracy_score(y_val, y_val_pred)
        if val_accuracy > best_mlp_accuracy:
            best_mlp_accuracy, best_mlp_params, best_mlp_model = val_accuracy, candidate, mlp

    print("Result for MLP\n" "Best MLP Settings:", best_mlp_params, "Validation Accuracy", round(best_mlp_accuracy, 4))
    X_test = test_landmarks[feature_cols]
    y_test = test_landmarks[TARGET]
    y_test_pred = best_mlp_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)     
    print("MLP Test accuracy:", round(test_accuracy, 4))   
    
if __name__ == "__main__":
    main()