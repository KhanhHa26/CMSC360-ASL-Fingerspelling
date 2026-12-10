import numpy as np
import pandas as pd
from preprocessing import get_datasets, TARGET
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib

# define x0, y0, z0, x1, y1, z1, etc. for hand landmarks, same data points for every image
NUM_LANDMARKS = 21
WRIST = 0
MIDDLE_KNUCKLE = 9
FEATURE_COLS = [f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")]


def raw_features(df):
    return df[FEATURE_COLS].to_numpy()


def normalized_features(df):
    # landmarks measured from wrist in terms of hand size
    wrist_x = df[f"x{WRIST}"].to_numpy()
    wrist_y = df[f"y{WRIST}"].to_numpy()
    wrist_z = df[f"z{WRIST}"].to_numpy()

    # hand size = distance from wrist to middle-finger knuckle in x-y terms
    hand_size = np.hypot(
        df[f"x{MIDDLE_KNUCKLE}"].to_numpy() - wrist_x,
        df[f"y{MIDDLE_KNUCKLE}"].to_numpy() - wrist_y,
    )

    columns = {}
    for i in range(NUM_LANDMARKS):
        columns[f"x{i}"] = (df[f"x{i}"].to_numpy() - wrist_x) / hand_size
        columns[f"y{i}"] = (df[f"y{i}"].to_numpy() - wrist_y) / hand_size
        columns[f"z{i}"] = (df[f"z{i}"].to_numpy() - wrist_z) / hand_size

    return pd.DataFrame(columns)[FEATURE_COLS].to_numpy()


default_params_rf = {
    "n_estimators": 100,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
}

default_params_MLP = {
    "hidden_layer_sizes": (100,),
    "alpha": 0.0001,
    "learning_rate_init": 0.001,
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


# Calculate baseline model, which is the letter with the highest frequency
# Return the accuracy of the baseline model
def baseline(train):
    _, count = np.unique(train, return_counts=True)  # Letter -> frequency
    print(
        "Baseline accuracy:", round(count.max() / count.sum(), 4)
    )  # Baseline accuracy
    return round(count.max() / count.sum(), 4)


def split_features_labels(train_landmarks, val_landmarks, features):
    X_train = features(train_landmarks)
    y_train = train_landmarks[TARGET]

    X_val = features(val_landmarks)
    y_val = val_landmarks[TARGET]

    return X_train, y_train, X_val, y_val


def make_candidates(default_params, search_space, n=20, seed=1):
    # choose the candidate models
    rng = np.random.default_rng(seed)
    candidates = [default_params]
    for _ in range(n):
        candidates.append(
            {
                name: options[int(rng.integers(0, len(options)))]
                for name, options in search_space.items()
            }
        )
    return candidates


def training_sweep(X_train, y_train, X_val, y_val, candidates, name):
    # find the model with best performance on validation sets
    best_accuracy, best_params, best_model = -1, None, None
    for candidate in candidates:
        if name == "Random Forest":
            model = RandomForestClassifier(**candidate, random_state=42)
            model.fit(X_train, y_train)
        if name == "MLP":
            model = make_pipeline(
                StandardScaler(),
                MLPClassifier(**candidate, max_iter=2000, random_state=42),
            )
            model.fit(X_train, y_train)

        y_val_pred = model.predict(X_val)
        val_accuracy = accuracy_score(y_val, y_val_pred)
        if val_accuracy > best_accuracy:
            best_accuracy, best_params, best_model = val_accuracy, candidate, model

    return best_accuracy, best_params, best_model


def print_result(
    test_landmarks, features, best_accuracy, best_params, best_model, name
):
    # report model's result
    print(
        f"\nResult for {name}:\nBest Settings:",
        best_params,
        "\nValidation Accuracy",
        round(best_accuracy, 4),
    )
    X_test = features(test_landmarks)
    y_test = test_landmarks[TARGET]
    y_test_pred = best_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    print("Test accuracy:", round(test_accuracy, 4))
    print("Macro F1:", round(f1_score(y_test, y_test_pred, average="macro"), 4))
    # confusion matrix
    labels = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())
    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    error_list = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if errors[i, j]:
                error_list.append((errors[i, j], labels[i], labels[j]))
    # top 2 errors
    top_errors = sorted(error_list, reverse=True)[:2]
    for count, true, pred in top_errors:
        print(f"  {true} predicted as {pred}: {count} times")

def random_forest(train_landmarks, test_landmarks, val_landmarks, features):
    # Run sklearn's RandomForestClassifier and find the best settings
    X_train, y_train, X_val, y_val = split_features_labels(
        train_landmarks, val_landmarks, features
    )
    candidates = make_candidates(default_params_rf, search_space_rf)
    best_accuracy, best_params, best_model = training_sweep(
        X_train, y_train, X_val, y_val, candidates, "Random Forest"
    )
    print_result(
        test_landmarks,
        features,
        best_accuracy,
        best_params,
        best_model,
        "Random Forest",
    )
    return best_model, best_accuracy


def MLP(train_landmarks, test_landmarks, val_landmarks, features):
    # Run sklearn's MLPClassifier and find the best settings
    X_train, y_train, X_val, y_val = split_features_labels(
        train_landmarks, val_landmarks, features
    )
    candidates = make_candidates(default_params_MLP, search_space_MLP)
    best_accuracy, best_params, best_model = training_sweep(
        X_train, y_train, X_val, y_val, candidates, "MLP"
    )
    print_result(
        test_landmarks, features, best_accuracy, best_params, best_model, "MLP"
    )
    return best_model, best_accuracy


def position_only_check(train_landmarks, test_landmarks):
    # check how much wrist position determines letter in model
    cols = ["x0", "y0"]
    model = RandomForestClassifier(random_state=42)
    model.fit(train_landmarks[cols], train_landmarks[TARGET])
    accuracy = accuracy_score(
        test_landmarks[TARGET], model.predict(test_landmarks[cols])
    )
    print("Accuracy just from wrist position:", round(accuracy, 4))

def end_to_end(df_all, features, model):
    detected = df_all[df_all["detected"]]
    x_test = features(detected)
    y_pred = model.predict(x_test)
    correct = (y_pred == detected[TARGET]).sum()
    detection_rate = len(detected)/len(df_all)
    classification_accuracy = correct/len(detected)
    end_to_end_accuracy = correct/len(df_all)
    return detection_rate, classification_accuracy, end_to_end_accuracy

def main():
    train_ds, val_ds, test_ds = get_datasets()

    # run the baseline model
    baseline(val_ds[TARGET].to_numpy())

    # retrieve the datasets of landmarks
    landmarks = pd.read_csv("landmarks.csv")
    train_landmarks = landmarks[(landmarks["split"] == "train") & landmarks["detected"]]
    test_landmarks = landmarks[(landmarks["split"] == "test") & landmarks["detected"]]
    test_all = landmarks[(landmarks["split"] == "test")]
    move_all = pd.read_csv("moved_landmarks.csv")
    val_landmarks = landmarks[(landmarks["split"] == "validation") & landmarks["detected"]]

    best = None
    for label, features in [("raw", raw_features), ("normalized", normalized_features)]:
        print(f"== {label} landmarks")
        rf_model, rf_accuracy = random_forest(
            train_landmarks, test_landmarks, val_landmarks, features
        )
        mlp_model, mlp_accuracy = MLP(
            train_landmarks, test_landmarks, val_landmarks, features
        )

        for model_name, model in [("Random Forest", rf_model), ("MLP", mlp_model)]:
            for test_name, df_all in [("original", test_all), ("moved", move_all)]:
                detection_rate, classification_accuracy, end_to_end_accuracy = end_to_end(df_all, features, model)
                print(f"When using the {test_name} test sets, and the feature is {label}, the preformance of {model_name} is: ")
                print(f"The detection rate is {detection_rate:.4f}, the classification accuracy is {classification_accuracy:.4f}, the end to end accuracy is {end_to_end_accuracy:.4f}")


        if label == "normalized":
            if rf_accuracy > mlp_accuracy:
                best = (rf_accuracy, "Random Forest", rf_model)
            else:
                best = (mlp_accuracy, "MLP", mlp_model)

    position_only_check(train_landmarks, test_landmarks)

    assert best is not None
    accuracy, name, model = best
    joblib.dump(
        {"model": model, "name": name, "features": "normalized"}, "model.joblib"
    )
    print(
        f"Saved {name} (normalized landmarks, validation accuracy {accuracy:.4f}) to model.joblib"
    )


if __name__ == "__main__":
    main()
