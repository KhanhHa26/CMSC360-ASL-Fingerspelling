import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def print_test_result(y_true, y_pred):
    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average = "macro")
    print(f"Accuracy: {accuracy:.4f} Macro F1: {f1:.4f}")

    labels = sorted(set(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(pd.DataFrame(cm, index=labels, columns=labels).to_string())

    errors = cm.copy()
    np.fill_diagonal(errors, 0)
    error_list = []
    for i in range(len(labels)):
        for j in range(len(labels)):
            if errors[i, j]:
                error_list.append((errors[i, j], labels[i], labels[j]))

    # top 3 errors
    top_errors = sorted(error_list, reverse=True)[:3]
    for count, true, pred in top_errors:
        print(f"  {true} predicted as {pred}: {count} times")

    return accuracy

