import pandas as pd 
import numpy as np 
import seaborn as sns
import joblib 
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report
)

#1 Load the dataset
dataset_path = Path(__file__).resolve().with_name("titanic.csv")
if dataset_path.exists():
    df = pd.read_csv(dataset_path)
else:
    df = sns.load_dataset("titanic")

print("First 5 Records: ")
print(df.head())

#select features and target 

features = [
    "pclass", "sex", "age", "sibsp",
    "parch", "fare", "embarked"
]

X = df[features]
y = df["survived"]

print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(X.isnull().sum())

# 3. Identify Numerical and Categorical Features
numeric_features = ["pclass", "age", "sibsp", "parch", "fare"]
categorical_features = ["sex", "embarked"]

# 4. Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

# 6. Candidate Algorithms and Parameters
models = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000),
        {"model__C": [0.1, 1, 10]}
    ),

    "Decision Tree": (
        DecisionTreeClassifier(random_state=42),
        {
            "model__max_depth": [3, 5, 10, None],
            "model__min_samples_split": [2, 5, 10]
        }
    ),

    "Random Forest": (
        RandomForestClassifier(random_state=42),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [5, 10, None],
            "model__min_samples_split": [2, 5]
        }
    )
}

results = []
best_score = -1
best_model = None
best_name = ""

# 7. Train and Fine-Tune Models
for name, (algorithm, params) in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    grid = GridSearchCV(
        pipeline,
        params,
        cv=5,
        scoring="f1",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    model = grid.best_estimator_
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    results.append({
        "Algorithm": name,
        "CV F1": grid.best_score_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    print("\n", name)
    print("Best Parameters:", grid.best_params_)
    print("Classification Report:")
    print(classification_report(y_test, predictions))

    if grid.best_score_ > best_score:
        best_score = grid.best_score_
        best_model = model
        best_name = name

# 8. Compare Models
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(results_df.round(4).to_string(index=False))

# 9. Save Best Model
model_path = Path(__file__).resolve().with_name("titanic_model.pkl")
joblib.dump(best_model, model_path)

print("\nBest Model:", best_name)
print("Model saved successfully as titanic_model.pkl")
