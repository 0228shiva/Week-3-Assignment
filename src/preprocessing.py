import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def split_and_build(df, target, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]

    # simple stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state
    )

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ])

    # fit once to extract feature names later
    preprocessor.fit(X_train)
    ohe = preprocessor.named_transformers_["cat"]
    cat_names = list(ohe.get_feature_names_out(cat_cols)) if cat_cols else []
    feature_names = cat_names + num_cols

    pipe = Pipeline([
        ("prep", preprocessor)
    ])

    # transformed data
    X_train_enc = pipe.transform(X_train)
    X_test_enc = pipe.transform(X_test)

    return X_train_enc, X_test_enc, y_train, y_test, preprocessor, feature_names
