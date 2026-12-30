"""Compare two classifiers on the UCI Adult income task."""
import argparse
from pathlib import Path
from time import perf_counter

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

COLUMNS = ("age workclass fnlwgt education education_num marital_status occupation "
           "relationship race gender capital_gain capital_loss hours_per_week native_country").split()


def load_data(folder):
    if (folder / "adult.data").exists():
        df = pd.read_csv(folder / "adult.data", names=COLUMNS + ["income"], skipinitialspace=True)
        labels = df.pop("income").map({"<=50K": 0, ">50K": 1})
        if labels.isna().any():
            raise ValueError("Expected binary income labels in adult.data")
        train, test, y, _ = train_test_split(df, labels, test_size=0.3, random_state=42)
    else:
        def read(name):
            return pd.read_csv(folder / name, names=COLUMNS, header=0, skipinitialspace=True)
        train, test = read("traindata.csv"), read("testdata.csv")
        y = pd.read_csv(folder / "trainlabel.txt", header=None)[0]
    return train.replace("?", "Unknown"), y, test.replace("?", "Unknown")


def encode(train, val, test, categories):
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(train[categories])

    def transform(frame):
        dummy = pd.DataFrame(encoder.transform(frame[categories]), index=frame.index,
                             columns=encoder.get_feature_names_out())
        return pd.concat([frame.drop(columns=categories), dummy], axis=1)

    return tuple(transform(frame) for frame in (train, val, test))


def run(folder, sweep):
    features, labels, test = load_data(folder)
    train, val, y, truth = train_test_split(features, labels, test_size=0.2, random_state=42)
    categories = train.select_dtypes(include="object").columns.tolist()
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    results = []

    def evaluate(name, model, frames, save=False, **kwargs):
        x, v, final = frames
        start = perf_counter()
        model.fit(x, y, **kwargs)
        seconds = perf_counter() - start
        pred = model.predict(v)
        results.append(dict(model=name, accuracy=accuracy_score(truth, pred),
                            f1=f1_score(truth, pred), auc=roc_auc_score(truth, model.predict_proba(v)[:, 1]),
                            fit_seconds=seconds))
        if save:
            importance = pd.Series(model.feature_importances_, index=x.columns).sort_values(ascending=False)
            importance.to_csv(out / f"{name}_importance.csv", header=["importance"])
            print(name, "top five features", *importance.head().index, sep=" / ")
            pd.Series(model.predict(final)).to_csv(out / f"{name}_testlabel.txt", index=False, header=False)

    def forest(trees=100, depth=15):
        return RandomForestClassifier(n_estimators=trees, max_depth=depth, random_state=42, n_jobs=-1)

    def boost(rate=0.05, depth=6, iterations=500, **kwargs):
        return CatBoostClassifier(iterations=iterations, learning_rate=rate, depth=depth,
                                  verbose=False, allow_writing_files=False, random_seed=0, **kwargs)

    encoded = encode(train, val, test, categories)
    raw = train, val, test
    evaluate("rf", forest(), encoded, save=True)
    evaluate("catboost", boost(iterations=1000, eval_metric="Accuracy"), raw, save=True,
             cat_features=categories, eval_set=(val, truth), early_stopping_rounds=50)
    if sweep:
        for trees, depth in [(50, 15), (200, 15), (100, 10), (100, 25)]:
            evaluate(f"rf_t{trees}_d{depth}", forest(trees, depth), encoded)
        for rate, depth in [(0.01, 6), (0.05, 6), (0.1, 6), (0.05, 4), (0.05, 10)]:
            evaluate(f"cb_lr{rate}_d{depth}", boost(rate, depth), raw, cat_features=categories)
    scores = pd.DataFrame(results)
    scores.to_csv(out / "validation.csv", index=False)
    print(scores.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--sweep", action="store_true", help="Run additional parameter comparisons")
    args = parser.parse_args()
    run(args.data, args.sweep)
