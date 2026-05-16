import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report


def main():
    # Reading data
    df = pd.read_csv("data/E0.csv")
    # pd.set_option("display.max_columns", None)
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%y", errors="coerce")

    df = df.sort_values("Date").reset_index(drop=True)

    # print(df.describe())
    # print("*" * 50)
    # print(df.head())
    # print("*" * 50)
    # df.info()
    # print("*" * 50)
    # print(df.dtypes)
    # print("*" * 50)
    # print(df.isna().sum())
    # print(df.columns)

    # https://www.football-data.co.uk/notes.txt
    # HomeTeam = Home Team
    # AwayTeam = Away Team
    # B365H = Bet365 home win odds
    # B365D = Bet365 draw odds
    # B365A = Bet365 away win odds

    home_g_avg = df.groupby("HomeTeam")["FTHG"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    home_c_avg = df.groupby("HomeTeam")["FTAG"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    away_g_avg = df.groupby("AwayTeam")["FTAG"].transform(
        lambda x: x.shift(1).expanding().mean()
    )
    away_c_avg = df.groupby("AwayTeam")["FTHG"].transform(
        lambda x: x.shift(1).expanding().mean()
    )

    X = pd.DataFrame(
        {
            "HomeTeam": df["HomeTeam"],
            "AwayTeam": df["AwayTeam"],
            "B365H": df["B365H"],
            "B365D": df["B365D"],
            "B365A": df["B365A"],
            "HomeGoalsAvg": home_g_avg,
            "AwayGoalsAvg": away_g_avg,
            "HomeConcededAvg": home_c_avg,
            "AwayConcededAvg": away_c_avg,
        }
    )

    target = "FTR"
    y = df[target].copy()

    valid_idx = (
        X[["HomeGoalsAvg", "AwayGoalsAvg", "HomeConcededAvg", "AwayConcededAvg"]]
        .dropna()
        .index
    )

    X = X.loc[valid_idx].reset_index(drop=True)
    y = y.loc[valid_idx].reset_index(drop=True)

    categorical_features = [
        "HomeTeam",
        "AwayTeam",
    ]

    numeric_features = [
        "B365H",
        "B365D",
        "B365A",
        "HomeGoalsAvg",
        "AwayGoalsAvg",
        "HomeConcededAvg",
        "AwayConcededAvg",
    ]

    # Encoding data
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(),
                categorical_features,
            ),
            (
                "num",
                StandardScaler(),
                numeric_features,
            ),
        ]
    )

    # Create a model
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )

    split_index = int(len(X) * 0.8)
    print(f"split index: {split_index}")
    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    # Training
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)
    # print(predictions)

    # Evaluate
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy}")

    print(df["FTR"].value_counts(normalize=True))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))


if __name__ == "__main__":
    main()
