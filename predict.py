import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
import warnings
import os

# Suppress specific warnings
warnings.filterwarnings('ignore', category=FutureWarning)


def add_target(group):
    """Add target variable (next game result) for each team."""
    group["target"] = group["won"].shift(-1)
    return group


def shift_col(team, col_name):
    """Shift a column by one for next game information."""
    next_col = team[col_name].shift(-1)
    return next_col


def add_col(df, col_name):
    """Add shifted column for each team."""
    return df.groupby("team", group_keys=False).apply(lambda x: shift_col(x, col_name))


def find_team_averages(team):
    """Calculate rolling 10-game averages for team stats."""
    rolling = team.rolling(10).mean()
    return rolling


def backtest(data, model, predictors, start=2, step=1):
    """Backtest model performance across seasons."""
    all_predictions = []
    
    seasons = sorted(data["season"].unique())
    
    for i in range(start, len(seasons), step):
        season = seasons[i]
        train = data[data["season"] < season]
        test = data[data["season"] == season]
        
        model.fit(train[predictors], train["target"])
        
        preds = model.predict(test[predictors])
        preds = pd.Series(preds, index=test.index)
        combined = pd.concat([test["target"], preds], axis=1)
        combined.columns = ["actual", "prediction"]
        
        all_predictions.append(combined)
    return pd.concat(all_predictions)


def main():
    """Main function to train and evaluate NBA game prediction model."""
    # Check if input file exists
    if not os.path.exists("nba_games.csv"):
        print("Error: nba_games.csv not found. Please run parse_data.py first.")
        return
    
    print("Loading data...")
    df = pd.read_csv("nba_games.csv", index_col=0)

    # Sort by date
    df = df.sort_values("date")
    df = df.reset_index(drop=True)

    # Remove duplicate columns
    del df["mp.1"]
    del df["mp_opp.1"]
    del df["index_opp"]

    # Add target variable (next game result)
    df = df.groupby("team", group_keys=False).apply(add_target)

    # Handle null targets (set to 2 for last game of each team)
    df.loc[pd.isnull(df["target"]), "target"] = 2
    df["target"] = df["target"].astype(int, errors="ignore")

    # Remove columns with null values
    nulls = pd.isnull(df).sum()
    nulls = nulls[nulls > 0]
    valid_columns = df.columns[~df.columns.isin(nulls.index)]
    df = df[valid_columns].copy()

    # Set up model and feature selection
    rr = RidgeClassifier(alpha=1)
    split = TimeSeriesSplit(n_splits=3)

    sfs = SequentialFeatureSelector(rr, 
                                    n_features_to_select=30, 
                                    direction="forward",
                                    cv=split,
                                    n_jobs=1
                                   )

    # Select and scale features
    removed_columns = ["season", "date", "won", "target", "team", "team_opp"]
    selected_columns = df.columns[~df.columns.isin(removed_columns)]

    scaler = MinMaxScaler()
    df[selected_columns] = scaler.fit_transform(df[selected_columns])

    # Fit feature selector
    print("Selecting initial features...")
    sfs.fit(df[selected_columns], df["target"])
    predictors = list(selected_columns[sfs.get_support()])
    print(f"Selected {len(predictors)} predictors")

    # Run initial backtest
    print("Running initial backtest...")
    predictions = backtest(df, rr, predictors)
    accuracy = accuracy_score(predictions["actual"], predictions["prediction"])
    print(f"Initial accuracy: {accuracy:.4f}")

    # Check home team win rate
    home_win_rate = df.groupby(["home"]).apply(lambda x: x[x["won"] == 1].shape[0] / x.shape[0])
    print(f"\nHome team win rate:\n{home_win_rate}")

    # Add rolling averages
    print("\nCalculating rolling averages...")
    df_rolling = df[list(selected_columns) + ["won", "team", "season"]]

    df_rolling = df_rolling.groupby(["team", "season"], group_keys=False).apply(find_team_averages)

    rolling_cols = [f"{col}_10" for col in df_rolling.columns]
    df_rolling.columns = rolling_cols
    df = pd.concat([df, df_rolling], axis=1)

    df = df.dropna()

    # Add next game info
    df["home_next"] = add_col(df, "home")
    df["team_opp_next"] = add_col(df, "team_opp")
    df["date_next"] = add_col(df, "date")

    # Merge with opponent rolling averages
    print("Merging with opponent data...")
    full = df.merge(df[rolling_cols + ["team_opp_next", "date_next", "team"]], 
                    left_on=["team", "date_next"], 
                    right_on=["team_opp_next", "date_next"])

    # Update removed columns
    removed_columns = list(full.columns[full.dtypes == "object"]) + removed_columns

    # Select features with rolling averages
    selected_columns = full.columns[~full.columns.isin(removed_columns)]
    print("Selecting features with rolling averages...")
    sfs.fit(full[selected_columns], full["target"])
    predictors = list(selected_columns[sfs.get_support()])
    print(f"Selected {len(predictors)} predictors with rolling averages")

    # Run final backtest
    print("Running final backtest...")
    predictions = backtest(full, rr, predictors)
    final_accuracy = accuracy_score(predictions["actual"], predictions["prediction"])
    print(f"Final accuracy: {final_accuracy:.4f}")
    print(f"\nImprovement: {final_accuracy - accuracy:.4f}")


if __name__ == "__main__":
    main()

