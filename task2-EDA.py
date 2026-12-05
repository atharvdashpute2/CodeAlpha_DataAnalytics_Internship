
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

# ---------------------------------
# 1. File Configuration
# ---------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "books_dataset.csv"
OUTPUT_DIR = BASE_DIR / "output"
CHART_DIR = OUTPUT_DIR / "visualizations"

OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")


# ---------------------------------
# 2. Load Dataset
# ---------------------------------

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "books_dataset.csv not found! Copy it from Task 1 folder."
        )

    df = pd.read_csv(INPUT_FILE)

    print("Dataset loaded successfully!")

    return df


# ---------------------------------
# 3. Ask Meaningful Questions
# ---------------------------------

def ask_questions():

    print("\nQUESTIONS FOR ANALYSIS")

    questions = [
        "How many books are present?",
        "Are there missing values or duplicate records?",
        "Which ratings occur most frequently?",
        "What is the average book price?",
        "How are book prices distributed?",
        "Do higher-rated books have higher prices?",
        "Are there any price outliers?"
    ]

    for i, question in enumerate(questions, 1):
        print(f"{i}. {question}")


# ---------------------------------
# 4. Explore Dataset
# ---------------------------------

def explore_data(df):

    print("\nFIRST FIVE ROWS")
    print(df.head())

    print("\nDATASET SHAPE")
    print(df.shape)

    print("\nCOLUMN NAMES")
    print(df.columns.tolist())

    print("\nDATA TYPES")
    print(df.dtypes)

    print("\nDATASET INFORMATION")
    df.info()

    print("\nSTATISTICAL SUMMARY")
    print(df.describe(include="all"))


# ---------------------------------
# 5. Data Cleaning
# ---------------------------------

def clean_data(df):

    df = df.copy()

    df.columns = df.columns.str.strip()

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].astype("string").str.strip()

    # Remove duplicate rows
    duplicate_count = df.duplicated().sum()

    df = df.drop_duplicates()

    print("\nDuplicate rows removed:", duplicate_count)

    # Convert price into numeric format
    if "Price" in df.columns:

        df["Price"] = pd.to_numeric(
            df["Price"].astype(str).str.replace(
                r"[^0-9.]", "", regex=True
            ),
            errors="coerce"
        )

    # Convert ratings into numbers
    if "Rating" in df.columns:

        rating_map = {
            "One": 1,
            "Two": 2,
            "Three": 3,
            "Four": 4,
            "Five": 5
        }

        ratings = df["Rating"].astype(str).str.strip().str.title()

        df["Rating"] = ratings.map(rating_map)

        df["Rating"] = df["Rating"].fillna(
            pd.to_numeric(ratings, errors="coerce")
        )

    # Availability status
    if "Availability" in df.columns:

        df["Availability_Status"] = np.where(
            df["Availability"].astype(str).str.contains(
                "In stock", case=False, na=False
            ),
            "In Stock",
            "Other / Unknown"
        )

    print("\nMISSING VALUES")
    print(df.isnull().sum())

    return df


# ---------------------------------
# 6. Exploratory Data Analysis
# ---------------------------------

def analyze_data(df):

    print("\nEXPLORATORY DATA ANALYSIS")

    print("Total Records:", len(df))

    print("Total Columns:", len(df.columns))

    if "Title" in df.columns:
        print("Unique Books:", df["Title"].nunique())

    # Price Analysis
    if "Price" in df.columns:

        prices = df["Price"].dropna()

        if not prices.empty:

            print("\nPRICE ANALYSIS")

            print("Average Price:", prices.mean())

            print("Median Price:", prices.median())

            print("Minimum Price:", prices.min())

            print("Maximum Price:", prices.max())

            # Detect outliers using IQR
            q1 = prices.quantile(0.25)
            q3 = prices.quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            outliers = prices[
                (prices < lower) | (prices > upper)
            ]

            print("Price Outliers:", len(outliers))

    # Rating Analysis
    if "Rating" in df.columns:

        print("\nRATING DISTRIBUTION")

        print(df["Rating"].value_counts().sort_index())

    # Availability Analysis
    if "Availability_Status" in df.columns:

        print("\nAVAILABILITY")

        print(df["Availability_Status"].value_counts())

    # Correlation and hypothesis testing
    if {"Price", "Rating"}.issubset(df.columns):

        valid = df[["Price", "Rating"]].dropna()

        if len(valid) >= 3:

            correlation, p_value = stats.spearmanr(
                valid["Price"],
                valid["Rating"]
            )

            print("\nPRICE AND RATING CORRELATION")

            print("Correlation:", correlation)

            print("P-value:", p_value)

            if p_value < 0.05:
                print("Significant relationship detected.")
            else:
                print("No statistically significant relationship detected.")

            # Mann-Whitney hypothesis test
            high = valid.loc[
                valid["Rating"] >= 4, "Price"
            ]

            low = valid.loc[
                valid["Rating"] <= 2, "Price"
            ]

            print("\nHYPOTHESIS TEST")

            print("H0: Both groups have the same price distribution.")
            print("H1: Both groups have different price distributions.")

            if len(high) >= 2 and len(low) >= 2:

                u_stat, mw_p = stats.mannwhitneyu(
                    high,
                    low,
                    alternative="two-sided"
                )

                print("Mann-Whitney U:", u_stat)
                print("P-value:", mw_p)

                if mw_p < 0.05:
                    print("Reject H0.")
                else:
                    print("Fail to reject H0.")


# ---------------------------------
# 7. Data Visualization
# ---------------------------------

def create_visualizations(df):

    print("\nCREATING VISUALIZATIONS")

    # Price Distribution
    if "Price" in df.columns and df["Price"].notna().any():

        plt.figure(figsize=(9, 5))

        sns.histplot(
            df["Price"].dropna(),
            bins=25,
            kde=True
        )

        plt.title("Distribution of Book Prices")
        plt.xlabel("Price (£)")
        plt.ylabel("Number of Books")

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / "price_distribution.png",
            dpi=300
        )

        plt.close()

        # Price Boxplot
        plt.figure(figsize=(9, 4))

        sns.boxplot(x=df["Price"].dropna())

        plt.title("Book Price - Outlier Detection")
        plt.xlabel("Price (£)")

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / "price_boxplot.png",
            dpi=300
        )

        plt.close()

    # Rating Distribution
    if "Rating" in df.columns and df["Rating"].notna().any():

        counts = df["Rating"].value_counts().sort_index()

        plt.figure(figsize=(8, 5))

        sns.barplot(
            x=counts.index,
            y=counts.values
        )

        plt.title("Number of Books by Rating")
        plt.xlabel("Rating (Stars)")
        plt.ylabel("Number of Books")

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / "rating_distribution.png",
            dpi=300
        )

        plt.close()

    # Availability Chart
    if "Availability_Status" in df.columns:

        plt.figure(figsize=(7, 5))

        sns.countplot(
            data=df,
            x="Availability_Status"
        )

        plt.title("Book Availability")
        plt.xlabel("Availability")
        plt.ylabel("Number of Books")

        plt.tight_layout()

        plt.savefig(
            CHART_DIR / "availability.png",
            dpi=300
        )

        plt.close()

    # Price by Rating
    if {"Price", "Rating"}.issubset(df.columns):

        plot_df = df[["Price", "Rating"]].dropna()

        if not plot_df.empty:

            plt.figure(figsize=(9, 5))

            sns.boxplot(
                data=plot_df,
                x="Rating",
                y="Price"
            )

            plt.title("Book Price by Rating")
            plt.xlabel("Rating (Stars)")
            plt.ylabel("Price (£)")

            plt.tight_layout()

            plt.savefig(
                CHART_DIR / "price_by_rating.png",
                dpi=300
            )

            plt.close()

    print("All charts saved successfully!")


# ---------------------------------
# 8. Main Function
# ---------------------------------

def main():

    print("====================================")
    print(" CODEALPHA TASK 2 - EDA PROJECT")
    print("====================================")

    df = load_data()

    ask_questions()

    explore_data(df)

    cleaned_df = clean_data(df)

    # Save cleaned dataset
    cleaned_df.to_csv(
        OUTPUT_DIR / "cleaned_books_dataset.csv",
        index=False,
        encoding="utf-8-sig"
    )

    analyze_data(cleaned_df)

    create_visualizations(cleaned_df)

    print("\n====================================")
    print(" TASK 2 COMPLETED SUCCESSFULLY")
    print("====================================")

    print("Check the output folder for results.")


if __name__ == "__main__":
    main()
