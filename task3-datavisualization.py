
"""
CodeAlpha Internship
Task 3: Data Visualization

Dataset: books_dataset.csv (Task 1 se)

Install:
pip install pandas numpy matplotlib seaborn

Run:
python task3_visualization.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = BASE_DIR / "books_dataset.csv"

OUTPUT_DIR = BASE_DIR / "output"

CHART_DIR = OUTPUT_DIR / "charts"

OUTPUT_DIR.mkdir(exist_ok=True)
CHART_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "books_dataset.csv not found! "
            "Copy the CSV file from Task 1 folder."
        )

    df = pd.read_csv(INPUT_FILE)

    df.columns = df.columns.str.strip()

    # Convert Price into numeric values
    if "Price" not in df.columns:
        raise ValueError("Price column not found in dataset.")

    df["Price"] = pd.to_numeric(
        df["Price"].astype(str).str.replace(
            r"[^0-9.]", "", regex=True
        ),
        errors="coerce"
    )

    # Convert Rating into numeric values
    if "Rating" in df.columns:

        rating_map = {
            "One": 1,
            "Two": 2,
            "Three": 3,
            "Four": 4,
            "Five": 5
        }

        rating_text = df["Rating"].astype(str).str.strip().str.title()

        mapped_rating = rating_text.map(rating_map)

        numeric_rating = pd.to_numeric(
            rating_text,
            errors="coerce"
        )

        df["Rating"] = mapped_rating.fillna(numeric_rating)

    # Create Availability Status
    if "Availability" in df.columns:

        df["Availability_Status"] = np.where(
            df["Availability"].astype(str).str.contains(
                "In stock",
                case=False,
                na=False
            ),
            "In Stock",
            "Other / Unknown"
        )

    df = df.drop_duplicates()

    df = df.dropna(subset=["Price"])

    if df.empty:
        raise ValueError("No valid price data found.")

    print("Dataset loaded successfully!")
    print("Total Books:", len(df))

    return df

# ==========================================
# 3. PRICE DISTRIBUTION - HISTOGRAM
# ==========================================

def price_distribution(df):

    plt.figure(figsize=(10, 6))

    sns.histplot(
        data=df,
        x="Price",
        bins=25,
        kde=True
    )

    plt.title(
        "Distribution of Book Prices",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Price (£)")
    plt.ylabel("Number of Books")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "price_distribution.png",
        dpi=300
    )

    plt.show()

    plt.close()

# ==========================================
# 4. RATING DISTRIBUTION - BAR CHART
# ==========================================

def rating_distribution(df):

    if "Rating" not in df.columns:
        print("Rating column not available.")
        return

    counts = df["Rating"].value_counts().sort_index()

    if counts.empty:
        print("No valid rating data.")
        return

    plt.figure(figsize=(9, 5))

    ax = sns.barplot(
        x=counts.index.astype(str),
        y=counts.values
    )

    ax.bar_label(ax.containers[0], padding=3)

    plt.title(
        "Number of Books by Rating",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Star Rating")
    plt.ylabel("Number of Books")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "rating_distribution.png",
        dpi=300
    )

    plt.show()

    plt.close()

# ==========================================
# 5. AVAILABILITY - PIE CHART
# ==========================================

def availability_chart(df):

    if "Availability_Status" not in df.columns:
        print("Availability data not available.")
        return

    counts = df["Availability_Status"].value_counts()

    if counts.empty:
        return

    plt.figure(figsize=(8, 6))

    plt.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title(
        "Book Availability",
        fontsize=16,
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "availability.png",
        dpi=300
    )

    plt.show()

    plt.close()

# ==========================================
# 6. PRICE BY RATING - BOX PLOT
# ==========================================

def price_by_rating(df):

    if "Rating" not in df.columns:
        return

    plot_data = df[["Price", "Rating"]].dropna()

    if plot_data.empty:
        return

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=plot_data,
        x="Rating",
        y="Price"
    )

    plt.title(
        "Book Price by Star Rating",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Star Rating")
    plt.ylabel("Price (£)")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "price_by_rating.png",
        dpi=300
    )

    plt.show()

    plt.close()

# ==========================================
# 7. TOP 10 EXPENSIVE BOOKS
# ==========================================

def top_expensive_books(df):

    if "Title" not in df.columns:
        print("Title column not available.")
        return

    top_books = df.nlargest(
        10,
        "Price"
    ).sort_values("Price")

    plt.figure(figsize=(11, 7))

    sns.barplot(
        data=top_books,
        x="Price",
        y="Title"
    )

    plt.title(
        "Top 10 Most Expensive Books",
        fontsize=16,
        fontweight="bold"
    )

    plt.xlabel("Price (£)")
    plt.ylabel("Book Title")

    plt.tight_layout()

    plt.savefig(
        CHART_DIR / "top_10_expensive_books.png",
        dpi=300
    )

    plt.show()

    plt.close()

# ==========================================
# 8. COMPLETE DATA VISUALIZATION DASHBOARD
# ==========================================

def create_dashboard(df):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 11)
    )

    fig.suptitle(
        "BOOK CATALOGUE DATA VISUALIZATION DASHBOARD",
        fontsize=19,
        fontweight="bold"
    )

    # Price Distribution
    sns.histplot(
        df["Price"],
        bins=25,
        kde=True,
        ax=axes[0, 0]
    )

    axes[0, 0].set_title("Book Price Distribution")
    axes[0, 0].set_xlabel("Price (£)")
    axes[0, 0].set_ylabel("Number of Books")

    # Rating Distribution
    if "Rating" in df.columns and df["Rating"].notna().any():

        rating_counts = df["Rating"].value_counts().sort_index()

        sns.barplot(
            x=rating_counts.index.astype(str),
            y=rating_counts.values,
            ax=axes[0, 1]
        )

        axes[0, 1].set_title("Books by Rating")
        axes[0, 1].set_xlabel("Star Rating")
        axes[0, 1].set_ylabel("Number of Books")

    else:
        axes[0, 1].text(
            0.5, 0.5,
            "Rating data unavailable",
            ha="center"
        )
        axes[0, 1].set_axis_off()

    # Availability
    if "Availability_Status" in df.columns:

        availability_counts = (
            df["Availability_Status"].value_counts()
        )

        axes[1, 0].pie(
            availability_counts.values,
            labels=availability_counts.index,
            autopct="%1.1f%%",
            startangle=90
        )

        axes[1, 0].set_title("Book Availability")

    else:
        axes[1, 0].text(
            0.5, 0.5,
            "Availability data unavailable",
            ha="center"
        )
        axes[1, 0].set_axis_off()

    # Price by Rating
    if "Rating" in df.columns:

        valid_data = df[["Price", "Rating"]].dropna()

        if not valid_data.empty:

            sns.boxplot(
                data=valid_data,
                x="Rating",
                y="Price",
                ax=axes[1, 1]
            )

            axes[1, 1].set_title("Price by Rating")
            axes[1, 1].set_xlabel("Star Rating")
            axes[1, 1].set_ylabel("Price (£)")

        else:
            axes[1, 1].text(
                0.5, 0.5,
                "Rating data unavailable",
                ha="center"
            )
            axes[1, 1].set_axis_off()

    else:
        axes[1, 1].set_axis_off()

    plt.tight_layout(rect=[0, 0, 1, 0.95])

    plt.savefig(
        CHART_DIR / "books_dashboard.png",
        dpi=300
    )

    plt.show()

    plt.close()

# ==========================================
# 9. GENERATE VISUALIZATION INSIGHTS
# ==========================================

def generate_insights(df):

    lines = []

    lines.append("CODEALPHA TASK 3 - DATA VISUALIZATION")
    lines.append("=" * 45)

    lines.append(f"Total Books: {len(df)}")

    lines.append(
        f"Average Price: £{df['Price'].mean():.2f}"
    )

    lines.append(
        f"Median Price: £{df['Price'].median():.2f}"
    )

    lines.append(
        f"Minimum Price: £{df['Price'].min():.2f}"
    )

    lines.append(
        f"Maximum Price: £{df['Price'].max():.2f}"
    )

    if "Rating" in df.columns and df["Rating"].notna().any():

        rating_counts = df["Rating"].value_counts().sort_index()

        lines.append("\nRating Distribution:")

        for rating, count in rating_counts.items():

            lines.append(
                f"{rating} Stars: {count} Books"
            )

    if "Availability_Status" in df.columns:

        lines.append("\nAvailability Distribution:")

        availability_counts = (
            df["Availability_Status"].value_counts()
        )

        for status, count in availability_counts.items():

            lines.append(
                f"{status}: {count} Books"
            )

    lines.append("\nVisualization Insights:")

    lines.append("1. Histogram displays book price distribution.")

    lines.append("2. Bar chart compares book ratings.")

    lines.append("3. Pie chart displays availability percentages.")

    lines.append("4. Box plot compares prices by rating.")

    lines.append("5. Top 10 chart shows expensive books.")

    report_path = OUTPUT_DIR / "visualization_insights.txt"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("Insights report generated!")

# ==========================================
# 10. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 50)

    print("CODEALPHA TASK 3 - DATA VISUALIZATION")

    print("=" * 50)

    # Load Dataset
    df = load_data()

    print("\nGenerating Visualizations...")

    # Generate Charts
    price_distribution(df)

    rating_distribution(df)

    availability_chart(df)

    price_by_rating(df)

    top_expensive_books(df)

    # Create Dashboard
    create_dashboard(df)

    # Generate Insights
    generate_insights(df)

    print("\n===================================")

    print("TASK 3 COMPLETED SUCCESSFULLY!")

    print("===================================")

    print("Charts Location:", CHART_DIR)

    print(
        "Insights Report:",
        OUTPUT_DIR / "visualization_insights.txt"
    )

if __name__ == "__main__":
    main()