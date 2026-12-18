"""Run the full project end to end: data -> SQL -> EDA -> model -> actions."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import eda
import generate_data
import model
import recommendations
import sql_analysis

if __name__ == "__main__":
    print("STEP 1/5  Generate synthetic data")
    generate_data.main()
    print("\nSTEP 2/5  SQL analysis (SQLite)")
    sql_analysis.main()
    print("\nSTEP 3/5  Exploratory data analysis")
    eda.main()
    print("\nSTEP 4/5  Churn model + revenue at risk")
    model.main()
    print("\nSTEP 5/5  Business recommendations")
    recommendations.main()
    print("\nDone. See README.md, outputs/metrics.json and outputs/business_recommendations.md")
