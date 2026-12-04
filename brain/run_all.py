"""Run the whole brain in order: clean, retrain, insights, next month's menu draft, paper tables.

    python run_all.py --data data/real
    python run_all.py --data data/synthetic/SYNTHETIC_six_months
"""
import argparse

import pandas as pd

import insights
import make_menu
import paper_tables
import retrain
from clean_data import load_and_clean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--month", help="month for the menu draft, default: the month after the data ends")
    args = ap.parse_args()

    print("1/4 retrain (cleans the data first)")
    retrain.retrain(args.data)
    print("2/4 insights")
    insights.run(args.data)
    last = load_and_clean(args.data)["production"]["date"].max()
    month = args.month or (pd.Timestamp(last).to_period("M") + 1).strftime("%Y-%m")
    print(f"3/4 menu draft for {month}")
    make_menu.make_draft(args.data, month)
    print("4/4 paper tables")
    paper_tables.build(args.data)


if __name__ == "__main__":
    main()
