"""Day-by-day calendar for the SYNTHETIC generator and the menu engine, 1 Apr 2024 to 31 Dec 2026.

    python synth_calendar.py            -> data/campus/calendar_full.csv

Each day gets a term state (term, changeover, break, summer_sem, winter_break), a special day
(exam, festival, holiday or blank) and a source:
    real     1 Apr to 30 Sep 2026, copied from data/campus/calendar.csv
    assumed  everything else. The back-cast years repeat the 2026 pattern; Oct to Dec 2026 and the
             odd semester of earlier years follow the usual IIT calendar shape. These are guesses,
             written down so they can be changed in one place (ASSUMED below).
"""
import argparse

import pandas as pd

from utils import resolve

START, END = "2024-04-01", "2026-12-31"

# month-day ranges for the assumed parts of the year (the even and summer parts copy 2026's real dates)
ASSUMED = {
    "odd_sem_term": ("07-28", "11-30"),
    "winter_break": ("12-06", "01-03"),
    "end_sem_exam": ("11-23", "12-05"),     # still term-like attendance, marked exam
    "mid_sem_exam_odd": ("09-21", "09-27"),
    "mid_sem_exam_even": ("02-23", "03-01"),
    "end_sem_exam_even": ("05-11", "05-22"),
}
# festivals (date -> name). Diwali dates are the real ones; whether students stay is assumed.
FESTIVALS = {
    "2024-08-15": "Independence Day", "2024-10-12": "Dussehra", "2024-11-01": "Diwali",
    "2025-01-26": "Republic Day", "2025-03-14": "Holi", "2025-08-15": "Independence Day",
    "2025-10-02": "Dussehra", "2025-10-21": "Diwali", "2026-01-26": "Republic Day",
    "2026-03-04": "Holi", "2026-08-15": "Independence Day", "2026-10-20": "Dussehra",
    "2026-11-08": "Diwali",
}
# days around Diwali when many students go home (attendance dip, assumed)
HOLIDAY_AROUND = {"Diwali": [-1, 1, 2]}


def _md(day):
    return day.strftime("%m-%d")


def _in(md, lo, hi):
    return lo <= md <= hi if lo <= hi else (md >= lo or md <= hi)


def build(real_path="data/campus/calendar.csv"):
    real = pd.read_csv(resolve(real_path))
    real_days = {}
    for r in real.itertuples():
        for d in pd.date_range(r.start, r.end):
            real_days[d.strftime("%Y-%m-%d")] = r.term
    # the real 2026 pattern by month-day, used for Apr-Jul of the back-cast years
    pattern = {d[5:]: t for d, t in real_days.items() if d[5:] < "07-28"}

    rows = []
    for d in pd.date_range(START, END):
        key, md = d.strftime("%Y-%m-%d"), _md(d)
        if key in real_days:
            state, source = real_days[key], "real"
        elif _in(md, *ASSUMED["winter_break"]):
            state, source = "winter_break", "assumed"
        elif _in(md, *ASSUMED["odd_sem_term"]) or _in(md, "12-01", "12-05"):
            state, source = "term", "assumed"
        elif md in pattern:
            state, source = pattern[md], "assumed"
        else:                       # 4 Jan to 31 Mar: even semester
            state, source = "term", "assumed"
        special = ""
        for name in ["mid_sem_exam_odd", "mid_sem_exam_even", "end_sem_exam", "end_sem_exam_even"]:
            if _in(md, *ASSUMED[name]) and state == "term":
                special = "exam"
        rows.append({"date": key, "term": state, "special_day": special, "festival": "", "source": source})
    cal = pd.DataFrame(rows).set_index("date")
    for day, name in FESTIVALS.items():
        if day in cal.index:
            cal.loc[day, ["special_day", "festival"]] = ["festival", name]
            for off in HOLIDAY_AROUND.get(name, []):
                k = (pd.Timestamp(day) + pd.Timedelta(days=off)).strftime("%Y-%m-%d")
                if k in cal.index and cal.loc[k, "special_day"] == "":
                    cal.loc[k, "special_day"] = "holiday"
    cal = cal.reset_index()
    cal["segment"] = pd.cut(pd.to_datetime(cal["date"]),
                            [pd.Timestamp("2000-01-01"), pd.Timestamp("2026-03-31"),
                             pd.Timestamp("2026-09-30"), pd.Timestamp("2100-01-01")],
                            labels=["backcast", "mirror", "extension"]).astype(str)
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/campus/calendar_full.csv")
    args = ap.parse_args()
    cal = build()
    cal.to_csv(resolve(args.out), index=False)
    print(cal.groupby(["segment", "term"]).size())


if __name__ == "__main__":
    main()
