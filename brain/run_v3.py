"""Rebuild everything for the v3 brain in one go (about 30-40 minutes on a laptop).

    python run_v3.py                 # all of it
    python run_v3.py --quick         # one seed, 20 random menus per week (about 8 minutes)

1. calendar_full.csv (real Apr-Sep 2026 + assumed rest)
2. calibration JSONs from data/campus (needs the converted export, kept local)
3. SYNTHETIC v3 data for every seed, plus the three stress scenarios on seed 7
4. validation: calibrate Apr-Jun, test on real Jul-Sep
5. menu engine in the simulator: optimised vs historical vs random weeks
6. loop replay 5 Oct -> 29 Nov on seed 7
7. the live plan: week of 30 Nov and the December month view (seed 7)
"""
import argparse
import subprocess
import sys

from utils import ROOT, load_config


def run(*args):
    print(">>", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = [str(s) for s in load_config()["synthetic_v3"]["seeds"]]
    if a.quick:
        seeds = seeds[:1]
    run("synth_calendar.py")
    run("synth_calibrate.py", "--window", "apr_jun")
    run("synth_calibrate.py", "--window", "apr_sep")
    run("synth_generate.py", "--seeds", *seeds)
    if not a.quick:
        for sc in ["attendance_minus20", "attendance_plus20", "festival_heavy"]:
            run("synth_generate.py", "--seeds", seeds[0], "--scenario", sc)
    run("synth_validate.py", "--seeds", *seeds)
    run("menu_sim.py", "evaluate", "--seeds", *seeds, "--n-random", "20" if a.quick else "100")
    run("menu_sim.py", "replay", "--data", f"data/synthetic/SYNTHETIC_v3_seed{seeds[0]}")
    run("menu_engine.py", "--data", f"data/synthetic/SYNTHETIC_v3_seed{seeds[0]}", "--start", "2026-11-30")
    run("menu_engine.py", "--data", f"data/synthetic/SYNTHETIC_v3_seed{seeds[0]}", "--month", "2026-12")
    print("done. Start the app: cd .. && python -m streamlit run app.py")


if __name__ == "__main__":
    main()
