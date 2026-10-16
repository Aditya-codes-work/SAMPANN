"""Simple rules that turn trend flags into suggestions.

A persistent dish gets a swap with another same-class dish from the menu at that meal
(lowest waste index first). Repeat items like chapati only get a quantity note. A group
of dishes sharing a class can't be told apart, so it gets no swap.
"""
from served import norm


def suggest(flags, served, lookup, cfg):
    flags = flags.copy()
    repeat = {norm(x) for x in cfg["repeat_items"]}
    min_app = cfg["trends"]["min_appearances"]
    dish_class = dict(zip(served["dish"].map(norm), served["menu_class"]))
    history = {(norm(r.dish), r.slot): r for r in flags.itertuples()}

    texts = []
    for r in flags.itertuples():
        if r.trend == "insufficient":
            texts.append(f"Not enough history yet ({r.n_appearances} of {min_app} appearances needed).")
            continue
        if r.trend != "persistent":
            texts.append("")
            continue
        if ";" in r.dish:
            texts.append("Several dishes share one vision class here, so the wasted dish can't be "
                         "identified. Needs finer vision classes.")
            continue
        if norm(r.dish) in repeat:
            texts.append("Repeat item: review the quantity cooked or served, not the menu.")
            continue
        mc = dish_class.get(norm(r.dish))
        cands = lookup[(lookup["meal"] == r.slot) & (lookup["menu_class"] == mc)
                       & (lookup["key"] != norm(r.dish))]["dish"].drop_duplicates()
        scored, untested = [], []
        for c in cands:
            h = history.get((norm(c), r.slot))
            if h is not None and h.n_appearances >= min_app and h.trend in ("normal", "one-off"):
                scored.append((h.avg_waste_index, c))
            elif h is None or h.n_appearances < min_app:
                untested.append(c)
        if scored:
            idx, best = min(scored)
            texts.append(f"Consider swapping with {best} (same class, {r.slot}; waste index "
                         f"{idx:.2f} vs {r.avg_waste_index:.2f}).")
        elif untested:
            texts.append("Consider swapping with a same-class dish on the menu (no waste history yet): "
                         + ", ".join(sorted(untested)[:3]) + ".")
        else:
            texts.append("Persistently high; no same-class alternative on the current menu.")
    flags["suggestion"] = texts
    return flags
