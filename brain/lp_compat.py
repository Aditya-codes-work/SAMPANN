"""PuLP 2.x and 4.x differ: 4.x makes variables through the problem and ships no CBC solver.

requirements.txt pins pulp<3 (CBC included). These helpers keep the menu code working if someone
installs a newer PuLP anyway, and say clearly when no solver is available.
"""


def binary(pulp, prob, name):
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, cat="Binary")
    return pulp.LpVariable(name, cat="Binary")


def continuous(pulp, prob, name, low=0):
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, lowBound=low)
    return pulp.LpVariable(name, lowBound=low)


def solver(pulp, time_limit=None):
    makers = []
    if hasattr(pulp, "PULP_CBC_CMD"):
        makers.append(lambda: pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    if hasattr(pulp, "HiGHS"):
        makers.append(lambda: pulp.HiGHS(msg=False, timeLimit=time_limit))
    for make in makers:
        try:
            s = make()
            if s.available():
                return s
        except Exception:
            continue
    return None
