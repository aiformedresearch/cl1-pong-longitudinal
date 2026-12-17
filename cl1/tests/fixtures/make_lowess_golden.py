# One-off generator, run by hand in a separate venv with statsmodels.
# statsmodels is not a dependency of cl1/: this script documents the
# provenance of lowess_golden_python.csv and the tests only read the csv.
#
# cl1.s04_neural._lowess_wls implements degree-1 weighted least squares,
# tricube weights, a span-bins window shifted (not shrunk) at the
# boundary, documented as MATLAB smooth(x, y, 5, 'lowess')'s own
# algorithm (Cleveland 1979 LOWESS). statsmodels.nonparametric's lowess
# is an independent third-party implementation of the same
# Cleveland 1979 method; with it=0 (no robustness iterations) and
# frac=5/n (a 5-point span) it is the documented equivalent used here in
# place of a MATLAB run.
#
# Run once, by hand:
#   cd cl1/tests/fixtures
#   python3 -m venv /tmp/lowess_venv && source /tmp/lowess_venv/bin/activate
#   pip install statsmodels pandas
#   python3 make_lowess_golden.py
import pandas as pd
import statsmodels
from statsmodels.nonparametric.smoothers_lowess import lowess

T = pd.read_csv("lowess_input.csv", comment="#")
out = []
for cid, g in T.groupby("case_id", sort=False):
    ys = lowess(
        g["y"].to_numpy(),
        g["x"].to_numpy(),
        frac=5.0 / len(g),
        it=0,
        delta=0.0,
        return_sorted=False,
    )
    out.append(g.assign(ys_ref=ys))
pd.concat(out).to_csv("lowess_golden_python.csv", index=False)
print("statsmodels", statsmodels.__version__)  # to note in the csv's header
