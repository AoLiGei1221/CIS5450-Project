"""Predict Level I wages in H-1B LCA filings (CIS 5450, Fall 2026).

Linglan Yang, Haoqian Zhang, Tracy Xie and Xiaoguang Zhao.
Based on the implemented sections of CIS5450_H1B_Project11_18_2.ipynb.

Local:  python -m pip install -r requirements.txt
        python cis5450_h1b_project.py
Colab:  upload this script and requirements.txt to /content, then run
        %pip install -q -r /content/requirements.txt
        %run /content/cis5450_h1b_project.py

Place clean_final.parquet beside the script or pass --data-dir PATH. Colab also
recognizes the team's MyDrive/5450_data and MyDrive/5450_data/5450_data folders.
When both the supplied parquet and data/processed/clean_final.parquet exist,
the supplied file beside the script (or in --data-dir) takes precedence.
Place FY2021–25 Q2/Q3 workbooks in data/raw/DOL, election workbooks in
data/raw/FEC and the income ZIP in data/raw/BEA. Flat folders are also supported.
Existing yearly caches are reused.
"""

import argparse
import difflib
import os
import re
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, r2_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, TimeSeriesSplit, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "is_entry_level"
TASK = "classification"
TIME_COL = "fiscal_year"
GROUP_COL = None
SPLIT_STRATEGY = "time"
TEST_SIZE = 0.20
N_CV = 5


def notebook_shell():
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    return shell if getattr(shell, "kernel", None) is not None else None


def display(value):
    if notebook_shell() is None:
        print(value)
    else:
        from IPython.display import display as notebook_display
        notebook_display(value)


def finish_plot(path):
    figure = plt.gcf()
    figure.savefig(path, bbox_inches="tight")
    if notebook_shell() is not None:
        display(figure)
    plt.close(figure)


def data_paths(root):
    """Accept the project tree, its data directory, or the team's flat Drive folder."""
    nested = root / "data"
    data = nested if (nested / "raw").is_dir() or (nested / "processed").is_dir() else root
    raw = data / "raw" if (data / "raw").is_dir() else data
    return raw, data / "cache", data / "processed" / "clean_final.parquet"


def raw_file(raw, source, filename):
    grouped = raw / source / filename
    flat = raw / filename
    return flat if not grouped.is_file() and flat.is_file() else grouped


def has_project_data(root):
    raw, cache, processed = data_paths(root)
    return any(path.is_file() for path in (
        root / "clean_final.parquet", processed,
        raw_file(raw, "DOL", "LCA_Disclosure_Data_FY2021_Q2.xlsx"),
        raw_file(raw, "DOL", "LCA_Disclosure_Data_FY2021_Q3.xlsx"),
        raw / "lca_fy2021_full.parquet", cache / "lca_fy2021_full.parquet",
    ))


def resolve_data_dir(requested):
    script_dir = Path(__file__).resolve().parent
    shell = notebook_shell()
    in_colab = bool(os.environ.get("COLAB_RELEASE_TAG")) or (
        shell is not None and type(shell).__module__.startswith("google.colab")
    )
    drive_root = Path("/content/drive")
    if requested is not None:
        root = requested.expanduser().resolve()
        if not in_colab or not root.is_relative_to(drive_root):
            return root
    else:
        if has_project_data(script_dir) or not in_colab:
            return script_dir
        uploads = Path("/content")
        if has_project_data(uploads):
            return uploads

    if not (drive_root / "MyDrive").is_dir():
        if shell is None:
            raise FileNotFoundError(
                "Google Drive is not mounted. Run %run /content/cis5450_h1b_project.py "
                "in a Colab cell to mount it, or pass --data-dir with your uploaded files."
            )
        from google.colab import drive
        drive.mount(str(drive_root))
    if requested is not None:
        return root
    team_dir = drive_root / "MyDrive" / "5450_data"
    for folder in (team_dir / "5450_data", team_dir):
        if has_project_data(folder):
            return folder
    return team_dir


def load_data(root, rebuild):
    raw, cache, processed = data_paths(root)
    if not rebuild:
        for parquet in (root / "clean_final.parquet", processed):
            if parquet.is_file():
                print(f"Reading {parquet}", flush=True)
                return pd.read_parquet(parquet)
    if not has_project_data(root):
        raise FileNotFoundError(
            f"No H-1B data found in {root}. Place clean_final.parquet there, "
            "or use --data-dir to select the folder containing your data."
        )
    print(f"Rebuilding from {raw} (yearly caches in {cache})", flush=True)
    data = rebuild_clean(raw, cache)
    processed.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=processed.parent, suffix=".parquet", delete=False) as f:
        temp_path = Path(f.name)
    try:
        data.to_parquet(temp_path, index=False)
        temp_path.replace(processed)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Saved {processed}", flush=True)
    return data


# ---------- Splitting & cross-validation ----------
def split_data(df, target=None, strategy=None, group_col=None, time_col=None,
               test_size=None, seed=SEED):
    target = target or TARGET; strategy = strategy or SPLIT_STRATEGY
    group_col = group_col or GROUP_COL; time_col = time_col or TIME_COL
    test_size = test_size or TEST_SIZE
    if strategy == "time":                                   # train on the past, test on the future
        df = df.sort_values(time_col).reset_index(drop=True)
        cut = int(len(df) * (1 - test_size))
        train, test = df.iloc[:cut], df.iloc[cut:]
    elif strategy == "group":                                # same entity never appears in both sets
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        tr, te = next(gss.split(df, groups=df[group_col]))
        train, test = df.iloc[tr], df.iloc[te]
    elif strategy == "stratified":
        train, test = train_test_split(df, test_size=test_size, stratify=df[target], random_state=seed)
    else:
        train, test = train_test_split(df, test_size=test_size, random_state=seed)
    return train.copy(), test.copy()

def get_cv(strategy=None, n_splits=N_CV, seed=SEED):
    """CV splitter matching the outer split strategy. For 'group', pass groups=... to .fit()."""
    strategy = strategy or SPLIT_STRATEGY
    if strategy == "time":       return TimeSeriesSplit(n_splits=n_splits)
    if strategy == "group":      return GroupKFold(n_splits=n_splits)
    if strategy == "stratified": return StratifiedKFold(n_splits, shuffle=True, random_state=seed)
    return KFold(n_splits, shuffle=True, random_state=seed)

# ---------- Pipelines (all fitting happens inside CV folds => no leakage) ----------
def build_preprocessor(num_cols, cat_cols, scale=True):
    num_steps = [("imp", SimpleImputer(strategy="median"))]          # medians learned from TRAIN only
    if scale: num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), list(num_cols)),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), list(cat_cols)),
    ])

def make_pipe(model, preprocessor, smote=False):
    """preprocessor -> (optional SMOTE, applied to training folds only) -> model"""
    prep = clone(preprocessor)
    if smote:
        from imblearn.pipeline import Pipeline as ImbPipeline
        from imblearn.over_sampling import SMOTE
        return ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=SEED)), ("model", model)])
    return Pipeline([("prep", prep), ("model", model)])

# ---------- Evaluation (train AND test, so over/underfitting is visible) ----------
RESULTS = []

def _scores(task, y_true, y_pred, y_score=None):
    if task == "classification":
        out = dict(accuracy=accuracy_score(y_true, y_pred),
                   precision=precision_score(y_true, y_pred, zero_division=0, average="binary" if len(np.unique(y_true)) == 2 else "macro"),
                   recall=recall_score(y_true, y_pred, zero_division=0, average="binary" if len(np.unique(y_true)) == 2 else "macro"),
                   f1=f1_score(y_true, y_pred, zero_division=0, average="binary" if len(np.unique(y_true)) == 2 else "macro"))
        if y_score is not None and len(np.unique(y_true)) == 2:
            out["roc_auc"] = roc_auc_score(y_true, y_score)
            out["pr_auc"] = average_precision_score(y_true, y_score)
        return out
    return dict(rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
                mae=mean_absolute_error(y_true, y_pred), r2=r2_score(y_true, y_pred))

def _score_vec(fitted, X, task):
    if task != "classification": return None
    if hasattr(fitted, "predict_proba"):
        p = fitted.predict_proba(X)
        return p[:, 1] if p.shape[1] == 2 else None
    if hasattr(fitted, "decision_function"):
        d = fitted.decision_function(X)
        return d if d.ndim == 1 else None
    return None

def evaluate_model(name, fitted, X_train, y_train, X_test, y_test, cv_score=None, notes="", task=None):
    """Computes train + test metrics, appends one row to RESULTS, returns the row."""
    task = task or TASK
    row = {"model": name, "cv_score": cv_score, "notes": notes}
    for tag, X, y in (("train", X_train, y_train), ("test", X_test, y_test)):
        pred = fitted.predict(X)
        for k, v in _scores(task, y, pred, _score_vec(fitted, X, task)).items():
            row[f"{tag}_{k}"] = v
    RESULTS[:] = [r for r in RESULTS if r["model"] != name] + [row]
    return row

def results_table(sort_by=None):
    df = pd.DataFrame(RESULTS).set_index("model")
    if sort_by and sort_by in df: df = df.sort_values(sort_by, ascending=(TASK == "regression" and "r2" not in sort_by))
    return df.round(4)

# ---------- Simulation-based inference (course topic: hypothesis testing + bootstrapping) ----------
def _prep_groups(values, is_group1, strata):
    v = np.asarray(values, float); g = np.asarray(is_group1, bool)
    s = np.zeros(len(v), int) if strata is None else pd.factorize(np.asarray(strata))[0]
    idx = [np.where(s == k)[0] for k in np.unique(s)]
    idx = [ix for ix in idx if g[ix].any() and (~g[ix]).any()]       # need both groups inside the stratum
    return v, g, idx

def _stat(v, g, idx):
    return float(np.mean([v[ix][g[ix]].mean() - v[ix][~g[ix]].mean() for ix in idx]))

def permutation_test_diff(values, is_group1, strata=None, n_iter=5000, alternative="greater", seed=SEED):
    """H0: group label is exchangeable (within strata). Statistic: mean difference (group1 - group0),
    averaged over strata. alternative in {'greater','less','two-sided'}. Returns observed, p-value, null dist."""
    rng = np.random.default_rng(seed)
    v, g, idx = _prep_groups(values, is_group1, strata)
    obs = _stat(v, g, idx)
    null = np.empty(n_iter)
    for i in range(n_iter):
        gp = g.copy()
        for ix in idx: gp[ix] = rng.permutation(g[ix])
        null[i] = _stat(v, gp, idx)
    if alternative == "greater":   p = (1 + np.sum(null >= obs)) / (n_iter + 1)
    elif alternative == "less":    p = (1 + np.sum(null <= obs)) / (n_iter + 1)
    else:                          p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_iter + 1)
    return dict(observed=obs, p_value=float(p), null=null)

def bootstrap_ci_diff(values, is_group1, strata=None, n_boot=2000, alpha=0.05, seed=SEED):
    """Percentile bootstrap CI for the same statistic (resampling rows within each stratum)."""
    rng = np.random.default_rng(seed)
    v, g, idx = _prep_groups(values, is_group1, strata)
    stats = []
    for _ in range(n_boot):
        diffs = []
        for ix in idx:
            take = rng.choice(ix, size=len(ix), replace=True)
            gt, vt = g[take], v[take]
            if gt.any() and (~gt).any(): diffs.append(vt[gt].mean() - vt[~gt].mean())
        stats.append(np.mean(diffs))
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)

def paired_permutation_test(loss_a, loss_b, n_iter=5000, alternative="greater", seed=SEED, chunk=200):
    """Do two models differ on the SAME test rows? loss_* = per-row loss (0/1 error or squared error).
    H0: swapping model A/B predictions on any row is equally likely (sign-flip null on the paired differences).
    alternative='greater' tests 'A has HIGHER loss than B' (i.e., B is better)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    obs = d.mean(); null = []
    for start in range(0, n_iter, chunk):
        m = min(chunk, n_iter - start)
        signs = rng.choice([-1.0, 1.0], size=(m, len(d)))
        null.append((signs * d).mean(axis=1))
    null = np.concatenate(null)
    if alternative == "greater": p = (1 + np.sum(null >= obs)) / (n_iter + 1)
    elif alternative == "less":  p = (1 + np.sum(null <= obs)) / (n_iter + 1)
    else:                        p = (1 + np.sum(np.abs(null) >= abs(obs))) / (n_iter + 1)
    return dict(observed=float(obs), p_value=float(p), null=null)

def plot_null(res, title, xlabel="test statistic under H0"):
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(res["null"], bins=40, color="#9bb7d4", edgecolor="white")
    ax.axvline(res["observed"], color="crimson", lw=2, label=f"observed = {res['observed']:.4f}\np = {res['p_value']:.4f}")
    ax.set(title=title, xlabel=xlabel, ylabel="count"); ax.legend(); plt.tight_layout(); plt.show()

# ---------- Small data-quality helpers ----------
def iqr_outlier_summary(df, cols, k=1.5):
    rows = []
    for c in cols:
        q1, q3 = df[c].quantile([.25, .75]); iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        n = int(((df[c] < lo) | (df[c] > hi)).sum())
        rows.append({"column": c, "lower_fence": lo, "upper_fence": hi, "n_outliers": n, "pct": 100 * n / len(df)})
    return pd.DataFrame(rows).set_index("column").round(3)

def missing_summary(df):
    m = df.isna().mean().mul(100).round(2)
    return pd.DataFrame({"pct_missing": m, "dtype": df.dtypes.astype(str), "n_unique": df.nunique()}).sort_values("pct_missing", ascending=False)

def normalize_name(s):
    """Lower-case, strip punctuation and collapse whitespace (a Regex use-case for entity linking)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(s).lower())).strip()

def link_entities(left_names, right_names, cutoff=0.85):
    """String-label entity linking: map each name in `left_names` to the closest name in `right_names` (or None)."""
    right_norm = {normalize_name(r): r for r in right_names}
    out = {}
    for l in left_names:
        m = difflib.get_close_matches(normalize_name(l), list(right_norm), n=1, cutoff=cutoff)
        out[l] = right_norm[m[0]] if m else None
    return out


def rebuild_clean(raw_dir, cache_dir):
    """Rebuild the FY2021–25 LCA, FEC election and BEA state-income joins."""
    import re
    import zipfile
    from pathlib import Path
    from tempfile import NamedTemporaryFile

    import duckdb
    from rapidfuzz import fuzz, process

    raw_dir, cache_dir = Path(raw_dir), Path(cache_dir)
    RAW_POLITICAL_2020 = raw_file(raw_dir, "FEC", "federalelections2020.xlsx")
    RAW_POLITICAL_2024 = raw_file(raw_dir, "FEC", "2024presgeresults.xlsx")
    RAW_INCOME_ZIP = raw_file(raw_dir, "BEA", "SAINC GDPpc.zip")

    LCA_YEARS = [2021, 2022, 2023, 2024, 2025]
    # WAGE_RATE_OF_PAY_TO removed: 67% null in FY2021 Q1, not useful
    LCA_KEEP = [
        "CASE_NUMBER",
        "CASE_STATUS",
        "DECISION_DATE",
        "JOB_TITLE",
        "SOC_CODE",
        "FULL_TIME_POSITION",
        "BEGIN_DATE",
        "NEW_EMPLOYMENT",
        "EMPLOYER_NAME",
        "EMPLOYER_STATE",
        "WAGE_RATE_OF_PAY_FROM",
        "WAGE_UNIT_OF_PAY",
        "PREVAILING_WAGE",
        "PW_UNIT_OF_PAY",
        "PW_WAGE_LEVEL",
        "WORKSITE_STATE",
    ]

    _US_STATES = {
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
        "DC",
    }

    def load_lca_year(fy):
        """Load March–June certified H-1B cases from the Q2 and Q3 disclosures."""
        filename = f"lca_fy{fy}_full.parquet"
        for directory in (cache_dir, raw_dir):
            if (directory / filename).is_file():
                return pd.read_parquet(directory / filename)
        quarters = []
        for q in [2, 3]:
            path = raw_file(raw_dir, "DOL", f"LCA_Disclosure_Data_FY{fy}_Q{q}.xlsx")
            if not path.exists():
                print(f"  FY{fy} Q{q}: missing workbook {path}, skipping quarter.")
                continue
            print(f"  FY{fy} Q{q}: reading {path.name} ...", end=" ", flush=True)
            df_q = pd.read_excel(
                path,
                engine="calamine",
                dtype=str,
                usecols=lambda col: str(col).strip().upper() in {*LCA_KEEP, "VISA_CLASS"},
            )
            df_q.columns = [str(c).strip().upper() for c in df_q.columns]
            # 1. Keep exact H-1B only (exclude H-1B1 Chile/Singapore, E-3 Australian)
            if "VISA_CLASS" in df_q.columns:
                df_q = df_q[df_q["VISA_CLASS"].str.strip().str.upper() == "H-1B"]
            df_q = df_q[[c for c in LCA_KEEP if c in df_q.columns]].copy()
            # 2. Keep Certified only (remove Withdrawn, Certified-Withdrawn, Denied)
            df_q = df_q[df_q["CASE_STATUS"].str.strip().str.upper() == "CERTIFIED"]
            # 3. Wage must be valid: non-null and > 0
            df_q["WAGE_RATE_OF_PAY_FROM"] = pd.to_numeric(df_q["WAGE_RATE_OF_PAY_FROM"], errors="coerce")
            df_q = df_q[df_q["WAGE_RATE_OF_PAY_FROM"].notna() & (df_q["WAGE_RATE_OF_PAY_FROM"] > 0)]
            # 4. Drop rows missing key fields
            df_q = df_q.dropna(
                subset=["EMPLOYER_NAME", "EMPLOYER_STATE", "SOC_CODE", "WORKSITE_STATE", "PW_WAGE_LEVEL"]
            )
            # 5. Keep US 50 states + DC only (remove territories: PR, GU, VI, etc.)
            df_q = df_q[df_q["WORKSITE_STATE"].str.strip().str.upper().isin(_US_STATES)]
            # 6. Keep only DECISION_DATE in March–June (H-1B cap season for new grads)
            df_q["DECISION_DATE"] = pd.to_datetime(df_q["DECISION_DATE"], errors="coerce")
            df_q = df_q[df_q["DECISION_DATE"].dt.month.between(3, 6)]
            # 7. Deduplicate within quarter
            df_q = df_q.drop_duplicates(subset=["CASE_NUMBER"], keep="first")
            print(f"{len(df_q):,} rows")
            quarters.append(df_q)
        if not quarters:
            raise FileNotFoundError(f"No Q2/Q3 workbooks or annual cache for FY{fy} in {raw_dir}")
        df = pd.concat(quarters, ignore_index=True)
        # 7. Cross-quarter dedup (amended petition may appear in multiple quarters)
        before = len(df)
        df = df.drop_duplicates(subset=["CASE_NUMBER"], keep="first")
        removed = before - len(df)
        if removed > 0:
            print(f"  FY{fy}: cross-quarter dedup removed {removed:,} rows")
        df["FY"] = fy
        if len(quarters) < 2:
            print(f"  FY{fy}: only one quarter loaded; skipping annual cache write.")
            return df
        print(f"  FY{fy} total: {len(df):,} rows -> saving cache.")
        cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache_dir, suffix=".parquet", delete=False) as temp:
            temp_path = Path(temp.name)
        try:
            df.to_parquet(temp_path, index=False)
            temp_path.replace(cache_dir / filename)
        finally:
            temp_path.unlink(missing_ok=True)
        return df

    df = pd.concat([load_lca_year(fy) for fy in LCA_YEARS], ignore_index=True)
    print("raw LCA rows:", f"{len(df):,}", "| columns:", df.shape[1])
    print(df.groupby("FY").size().rename("rows").to_string())

    log = []  # (step, rows_before, rows_after)

    def step(name, before, after):
        log.append({"step": name, "before": before, "after": after, "dropped": before - after})
        print(f"{name:<55} {before:>9,} -> {after:>9,}")

    # 1) Program: keep H-1B only. The H-1B1 (Chile/Singapore) and E-3 (Australia) programs use other visas and other nationalities.
    # VISA_CLASS already filtered to H-1B in load_lca_year(); column not retained.
    # Skipping redundant filter here.

    # 2) Duplicates: CASE_NUMBER is the unique ID of a case.
    n0 = len(df)
    df = df.drop_duplicates("CASE_NUMBER", keep="last")
    step("drop duplicate CASE_NUMBER", n0, len(df))

    # 3) Dates (Excel dates can arrive as text or as Excel serial numbers)
    def parse_date(s):
        d = pd.to_datetime(s, errors="coerce")
        miss = d.isna() & s.notna()
        if miss.any():
            d[miss] = pd.to_datetime(
                pd.to_numeric(s[miss], errors="coerce"), unit="D", origin="1899-12-30", errors="coerce"
            )
        return d

    for c in ("RECEIVED_DATE", "DECISION_DATE", "BEGIN_DATE"):
        if c in df.columns:
            df[c.lower()] = parse_date(df[c])
    _date_cols = [c for c in ["received_date", "decision_date", "begin_date"] if c in df.columns]
    print("unparseable dates (share):", df[_date_cols].isna().mean().round(4).to_dict())

    # 4) Wages -> annual dollars. Units differ across rows (year / hour / week / ...), so we convert before any comparison.
    print(
        "wage units:", df["WAGE_UNIT_OF_PAY"].str.strip().str.lower().value_counts(dropna=False).to_dict()
    )
    print(
        "prevailing-wage units:",
        df["PW_UNIT_OF_PAY"].str.strip().str.lower().value_counts(dropna=False).to_dict(),
    )
    UNIT_TO_YEAR = {"year": 1, "hour": 2080, "week": 52, "bi-weekly": 26, "month": 12}

    def annualize(amount, unit):
        a = pd.to_numeric(amount.astype(str).str.replace(r"[,$ ]", "", regex=True), errors="coerce")
        return a * unit.astype(str).str.strip().str.lower().map(UNIT_TO_YEAR)

    df["offered_wage_annual"] = annualize(df["WAGE_RATE_OF_PAY_FROM"], df["WAGE_UNIT_OF_PAY"])
    df["pw_annual"] = annualize(df["PREVAILING_WAGE"], df["PW_UNIT_OF_PAY"])
    # Implausible values (typos, wrong units) become missing; the rows stay because wages are NOT model features (see 1.5).
    bad = lambda s: (s < 15_000) | (s > 3_000_000)
    print(
        "implausible offered wage:",
        int(bad(df["offered_wage_annual"]).sum()),
        "| implausible prevailing wage:",
        int(bad(df["pw_annual"]).sum()),
    )
    df.loc[bad(df["offered_wage_annual"]), "offered_wage_annual"] = np.nan
    df.loc[bad(df["pw_annual"]), "pw_annual"] = np.nan
    df["wage_ratio"] = (
        df["offered_wage_annual"] / df["pw_annual"]
    )  # descriptive EDA only (circular with the target)
    display(iqr_outlier_summary(df, ["offered_wage_annual", "pw_annual", "wage_ratio"]))

    # 5) Occupation, location, industry, flags (Regex-based standardization)
    df["soc_code"] = (
        df["SOC_CODE"].astype(str).str.extract(r"(\d{2}-\d{4})", expand=False)
    )  # "15-1252.00" -> "15-1252"
    if "SOC_TITLE" in df.columns:
        df["soc_title"] = df["SOC_TITLE"].astype(str).str.strip().str.title()
    df["soc_major"] = df["soc_code"].str[:2]
    df["worksite_state"] = (
        df["WORKSITE_STATE"]
        .astype(str)
        .str.strip()
        .str.upper()
        .where(lambda s: s.str.fullmatch(r"[A-Z]{2}"))
    )
    df["employer_state"] = (
        df["EMPLOYER_STATE"]
        .astype(str)
        .str.strip()
        .str.upper()
        .where(lambda s: s.str.fullmatch(r"[A-Z]{2}"))
    )
    if "WORKSITE_CITY" in df.columns:
        df["worksite_city"] = df["WORKSITE_CITY"].astype(str).str.strip().str.title()
    if "EMPLOYER_CITY" in df.columns:
        df["employer_city"] = df["EMPLOYER_CITY"].astype(str).str.strip().str.title()
    if "WORKSITE_POSTAL_CODE" in df.columns:
        df["worksite_zip5"] = df["WORKSITE_POSTAL_CODE"].astype(str).str.extract(r"(\d{5})", expand=False)
    if "NAICS_CODE" in df.columns:
        df["naics_code"] = df["NAICS_CODE"].astype(str).str.extract(r"(\d{2,6})", expand=False)
        df["naics_sector"] = df["naics_code"].str[:2]
    df["full_time"] = (
        df["FULL_TIME_POSITION"].astype(str).str.strip().str.upper().str[:1].map({"Y": 1, "N": 0})
    )
    yes_no = lambda s: (
        s.astype(str).str.strip().str.upper().str[:1].map({"Y": 1, "N": 0})
    )  # values are "Yes"/"No" (or Y/N)
    if "H_1B_DEPENDENT" in df.columns:
        df["h1b_dependent"] = yes_no(df["H_1B_DEPENDENT"])  # not available in FY2021 -> missing
    if "WILLFUL_VIOLATOR" in df.columns:
        df["willful_violator"] = yes_no(df["WILLFUL_VIOLATOR"])
    for src, dst in (
        ("TOTAL_WORKER_POSITIONS", "total_worker_positions"),
        ("NEW_EMPLOYMENT", "new_employment"),
        ("CONTINUED_EMPLOYMENT", "continued_employment"),
        ("CHANGE_PREVIOUS_EMPLOYMENT", "change_previous_employment"),
        ("NEW_CONCURRENT_EMPLOYMENT", "new_concurrent_employment"),
        ("CHANGE_EMPLOYER", "change_employer"),
        ("AMENDED_PETITION", "amended_petition"),
    ):
        if src in df.columns:
            df[dst] = pd.to_numeric(df[src], errors="coerce")
    df["fiscal_year"] = df["FY"].astype(int)
    df["case_status"] = df["CASE_STATUS"].astype(str).str.strip()
    df["job_title"] = df["JOB_TITLE"].astype(str).str.strip().str.title()
    df["pw_wage_level"] = (
        df["PW_WAGE_LEVEL"].astype(str).str.strip() if "PW_WAGE_LEVEL" in df.columns else None
    )

    # Job family: collapse ~hundreds of thousands of free-text job titles into a few meaningful groups (first matching pattern wins).
    JOB_FAMILY_PATTERNS = [
        (
            "data / ML",
            r"data scien|machine learning|\bml\b|\bai\b|data engineer|data analy|analytics|business intelligence|\bbi\b",
        ),
        (
            "software",
            r"software|developer|programmer|full stack|front.?end|back.?end|devops|web |mobile|\bsde\b|cloud|application",
        ),
        ("engineer (other)", r"engineer"),
        ("research / academic", r"research|scientist|postdoc|professor|lecturer|faculty|fellow"),
        ("finance / accounting", r"financ|account|audit|actuar|tax |economist|investment|banking|risk"),
        (
            "consulting / business",
            r"consult|business analyst|project manager|product manager|program manager|manager|director|strategy|operations",
        ),
        ("health", r"physician|doctor|nurse|pharmac|clinical|medical|dentist|therap"),
        ("design / marketing", r"design|marketing|market research|content|creative"),
        ("education", r"teacher|instructor|education"),
    ]

    def job_family(title):
        t = str(title).lower()
        for name, pat in JOB_FAMILY_PATTERNS:
            if re.search(pat, t):
                return name
        return "other"

    df["job_family"] = df["job_title"].map(job_family)
    print(df["job_family"].value_counts(normalize=True).round(3).to_string())

    # 7) Outlier clipping on numeric columns that will enter the model (IQR method).
    # Wages are excluded — they are descriptive only (not model features, see 1.5).
    # Position-count columns have heavy right skew; we clip rather than drop to preserve other fields.
    # Placeholder columns for fields removed from LCA_KEEP (set to None to keep downstream cells intact)
    _optional_cols = [
        "soc_title",
        "worksite_city",
        "worksite_zip5",
        "employer_city",
        "naics_code",
        "naics_sector",
        "h1b_dependent",
        "willful_violator",
        "total_worker_positions",
        "continued_employment",
        "change_previous_employment",
        "new_concurrent_employment",
        "change_employer",
        "amended_petition",
    ]
    for _c in _optional_cols:
        if _c not in df.columns:
            df[_c] = None

    # 6) Target variable: entry-level (PW_WAGE_LEVEL == Level I) vs non-entry-level
    valid_levels = {
        "Level I": 1,
        "i": 1,
        "I": 1,
        "Level II": 0,
        "II": 0,
        "ii": 0,
        "Level III": 0,
        "III": 0,
        "iii": 0,
        "Level IV": 0,
        "IV": 0,
        "iv": 0,
    }
    df["pw_wage_level_clean"] = (
        df["PW_WAGE_LEVEL"].str.strip().str.title().str.replace(r"\bLevel\b\s*", "Level ", regex=True)
    )
    df["is_entry_level"] = df["PW_WAGE_LEVEL"].str.strip().map(lambda x: valid_levels.get(x, None))
    before = len(df)
    df = df.dropna(subset=["is_entry_level"])
    df["is_entry_level"] = df["is_entry_level"].astype(int)
    step("target_label_drop", before, len(df))

    # 7) IQR outlier clipping for numeric model features
    # Clipping (not deletion) keeps every row while bounding extreme values.
    CLIP_COLS = [
        c
        for c in [
            "total_worker_positions",
            "new_employment",
            "continued_employment",
            "change_previous_employment",
            "new_concurrent_employment",
            "change_employer",
        ]
        if c in df.columns
    ]

    for col in CLIP_COLS:
        s = df[col].dropna()
        if len(s) == 0:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        df[col] = df[col].clip(lower=lo, upper=hi)

    # --- Cleaning summary ---
    print(f"Final shape: {df.shape}  |  entry-level share: {df['is_entry_level'].mean():.1%}")
    print("\nCleaning log:")
    for entry in log:
        print(
            f"  {entry['step']:38s}  before={entry['before']:>7,}  after={entry['after']:>7,}  dropped={entry['dropped']:>7,}"
        )

    LEGAL_SUFFIX = r"\b(incorporated|inc|llc|l l c|ltd|limited|corp|corporation|co|company|lp|llp|plc|pllc|pc|na|the)\b"
    LINK_THRESHOLD = 95

    def clean_employer(name):
        s = str(name).lower().replace("&", " and ")
        s = re.sub(r"[^a-z0-9 ]+", " ", s)
        s2 = re.sub(r"\s+", " ", re.sub(LEGAL_SUFFIX, " ", s)).strip()
        return s2 if s2 else re.sub(r"\s+", " ", s).strip()

    def link_employer_names(counts, threshold=LINK_THRESHOLD, max_block=6000):
        """counts: Series (index = cleaned name, value = number of cases). Returns dict cleaned name -> canonical name."""
        names = counts.index.to_list()
        parent = {n: n for n in names}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        digits = {
            n: tuple(re.findall(r"\d+", n)) for n in names
        }  # "school district 38" and "school district 518" are different employers
        first = pd.Series(names).str.split().str[0].fillna("")
        for _, grp in pd.Series(names).groupby(first.values):
            grp = grp.tolist()
            if len(grp) < 2:
                continue
            if len(grp) > max_block:  # very common first words ("american"): block by first two words
                sub = pd.Series(grp).str.split().str[:2].str.join(" ")
                groups = [g.tolist() for _, g in pd.Series(grp).groupby(sub.values)]
            else:
                groups = [grp]
            for g in groups:
                if len(g) < 2:
                    continue
                sim = process.cdist(g, g, scorer=fuzz.token_sort_ratio, dtype=np.uint8, workers=-1)
                ii, jj = np.where(np.triu(sim >= threshold, 1))
                for i, j in zip(ii, jj):
                    if digits[g[i]] != digits[g[j]]:  # never merge names whose numbers differ
                        continue
                    ri, rj = find(g[i]), find(g[j])
                    if ri != rj:
                        parent[rj] = ri
        comp = pd.Series({n: find(n) for n in names})
        canon = counts.groupby(comp).idxmax()  # most frequent spelling in each cluster
        return {n: canon[comp[n]] for n in names}

    df["employer_clean"] = df["EMPLOYER_NAME"].map(clean_employer)
    counts = df["employer_clean"].value_counts()
    mapping = link_employer_names(counts)
    df["employer_key"] = df["employer_clean"].map(mapping)

    n_raw, n_clean, n_key = (
        df["EMPLOYER_NAME"].nunique(),
        df["employer_clean"].nunique(),
        df["employer_key"].nunique(),
    )
    print(
        f"distinct employers: raw {n_raw:,} -> after regex {n_clean:,} -> after fuzzy linking {n_key:,}"
    )
    clusters = pd.Series(mapping).groupby(pd.Series(mapping)).size()
    print(
        "clusters with more than one spelling:",
        int((clusters > 1).sum()),
        "| largest cluster:",
        int(clusters.max()),
    )

    # Manual precision check: 30 random merged clusters (a human reads these and confirms they are the same employer).
    by_canon = (
        pd.Series(mapping).index.to_series().groupby(pd.Series(mapping).values).apply(list)
    )  # canonical name -> all spellings
    multi = by_canon[by_canon.map(len) > 1]
    print("30 random merged clusters (spellings joined by ' | '):")
    for k, members in multi.sample(min(30, len(multi)), random_state=42).items():
        print("  ", " | ".join(members)[:170])
    print("\nLargest clusters (check for over-merging):")
    for k, members in multi.sort_values(key=lambda x: x.map(len), ascending=False).head(8).items():
        print(f"{len(members):>4}  ", " | ".join(members)[:200])
    print("\nTop 15 employers by number of H-1B LCA cases (all years):")
    display(df["employer_key"].value_counts().head(15).rename("cases").to_frame())

    FLAT_COLS = [
        "case_number",
        "fiscal_year",
        "employer_key",
        "soc_code",
        "soc_title",
        "case_status",
        "job_title",
        "job_family",
        "decision_date",
        "begin_date",
        "employer_state",
        "employer_city",
        "worksite_state",
        "worksite_city",
        "worksite_zip5",
        "naics_code",
        "naics_sector",
        "full_time",
        "h1b_dependent",
        "willful_violator",
        "total_worker_positions",
        "new_employment",
        "continued_employment",
        "change_previous_employment",
        "new_concurrent_employment",
        "change_employer",
        "amended_petition",
        "offered_wage_annual",
        "pw_annual",
        "wage_ratio",
        "pw_wage_level",
        "is_entry_level",
    ]
    df["case_number"] = df["CASE_NUMBER"].astype(str).str.strip()
    flat = df[
        FLAT_COLS
    ]  # lower-case names only (DuckDB is case-insensitive, so no clashes with the raw columns)
    n_flat = len(df)
    del df

    # ============================================================
    # 3.7a  Political-color feature  (FEC presidential results)
    # ============================================================

    def _load_election(path):
        """Read the state totals from the official FEC workbook for each election."""
        if path.name.lower() == "federalelections2020.xlsx":
            votes = pd.read_excel(
                path,
                engine="openpyxl",
                sheet_name="3. Table 2 Electoral & Pop Vote",
                header=None,
                skiprows=4,
                usecols="A,D:E",
                names=["state", "dem_votes", "rep_votes"],
            )

            votes["state"] = votes["state"].astype("string").str.strip().str.rstrip("*")
            votes = votes.loc[votes["state"].isin(_US_STATES)].copy()

            cols = ["dem_votes", "rep_votes"]
            votes[cols] = votes[cols].apply(pd.to_numeric, errors="coerce")

            assert set(votes["state"]) == _US_STATES, "2020 state coverage is incomplete"
            assert votes["state"].is_unique, "Duplicate state rows"
            assert votes[cols].notna().all().all(), "Missing vote totals"
            assert votes["rep_votes"].ne(votes["dem_votes"]).all(), "Unexpected tie"

            votes["color"] = np.where(votes["rep_votes"] > votes["dem_votes"], "red", "blue")
            print("2020 state counts:", votes["color"].value_counts().to_dict())
            return dict(zip(votes["state"], votes["color"]))

        if path.name.lower() == "2024presgeresults.xlsx":
            votes = pd.read_excel(
                path,
                engine="openpyxl",
                sheet_name="OFFICIAL 2024 PRES GE RESULTS",
                usecols=["STATE", "TRUMP", "HARRIS"],
                dtype=str,
            )
            votes["STATE"] = votes["STATE"].str.strip().str.upper()
            votes = votes.loc[votes["STATE"].isin(_US_STATES)].copy()

            for col in ["TRUMP", "HARRIS"]:
                votes[col] = pd.to_numeric(
                    votes[col].str.strip().str.replace(",", "", regex=False),
                    errors="coerce",
                )

            assert set(votes["STATE"]) == _US_STATES, "Incomplete state coverage"
            assert votes["STATE"].is_unique, "Duplicate state rows"
            assert votes[["TRUMP", "HARRIS"]].notna().all().all(), "Missing vote totals"
            assert votes["TRUMP"].ne(votes["HARRIS"]).all(), "Unexpected tie"

            votes["color"] = np.where(votes["TRUMP"] > votes["HARRIS"], "red", "blue")
            print("2024 state counts:", votes["color"].value_counts().to_dict())
            return dict(zip(votes["STATE"], votes["color"]))

    # Load both elections (gracefully skip if the file is missing)
    color_map = {}  # (state, fiscal_year) -> political color
    for path, years in [(RAW_POLITICAL_2020, [2021, 2022, 2023, 2024]), (RAW_POLITICAL_2024, [2025])]:
        if path.exists():
            try:
                m = _load_election(path)
                for fy in years:
                    for st, col in m.items():
                        color_map[(st, fy)] = col
            except Exception as e:
                print(f"  Warning: could not load {path.name}: {e}")
        else:
            print(f"  Missing file (skipped): {path}  — state_political_color will be NaN for FY {years}")

    # Build state_political table as a DataFrame (for DuckDB registration)
    pol_rows = [
        {"state_code": st, "fiscal_year": fy, "state_political_color": col}
        for (st, fy), col in color_map.items()
    ]
    df_political = (
        pd.DataFrame(pol_rows)
        if pol_rows
        else pd.DataFrame(columns=["state_code", "fiscal_year", "state_political_color"])
    )
    print(f"state_political table: {len(df_political)} rows")
    display(df_political.head())

    # 3.7b  Per-capita income feature  (BEA SAINC1)
    # ============================================================
    def _load_bea_income(zip_path):
        """
        Load BEA SAINC1 state personal per-capita income from the downloaded ZIP.
        The ZIP contains one or more CSV files; we look for the file whose name
        suggests per-capita income (contains 'SAINC' or 'GDPpc' or 'percapita').

        BEA format (wide): columns = GeoFIPS, GeoName, Region, TableName,
        ComponentName, Unit, Multiplier, 2010, 2011, ..., 2024
        We melt to long form and keep only the per-capita personal income series.
        """
        if not zip_path.exists():
            print(f"  Missing file (skipped): {zip_path}  — state_per_capita_income will be NaN")
            return pd.DataFrame(columns=["state_code", "fiscal_year", "state_per_capita_income"])

        with zipfile.ZipFile(zip_path) as z:
            csv_names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            # pick the most relevant CSV
            target = next(
                (
                    n
                    for n in csv_names
                    if any(k in n.upper() for k in ("SAINC1", "PERCAP", "GDPPC", "PCINC"))
                ),
                csv_names[0] if csv_names else None,
            )
            if target is None:
                print("  ZIP contains no CSV files:", z.namelist())
                return pd.DataFrame(columns=["state_code", "fiscal_year", "state_per_capita_income"])
            print(f"  Reading BEA file: {target}")
            raw = pd.read_csv(z.open(target), dtype=str, encoding_errors="replace")

        raw.columns = raw.columns.str.strip().str.upper()
        # Detect geographic identifier (GeoName or similar)
        geo_col = next((c for c in raw.columns if "GEONAME" in c or "AREA" in c), None)
        fips_col = next((c for c in raw.columns if "FIPS" in c or "GEOFIPS" in c), None)

        # Identify year columns (4-digit numbers)
        year_cols = [c for c in raw.columns if c.isdigit() and 2000 <= int(c) <= 2030]

        if not year_cols:
            print("  Could not identify year columns. Columns:", list(raw.columns))
            return pd.DataFrame(columns=["state_code", "fiscal_year", "state_per_capita_income"])

        # Filter rows: keep per-capita personal income series
        # BEA labels this series as "Per capita personal income" or similar

        ### revised part from Linglan
        keep = raw.loc[
            raw["LINECODE"].str.strip().eq("3")
            & raw["DESCRIPTION"]
            .str.strip()
            .str.lower()
            .str.startswith("per capita personal income", na=False)
        ].copy()

        # Build a state abbreviation lookup from GeoFIPS or GeoName
        # BEA state FIPS: "01000" = Alabama, ..., "56000" = Wyoming; "00000" = US total
        # We map state FIPS to 2-letter abbreviations
        FIPS2ABBR = {
            "01": "AL",
            "02": "AK",
            "04": "AZ",
            "05": "AR",
            "06": "CA",
            "08": "CO",
            "09": "CT",
            "10": "DE",
            "11": "DC",
            "12": "FL",
            "13": "GA",
            "15": "HI",
            "16": "ID",
            "17": "IL",
            "18": "IN",
            "19": "IA",
            "20": "KS",
            "21": "KY",
            "22": "LA",
            "23": "ME",
            "24": "MD",
            "25": "MA",
            "26": "MI",
            "27": "MN",
            "28": "MS",
            "29": "MO",
            "30": "MT",
            "31": "NE",
            "32": "NV",
            "33": "NH",
            "34": "NJ",
            "35": "NM",
            "36": "NY",
            "37": "NC",
            "38": "ND",
            "39": "OH",
            "40": "OK",
            "41": "OR",
            "42": "PA",
            "44": "RI",
            "45": "SC",
            "46": "SD",
            "47": "TN",
            "48": "TX",
            "49": "UT",
            "50": "VT",
            "51": "VA",
            "53": "WA",
            "54": "WV",
            "55": "WI",
            "56": "WY",
        }

        if fips_col:
            ### revised part from Linglan
            keep["_state"] = (
                keep[fips_col]
                .str.strip()
                .str.strip('"')
                .str.extract(r"^(\d{2})000$", expand=False)
                .map(FIPS2ABBR)
            )

        elif geo_col:
            # Try to map state names to abbreviations
            STATE_NAME2ABBR = {
                "alabama": "AL",
                "alaska": "AK",
                "arizona": "AZ",
                "arkansas": "AR",
                "california": "CA",
                "colorado": "CO",
                "connecticut": "CT",
                "delaware": "DE",
                "district of columbia": "DC",
                "florida": "FL",
                "georgia": "GA",
                "hawaii": "HI",
                "idaho": "ID",
                "illinois": "IL",
                "indiana": "IN",
                "iowa": "IA",
                "kansas": "KS",
                "kentucky": "KY",
                "louisiana": "LA",
                "maine": "ME",
                "maryland": "MD",
                "massachusetts": "MA",
                "michigan": "MI",
                "minnesota": "MN",
                "mississippi": "MS",
                "missouri": "MO",
                "montana": "MT",
                "nebraska": "NE",
                "nevada": "NV",
                "new hampshire": "NH",
                "new jersey": "NJ",
                "new mexico": "NM",
                "new york": "NY",
                "north carolina": "NC",
                "north dakota": "ND",
                "ohio": "OH",
                "oklahoma": "OK",
                "oregon": "OR",
                "pennsylvania": "PA",
                "rhode island": "RI",
                "south carolina": "SC",
                "south dakota": "SD",
                "tennessee": "TN",
                "texas": "TX",
                "utah": "UT",
                "vermont": "VT",
                "virginia": "VA",
                "washington": "WA",
                "west virginia": "WV",
                "wisconsin": "WI",
                "wyoming": "WY",
            }
            keep["_state"] = keep[geo_col].astype(str).str.strip().str.lower().map(STATE_NAME2ABBR)
        else:
            print("  Cannot identify geographic column. Columns:", list(raw.columns))
            return pd.DataFrame(columns=["state_code", "fiscal_year", "state_per_capita_income"])

        keep = keep[keep["_state"].notna()].copy()

        # Melt to long form
        melt = keep.melt(
            id_vars=["_state"], value_vars=year_cols, var_name="cal_year", value_name="income"
        )
        melt["cal_year"] = melt["cal_year"].astype(int)
        melt["income"] = pd.to_numeric(
            melt["income"].astype(str).str.replace(r"[,$\s]", "", regex=True), errors="coerce"
        )
        melt = melt.dropna(subset=["income"]).drop_duplicates(subset=["_state", "cal_year"])

        # Map calendar year -> fiscal year
        # BEA income for year Y is used for the fiscal year that covers most of that calendar year.
        # FY2021 (Oct2020-Sep2021) -> 2020 income; ...; FY2025 -> 2024 income
        FY2INCOME_YEAR = {2021: 2020, 2022: 2021, 2023: 2022, 2024: 2023, 2025: 2024}
        rows = []
        for fy, cy in FY2INCOME_YEAR.items():
            sub = melt[melt["cal_year"] == cy][["_state", "income"]].copy()
            sub["fiscal_year"] = fy
            rows.append(sub)
        df_inc = pd.concat(rows, ignore_index=True).rename(
            columns={"_state": "state_code", "income": "state_per_capita_income"}
        )
        df_inc = df_inc[["state_code", "fiscal_year", "state_per_capita_income"]]
        print(
            f"state_income table: {len(df_inc)} rows | "
            f"years covered: {sorted(df_inc['fiscal_year'].unique())} | "
            f"income range: ${df_inc['state_per_capita_income'].min():,.0f} – ${df_inc['state_per_capita_income'].max():,.0f}"
        )
        return df_inc

    df_income = _load_bea_income(RAW_INCOME_ZIP)
    display(df_income.head())

    with duckdb.connect() as con:
        con.register("flat", flat)
        con.execute("""
        CREATE TABLE employer AS
        SELECT ROW_NUMBER() OVER (ORDER BY employer_key) AS employer_id, employer_key AS employer_name
        FROM (SELECT DISTINCT employer_key FROM flat)
        """)
        con.execute("""
        CREATE TABLE occupation AS
        SELECT soc_code, arg_max(soc_title, n) AS soc_title, substr(soc_code, 1, 2) AS soc_major
        FROM (SELECT soc_code, soc_title, COUNT(*) AS n FROM flat GROUP BY soc_code, soc_title)
        GROUP BY soc_code
        """)
        con.execute("""
        CREATE TABLE lca_case AS
        SELECT f.case_number, f.fiscal_year, e.employer_id, f.soc_code, f.case_status, f.job_title, f.job_family,
               f.decision_date, f.begin_date,
               f.employer_state, f.employer_city, f.worksite_state, f.worksite_city, f.worksite_zip5,
               f.naics_code, f.naics_sector, f.full_time, f.h1b_dependent, f.willful_violator,
               f.total_worker_positions, f.new_employment, f.continued_employment, f.change_previous_employment,
               f.new_concurrent_employment, f.change_employer, f.amended_petition,
               f.offered_wage_annual, f.pw_annual, f.wage_ratio, f.pw_wage_level, f.is_entry_level
        FROM flat f
        JOIN employer e ON f.employer_key = e.employer_name
        """)
        con.unregister("flat")
        del flat
        n_case = con.execute("SELECT COUNT(*) FROM lca_case").fetchall()[0][0]
        con.execute("""
        CREATE VIEW analysis_base AS
        SELECT c.*, e.employer_name, o.soc_title, o.soc_major
        FROM lca_case c
        JOIN employer   e ON c.employer_id = e.employer_id
        LEFT JOIN occupation o ON c.soc_code = o.soc_code
        """)
        n_before = con.execute("SELECT COUNT(*) FROM analysis_base").fetchall()[0][0]
        print(f"flat {n_flat:,} -> lca_case {n_case:,} -> analysis {n_before:,}")
        assert n_flat == n_case == n_before, "Dimension joins changed the number of cases"
        print(
            "employers:",
            con.execute("SELECT COUNT(*) FROM employer").fetchall()[0][0],
            "| occupations:",
            con.execute("SELECT COUNT(*) FROM occupation").fetchall()[0][0],
        )

        # 3.7c  LEFT JOIN political and economic features onto analysis
        # ============================================================

        con.register("df_political", df_political)
        con.register("df_income", df_income)

        # Create the two dimension tables in DuckDB
        con.execute("""
        CREATE OR REPLACE TABLE state_political AS
        SELECT CAST(state_code AS VARCHAR) AS state_code, fiscal_year, CAST(state_political_color AS VARCHAR) AS state_political_color
        FROM df_political
        """)
        con.execute("""
        CREATE OR REPLACE TABLE state_income AS
        SELECT CAST(state_code AS VARCHAR) AS state_code, fiscal_year, CAST(state_per_capita_income AS DOUBLE) AS state_per_capita_income
        FROM df_income
        """)

        analysis_final = con.execute("""
        SELECT
            a.*,
            sp.state_political_color,
            si.state_per_capita_income
        FROM analysis_base a
        LEFT JOIN state_political sp
               ON a.worksite_state = sp.state_code
              AND a.fiscal_year    = sp.fiscal_year
        LEFT JOIN state_income si
               ON a.worksite_state = si.state_code
              AND a.fiscal_year    = si.fiscal_year
        """).df()

        n_after = len(analysis_final)
        assert n_before == n_after, (
            f"LEFT JOIN changed the row count: {n_before:,} -> {n_after:,}. "
            "Check for duplicate keys in state_political or state_income tables."
        )
        print(f"Rows before JOIN: {n_before:,}  |  after JOIN: {n_after:,}  ✓ (no fan-out)")
        print("state_political_color distribution:")
        print(analysis_final["state_political_color"].value_counts(dropna=False).to_string())
        print("\nstate_per_capita_income summary:")
        print(analysis_final["state_per_capita_income"].describe().round(0).to_string())
        pct_pol_missing = analysis_final["state_political_color"].isna().mean() * 100
        pct_inc_missing = analysis_final["state_per_capita_income"].isna().mean() * 100
        print(
            f"\nMissing state_political_color: {pct_pol_missing:.2f}%  |  "
            f"state_per_capita_income: {pct_inc_missing:.2f}%  (imputed in Part 7)"
        )

    MIN_ROWS = 50_000
    assert len(analysis_final) >= MIN_ROWS, (
        f"Only {len(analysis_final):,} rows after cleaning; the project needs >= {MIN_ROWS:,}."
    )
    assert analysis_final["case_number"].is_unique and analysis_final["is_entry_level"].isin([0, 1]).all()
    print(
        f"{len(analysis_final):,} rows x {analysis_final.shape[1]} columns after cleaning  (requirement: {MIN_ROWS:,})"
    )
    print("rows per fiscal year:", analysis_final["fiscal_year"].value_counts().sort_index().to_dict())
    print(
        "entry-level share by fiscal year:",
        analysis_final.groupby("fiscal_year")["is_entry_level"].mean().round(3).to_dict(),
    )
    print(
        "distinct employers:",
        analysis_final["employer_id"].nunique(),
        "| worksite states:",
        analysis_final["worksite_state"].nunique(),
        "| SOC codes:",
        analysis_final["soc_code"].nunique(),
    )
    return analysis_final


def run_analysis(df, output_dir):
    """Run the notebook's EDA, feature engineering and logistic regression analysis."""
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, log_loss

    print("Dataset shape:", df.shape)

    print("\nExternal features missing rates:")
    for col in ["state_political_color", "state_per_capita_income"]:
        print(col, round(df[col].isna().mean() * 100, 2), "%")

    display(df.head())

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nDescriptive statistics:")
    display(df.describe(include="all").T)

    # 4.2 Target distribution

    target_counts = df["is_entry_level"].value_counts().sort_index()
    target_percent = (
        df["is_entry_level"]
        .value_counts(normalize=True)
        .sort_index() * 100
    )

    print("Target counts:")
    print(target_counts)

    print("\nTarget percentages:")
    print(target_percent.round(2))

    # Plot class distribution
    fig, ax = plt.subplots(figsize=(7, 4))

    target_percent.plot(kind="bar", ax=ax)

    ax.set_title("Distribution of Wage Level Classification")
    ax.set_xlabel("Wage Level")
    ax.set_ylabel("Percentage of Filings (%)")
    ax.set_xticklabels(["Levels II-IV", "Level I"], rotation=0)

    plt.tight_layout()
    finish_plot(output_dir / "target_distribution.png")

    # 4.3 Feature Distributions and Outliers


    # Select meaningful numeric features
    num_cols = ["new_employment", "state_per_capita_income"]

    # 1. Descriptive statistics
    print("Numeric Feature Summary:")
    display(df[num_cols].describe().T.round(2))

    # 2. Plot feature distributions
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, col in zip(axes, num_cols):
        values = df[col].dropna()

        ax.hist(values, bins=30, edgecolor="white")
        ax.set_title(col.replace("_", " ").title())
        ax.set_xlabel(col)
        ax.set_ylabel("Number of Filings")

    plt.tight_layout()
    finish_plot(output_dir / "numeric_distributions.png")

    # 3. IQR outlier analysis
    outlier_results = []

    for col in num_cols:
        values = df[col].dropna()

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        n_outliers = ((values < lower) | (values > upper)).sum()

        outlier_results.append({
            "Feature": col,
            "Lower Bound": lower,
            "Upper Bound": upper,
            "Outlier Count": n_outliers,
            "Outlier %": n_outliers / len(values) * 100
        })

    outlier_summary = pd.DataFrame(outlier_results)

    print("IQR Outlier Summary:")
    display(outlier_summary.round(2))

    # 4.4 Features vs. Target
    # EDA: Wage Level I Share by Job Family


    # Calculate sample size and Level I share for each job family
    job_summary = (
        df.groupby("job_family")
        .agg(
            total_filings=("is_entry_level", "size"),
            level1_share=("is_entry_level", "mean")
        )
        .reset_index()
    )

    # Convert proportions to percentages
    job_summary["level1_share"] *= 100

    # Sort by Level I share
    job_summary = job_summary.sort_values(
        "level1_share",
        ascending=False
    )

    print("Level I Share by Job Family:")
    display(job_summary.round(2))

    # Keep groups with at least 1,000 filings
    plot_data = job_summary[
        job_summary["total_filings"] >= 1000
    ].sort_values("level1_share")

    # Calculate the overall Level I share
    overall_share = df["is_entry_level"].mean() * 100

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        plot_data["job_family"],
        plot_data["level1_share"]
    )

    # Overall average reference line
    ax.axvline(
        overall_share,
        color="gray",
        linestyle="--",
        label=f"Overall: {overall_share:.1f}%"
    )

    ax.set_title("Wage Level I Share by Job Family")
    ax.set_xlabel("Level I Filings (%)")
    ax.set_ylabel("Job Family")
    ax.legend()

    plt.tight_layout()
    finish_plot(output_dir / "level_i_by_job_family.png")

    # Compare Level I share by full-time status

    full_time_summary = (
        df.groupby("full_time")
        .agg(
            total_filings=("is_entry_level", "size"),
            level1_share=("is_entry_level", "mean")
        )
        .reset_index()
    )

    full_time_summary["level1_share"] *= 100

    display(full_time_summary.round(2))

    # 4.5 Correlation / Collinearity

    # Select meaningful numeric predictors
    feature_cols = ["full_time", "new_employment", "state_per_capita_income"]
    target_col = "is_entry_level"

    # 1. Calculate correlation matrix
    corr = df[feature_cols + [target_col]].corr()
    print("Correlation Matrix:")
    display(corr.round(3))

    # 2. Plot correlation heatmap
    fig, ax = plt.subplots(figsize=(8, 6))

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax
    )

    ax.set_title("Correlation Matrix of Numeric Features")
    plt.tight_layout()
    finish_plot(output_dir / "correlation_matrix.png")

    # 3. Identify highly correlated predictor pairs
    feature_corr = corr.loc[feature_cols, feature_cols].abs()
    upper = feature_corr.where(
        np.triu(np.ones(feature_corr.shape), k=1).astype(bool)
    )
    high_corr = upper.stack()
    high_corr = high_corr[high_corr > 0.85]

    print("\nHighly Correlated Predictor Pairs (|r| > 0.85):")
    if high_corr.empty:
        print("No highly correlated predictor pairs found.")
    else:
        display(high_corr)

    # EDA 1: Level I Share by Fiscal Year

    year_summary = (
        df.groupby("fiscal_year")
        .agg(
            total_filings=("is_entry_level", "size"),
            level1_share=("is_entry_level", "mean")
        )
        .reset_index()
    )

    year_summary["level1_share"] *= 100

    print("Level I Share by Fiscal Year:")
    display(year_summary.round(2))

    # Plot yearly trend
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(
        year_summary["fiscal_year"],
        year_summary["level1_share"],
        marker="o",
        linewidth=2
    )

    ax.set_title("Wage Level I Share by Fiscal Year")
    ax.set_xlabel("Fiscal Year")
    ax.set_ylabel("Level I Filings (%)")
    ax.set_xticks(year_summary["fiscal_year"])
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    finish_plot(output_dir / "level_i_by_fiscal_year.png")

    # 4.6 Geography Analysis: Level I Share by Worksite State

    # 1. Calculate Level I share for each state
    state_summary = (
        df.groupby("worksite_state")
        .agg(
            total_filings=("is_entry_level", "size"),
            level1_share=("is_entry_level", "mean")
        )
        .reset_index()
    )

    # Convert proportion to percentage
    state_summary["level1_share"] *= 100

    # 2. Select the 10 states with the most filings
    top_states = (
        state_summary
        .sort_values("total_filings", ascending=False)
        .head(10)
        .sort_values("level1_share")
    )

    print("Top 10 States by Filing Volume:")
    display(top_states.round(2))

    # 3. Calculate overall Level I share
    overall_share = df["is_entry_level"].mean() * 100

    # 4. Plot state-level differences
    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        top_states["worksite_state"],
        top_states["level1_share"]
    )

    ax.axvline(
        overall_share,
        color="gray",
        linestyle="--",
        label=f"Overall: {overall_share:.1f}%"
    )

    ax.set_title("Wage Level I Share Across Major Worksite States")
    ax.set_xlabel("Level I Filings (%)")
    ax.set_ylabel("Worksite State")
    ax.legend()

    plt.tight_layout()
    finish_plot(output_dir / "level_i_by_worksite_state.png")

    # Feature 1: Title Seniority

    # Convert job titles to lowercase
    df = df.copy(deep=False)
    titles = df["job_title"].fillna("").str.lower()

    # Identify seniority keywords
    conditions = [
        titles.str.contains(r"\b(?:manager|director|head|vice president|vp)\b"),
        titles.str.contains(r"\b(?:principal|staff|lead)\b"),
        titles.str.contains(r"\b(?:senior|sr)\b"),
        titles.str.contains(r"\b(?:junior|jr|entry.level)\b"),
        titles.str.contains(r"\bintern\b")
    ]

    categories = [
        "management",
        "principal_lead",
        "senior",
        "junior",
        "intern"
    ]

    # Create new categorical feature
    df["title_seniority"] = np.select(
        [condition.to_numpy(dtype=bool, na_value=False) for condition in conditions],
        categories,
        default="unspecified"
    )

    # Check results
    print("Title Seniority Distribution:")
    display(df["title_seniority"].value_counts())

    display(
        df[["job_title", "title_seniority"]].head(15)
    )

    # Feature 2: Historical Employer Filing Count
    # Count filings for each employer in each fiscal year
    employer_year = (
        df.groupby(["employer_id", "fiscal_year"])
        .size()
        .reset_index(name="year_filings")
    )

    # Sort chronologically
    employer_year = employer_year.sort_values(
        ["employer_id", "fiscal_year"]
    )

    # Calculate the cumulative count from prior years only
    employer_year["employer_prior_filings"] = (
        employer_year.groupby("employer_id")["year_filings"]
        .cumsum()
        - employer_year["year_filings"]
    )

    # Merge the historical counts into the main dataset
    df = df.merge(
        employer_year[
            ["employer_id", "fiscal_year", "employer_prior_filings"]
        ],
        on=["employer_id", "fiscal_year"],
        how="left",
        validate="many_to_one"
    )

    # Check the new feature
    display(
        df[["employer_id", "fiscal_year", "employer_prior_filings"]].head(10)
    )

    print("Historical Feature Summary:")
    display(df["employer_prior_filings"].describe())

    # Check historical counts by fiscal year
    year_check = (
        df.groupby("fiscal_year")["employer_prior_filings"].agg(["min", "median", "max"])
    )
    print("Historical Filing Counts by Year:")
    display(year_check)

    # Verify all FY2021 records have zero prior filings
    assert (
        df.loc[df["fiscal_year"] == 2021,"employer_prior_filings"] == 0
    ).all()

    # Create a log-transformed version
    df["log_employer_prior_filings"] = np.log1p(df["employer_prior_filings"])

    print("Log-Transformed Feature Summary:")
    display(df["log_employer_prior_filings"].describe())

    # Preliminary feature set for baseline modeling
    TARGET = "is_entry_level"

    # G1: Occupation-related features
    G1 = ["job_family", "soc_major", "title_seniority"]

    # G2: Employer and employment features
    G2 = ["full_time", "new_employment", "log_employer_prior_filings"]

    # G3: Regional features
    G3 = ["worksite_state", "state_political_color"]

    # Numerical features
    num_cols = ["new_employment", "log_employer_prior_filings"]

    # Categorical features
    cat_cols = ["job_family", "soc_major", "title_seniority", "full_time", "worksite_state", "state_political_color"]

    # All model predictors
    features = num_cols + cat_cols

    # Verify columns are available
    missing_cols = [
        col for col in features + [TARGET]
        if col not in df.columns
    ]

    assert not missing_cols, f"Missing columns: {missing_cols}"
    assert len(features) == len(set(features))
    assert set(features) == set(G1 + G2 + G3)

    print("Numerical features:", num_cols)
    print("\nCategorical features:", cat_cols)
    print("\nTotal features:", len(features))

    # Check missing values
    missing_report = (df[features].isna().mean().mul(100).round(2))

    print("\nMissing values (%):")
    display(missing_report.to_frame("Missing %"))

    # Split by fiscal year and keep the FY2025 holdout untouched.
    train_mask = df["fiscal_year"].isin([2021, 2022, 2023])
    calibration_mask = df["fiscal_year"] == 2024
    test_mask = df["fiscal_year"] == 2025

    X_train = df.loc[train_mask, features].copy()
    y_train = df.loc[train_mask, TARGET]
    y_calibration = df.loc[calibration_mask, TARGET]
    years = df.loc[train_mask, "fiscal_year"].to_numpy()

    print("Train:", (len(y_train), df.shape[1]))
    print("Calibration:", (len(y_calibration), df.shape[1]))
    print("Test:", (int(test_mask.sum()), df.shape[1]))
    print("\nTraining Level I share:", round(y_train.mean() * 100, 2), "%")
    print("Calibration Level I share:", round(y_calibration.mean() * 100, 2), "%")
    assert set(years) == {2021, 2022, 2023}
    assert calibration_mask.any() and test_mask.any()
    assert len(y_train) + len(y_calibration) + test_mask.sum() == len(df)
    print("\nChronological split verified.")

    # 1. Numerical preprocessing
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # 2. Categorical preprocessing
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # 3. Combine both transformations
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols)
        ]
    )

    # 4. Define expanding-window validation folds
    cv_splits = [
        (np.flatnonzero(years == 2021), np.flatnonzero(years == 2022)),
        (np.flatnonzero(np.isin(years, [2021, 2022])), np.flatnonzero(years == 2023))
    ]

    # 5. Verify fold sizes
    for fold, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        print(f"Fold {fold}:")
        print("  Training records:", len(train_idx))
        print("  Validation records:", len(val_idx))
    print("\nPreprocessing and CV setup complete.")

    # Prepare data for sklearn
    X_dev = X_train

    for col in cat_cols:
        X_dev[col] = (X_dev[col].astype(object).where(X_dev[col].notna(), np.nan))

    # Candidate regularization strengths
    c_values = [0.1, 1.0, 10.0]
    results = []

    # Evaluate models using chronological CV
    for fold, (train_idx, val_idx) in enumerate(cv_splits, start=1):

        X_tr = X_dev.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]
        X_val = X_dev.iloc[val_idx]
        y_val = y_train.iloc[val_idx]

        # DummyClassifier: training-prevalence baseline
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(np.zeros((len(y_tr), 1)), y_tr)

        dummy_probs = dummy.predict_proba(np.zeros((len(y_val), 1)))[:, 1]

        results.append({
            "model": "Dummy",
            "fold": fold,
            "C": np.nan,
            "log_loss": log_loss(y_val, dummy_probs),
            "AP": average_precision_score(y_val, dummy_probs),
            "F1": f1_score(y_val, dummy_probs >= 0.5)
        })

        # Logistic Regression with different C values
        for c in c_values:

            model = Pipeline(steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", LogisticRegression(
                    C=c,
                    solver="lbfgs",
                    max_iter=1000,
                    class_weight=None
                ))
            ])

            model.fit(X_tr, y_tr)

            val_probs = model.predict_proba(X_val)[:, 1]

            results.append({
                "model": "Logistic Regression",
                "fold": fold,
                "C": c,
                "log_loss": log_loss(y_val, val_probs),
                "AP": average_precision_score(y_val, val_probs),
                "F1": f1_score(y_val, val_probs >= 0.5)
            })

    # Display cross-validation results
    cv_results = pd.DataFrame(results)
    print("Cross-Validation Results:")
    display(cv_results.round(4))

    # Mean metrics across the two chronological folds
    cv_summary = (
        cv_results.groupby(["model", "C"], dropna=False)
        .agg(
            mean_log_loss=("log_loss", "mean"),
            mean_AP=("AP", "mean"),
            mean_F1=("F1", "mean")
        )
        .reset_index()
    )
    print("\nMean CV Performance:")
    display(cv_summary.round(4))

    # Select C using the lowest mean validation log loss
    lr_results = cv_results[cv_results["model"] == "Logistic Regression"]

    best_C = (lr_results.groupby("C")["log_loss"].mean().idxmin())
    print("\nBest C:", best_C)

    # Fit the selected Logistic Regression on FY2021-2023
    best_model = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", LogisticRegression(
            C=best_C,
            solver="lbfgs",
            max_iter=1000,
            class_weight=None
        ))
    ])
    best_model.fit(X_dev, y_train)

    # Training performance (diagnostic only)
    train_probs = best_model.predict_proba(X_dev)[:, 1]

    train_log_loss = log_loss(y_train, train_probs)
    train_ap = average_precision_score(y_train, train_probs)

    print("Selected C:", best_C)
    print("Training Log Loss:", round(train_log_loss, 4))
    print("Training AP:", round(train_ap, 4))
    print("\nModel fitted on FY2021-2023.")
    print("FY2025 holdout has not been used.")

    # Logistic Regression Coefficient Analysis

    # Extract fitted components
    fitted_preprocessor = best_model.named_steps["preprocessor"]
    fitted_lr = best_model.named_steps["classifier"]

    # Get feature names after one-hot encoding
    feature_names = fitted_preprocessor.get_feature_names_out()

    # Extract coefficients
    coef_df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": fitted_lr.coef_[0]
    })

    coef_df["odds_ratio"] = np.exp(coef_df["coefficient"])

    # Display the strongest positive coefficients
    print("Top 15 Positive Coefficients:")
    display(coef_df.nlargest(15, "coefficient").round(3))

    # Display the strongest negative coefficients
    print("\nTop 15 Negative Coefficients:")
    display(coef_df.nsmallest(15, "coefficient").round(3))

    # Map encoded columns back to original features
    def get_original_feature(name):
        for col in num_cols:
            if name == f"num__{col}":
                return col

        for col in cat_cols:
            if name.startswith(f"cat__{col}_"):
                return col

        return "other"


    coef_df["original_feature"] = (coef_df["feature"].apply(get_original_feature))

    # Summarize coefficient magnitudes by original feature
    feature_summary = (
        coef_df.groupby("original_feature")
        .agg(
            encoded_columns=("feature", "count"),
            max_abs_coefficient=("coefficient",lambda x: x.abs().max())
        )
        .sort_values("max_abs_coefficient", ascending=False)
    )

    print("\nCoefficient Summary by Original Feature:")
    display(feature_summary.round(3))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, help="folder with clean_final.parquet or the raw datasets")
    parser.add_argument("--output-dir", type=Path, help="figure directory (default: <data-dir>/output/h1b_analysis)")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the processed parquet from sources and yearly caches")
    args = parser.parse_args()
    try:
        root = resolve_data_dir(args.data_dir)
        data = load_data(root, args.rebuild)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")
    output = args.output_dir.expanduser().resolve() if args.output_dir else root / "output" / "h1b_analysis"
    output.mkdir(parents=True, exist_ok=True)
    if notebook_shell() is None:
        plt.switch_backend("Agg")
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 110
    run_analysis(data, output)
    print(f"Figures saved to {output}")


if __name__ == "__main__":
    main()
