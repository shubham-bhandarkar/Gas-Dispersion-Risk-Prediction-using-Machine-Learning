import re
import numpy as np
import pandas as pd
from config import RAW_DIR, PROCESSED_DIR, MISSING_VALUES, EXCLUDE_FEATURES

# parsers
def parse_arc():
    path = RAW_DIR / "PGARCS.txt"
    print(f"  Loading: {path.name}")
    if not path.exists():
        raise FileNotFoundError(path)

    records, exp = [], None
    header = re.compile(r"^\s*(\d+)\s*,\s*(\d+)\s*,")
    with open(path, "r", errors="ignore") as f:
        for line in f:
            m = header.match(line)
            if m:
                exp = int(m.group(1))
                continue
            nums = re.findall(r"-?\d+\.?\d*", line)
            if len(nums) == 4 and exp:
                records.append({
                    "exp": exp,
                    "angle": float(nums[0]),
                    "arc_distance": float(nums[2]),
                    "concentration": float(nums[3])
                })
    df = pd.DataFrame(records)
    df.replace(MISSING_VALUES, np.nan, inplace=True)
    print(f"    Found {len(df)} records")
    return df

def parse_met():
    path = RAW_DIR / "PGrassTTUU.txt"
    print(f"  Loading: {path.name}")
    if not path.exists():
        raise FileNotFoundError(path)

    records, exp = [], None
    exp_pat = re.compile(r"^\s*Exp\s+(\d+)", re.I)
    data_pat = re.compile(r"^\s*([0-9.]+)\s+(-?[0-9.]+)\s+(-?[0-9.]+)")
    with open(path, "r", errors="ignore") as f:
        for line in f:
            m = exp_pat.match(line)
            if m:
                exp = int(m.group(1))
                continue
            m = data_pat.match(line)
            if m and exp:
                records.append({
                    "exp": exp,
                    "height": float(m.group(1)),
                    "temperature": float(m.group(2)),
                    "wind_speed": float(m.group(3))
                })
    df = pd.DataFrame(records)
    df.replace(MISSING_VALUES, np.nan, inplace=True)
    # pivot to wide
    temp = df.pivot(index="exp", columns="height", values="temperature")
    wind = df.pivot(index="exp", columns="height", values="wind_speed")
    temp.columns = [f"temp_{c}" for c in temp.columns]
    wind.columns = [f"wind_{c}" for c in wind.columns]
    result = pd.concat([temp, wind], axis=1).reset_index()
    print(f"    Found {len(result)} experiments")
    return result

def parse_mixing():
    path = RAW_DIR / "PGrassDaytimeZi.xls"
    print(f"  Loading: {path.name}")
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path, sheet_name=0, skiprows=8, header=None)
    data = []
    for _, row in df.iterrows():
        if isinstance(row[0], (int, float)) and not pd.isna(row[0]):
            exp, zi = int(row[0]), row[1]
            if not pd.isna(zi) and zi != -999:
                data.append({"exp": exp, "mixing_height": float(zi)})
    result = pd.DataFrame(data)
    print(f"    Found {len(result)} mixing heights")
    return result

def parse_source():
    path = RAW_DIR / "PGrassTable5_1.xls"
    print(f"  Loading: {path.name}")
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path, sheet_name=0, skiprows=4, header=None)
    data = []
    for _, row in df.iterrows():
        for col in [0, 3, 6]:
            exp, q = row[col], row[col + 1]
            if isinstance(exp, (int, float)) and not pd.isna(exp):
                data.append({"exp": int(exp), "source_strength": float(q)})
    result = pd.DataFrame(data)
    print(f"    Found {len(result)} source strengths")
    return result

def parse_correction():
    path = RAW_DIR / "PGrassTABLE_5_4.TXT"
    print(f"  Loading: {path.name}")
    if not path.exists():
        raise FileNotFoundError(path)
    arcs = [50, 100, 200, 400, 800]
    records, exp = [], None
    with open(path, "r", errors="ignore") as f:
        for line in f:
            if line.strip().startswith("Exp"):
                continue
            m = re.match(r"^\s*(\d+)", line)
            if m:
                exp = int(m.group(1))
                factors = re.findall(r"(\d+\.\d+)", line)
                for arc, factor in zip(arcs[:len(factors)], factors):
                    records.append({
                        "exp": exp,
                        "arc_distance": arc,
                        "correction_factor": float(factor)
                    })
    result = pd.DataFrame(records)
    print(f"    Found {len(result)} correction factors")
    return result

# feature engineering
def add_features(df):
    df["log_concentration"] = np.log1p(df["concentration"])
    # angle
    df["angle_sin"] = np.sin(np.radians(df["angle"]))
    df["angle_cos"] = np.cos(np.radians(df["angle"]))
    # distance transforms
    df["log_distance"] = np.log1p(df["arc_distance"])
    df["inv_distance"] = 1.0 / (df["arc_distance"] + 1)
    df["distance_sq"] = df["arc_distance"] ** 2
    # temp gradients
    for h1, h2 in [(8.0, 1.0), (4.0, 1.0), (16.0, 1.0)]:
        if f"temp_{h1}" in df.columns and f"temp_{h2}" in df.columns:
            df[f"temp_grad_{h1:.0f}_{h2:.0f}"] = df[f"temp_{h1}"] - df[f"temp_{h2}"]
    # wind shear
    for h1, h2 in [(8.0, 1.0), (4.0, 1.0), (16.0, 1.0)]:
        if f"wind_{h1}" in df.columns and f"wind_{h2}" in df.columns:
            df[f"wind_shear_{h1:.0f}_{h2:.0f}"] = df[f"wind_{h1}"] - df[f"wind_{h2}"]
    # wind stats
    wind_cols = [c for c in df.columns if c.startswith("wind_")]
    if wind_cols:
        df["wind_mean"] = df[wind_cols].mean(axis=1)
        df["wind_max"] = df[wind_cols].max(axis=1)
    # bulk Richardson number (stability)
    if "temp_grad_8_1" in df.columns and "wind_shear_8_1" in df.columns:
        g, T = 9.81, 293
        dz = 7.0
        df["bulk_ri"] = (g / T) * (df["temp_grad_8_1"] / dz) / ((df["wind_shear_8_1"] / dz) ** 2 + 0.001)
        df["bulk_ri"] = df["bulk_ri"].clip(-2, 2)
    # mixing height
    if "mixing_height" in df.columns:
        df["inv_mixing_height"] = 1.0 / (df["mixing_height"] + 1)
        df["zi_ratio"] = df["mixing_height"] / (df["arc_distance"] + 1)
        df["run_type"] = df["mixing_height"].notna().replace({True: "daytime", False: "nighttime"})
    # source normalization
    if "source_strength" in df.columns:
        df["conc_per_q"] = df["concentration"] / (df["source_strength"] + 0.001)
        df["log_conc_per_q"] = np.log1p(df["conc_per_q"])
    return df

# main pipeline 
def load_data(validate=True):
    print("\n" + "=" * 60)
    print("DATA LOADING PIPELINE")
    print("=" * 60)
    print(f"Raw data dir: {RAW_DIR}")

    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Raw data directory not found: {RAW_DIR}")

    print("\nParsing data files...")
    arc = parse_arc()
    met = parse_met()
    mixing = parse_mixing()
    source = parse_source()
    correction = parse_correction()

    print("\nMerging...")
    df = arc.merge(met, on="exp", how="left")
    print(f"  After met: {len(df):,} rows")
    df = df.merge(mixing, on="exp", how="left")
    print(f"  After mixing: {len(df):,} rows")
    df = df.merge(source, on="exp", how="left")
    print(f"  After source: {len(df):,} rows")
    df = df.merge(correction, on=["exp", "arc_distance"], how="left")
    print(f"  After correction: {len(df):,} rows")

    print("\nCleaning...")
    before = len(df)
    df = df.dropna(subset=["concentration"])
    print(f"  Removed {before - len(df):,} missing target rows")
    before = len(df)
    df = df[df["concentration"] > 0]
    print(f"  Removed {before - len(df):,} non-positive rows")
    cap = df["concentration"].quantile(0.999)
    df["concentration"] = df["concentration"].clip(upper=cap)
    print(f"  Capped > {cap:.2f}")

    print("\nAdding features...")
    old_cols = len(df.columns)
    df = add_features(df)
    print(f"  Added {len(df.columns) - old_cols} new features")

    if validate:
        _validate(df)

    features = _get_features(df)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "final_dataset.parquet"
    df.to_parquet(out, index=False)
    print(f"\n Saved {len(df):,} rows to {out}")
    return df, features

def _validate(df):
    print("\n" + "-" * 40)
    print("VALIDATION")
    print("-" * 40)
    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Experiments: {df['exp'].nunique()}")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        print(f"\nMissing values in {len(missing)} columns:")
        for col, cnt in missing.items():
            print(f"  {col}: {cnt:,} ({cnt/len(df)*100:.1f}%)")
    else:
        print("\n No missing values!")
    if (df["concentration"] < 0).any():
        raise ValueError("Negative concentrations!")
    print(f"\nTarget range: {df['log_concentration'].min():.2f} to {df['log_concentration'].max():.2f}")

def _get_features(df):
    feats = [
        c for c in df.columns
        if c not in EXCLUDE_FEATURES
        and df[c].dtype in ['float64', 'float32', 'int64', 'int32']
        and df[c].nunique() > 1
    ]
    with open(PROCESSED_DIR / "features.txt", "w") as f:
        f.write("\n".join(feats))
    return feats

if __name__ == "__main__":
    df, feats = load_data()
    print(f"\nFeatures ({len(feats)}):")
    for i, f in enumerate(feats[:10], 1):
        print(f"  {i}. {f}")
    if len(feats) > 10:
        print(f"  ... and {len(feats)-10} more")
