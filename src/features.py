import numpy as np
import pandas as pd
from config import ATTACK_GROUPS

def engineer_features(df):
    df = df.copy()

    df["pkt_ratio"] = df["Total Fwd Packet"] / (df["Total Bwd packets"] + 1)
    df["bytes_per_pkt_fwd"] = df["Total Length of Fwd Packet"] / (df["Total Fwd Packet"] + 1)
    df["bytes_per_pkt_bwd"] = df["Total Length of Bwd Packet"] / (df["Total Bwd packets"] + 1)

    fwd_bytes = df["Total Length of Fwd Packet"]
    bwd_bytes = df["Total Length of Bwd Packet"]
    df["flow_asymmetry"] = (fwd_bytes - bwd_bytes) / (fwd_bytes + bwd_bytes + 1)

    df["iat_variability"] = df["Flow IAT Std"] / (df["Flow IAT Mean"] + 1)

    flags = df["SYN Flag Count"] + df["FIN Flag Count"] + df["RST Flag Count"] + df["PSH Flag Count"]
    total_pkts = df["Total Fwd Packet"] + df["Total Bwd packets"]
    df["flag_density"] = flags / (total_pkts + 1)

    df["is_tcp"] = (df["Protocol"] == 6).astype(int)
    df["is_udp"] = (df["Protocol"] == 17).astype(int)
    df["is_icmp"] = (df["Protocol"] == 1).astype(int)

    df["port_is_well_known_src"] = (df["Src Port"] < 1024).astype(int)
    df["port_is_well_known_dst"] = (df["Dst Port"] < 1024).astype(int)

    df["fwd_bwd_pkt_len_ratio"] = df["Fwd Packet Length Mean"] / (df["Bwd Packet Length Mean"] + 1)
    df["active_idle_ratio"] = df["Active Mean"] / (df["Idle Mean"] + 1)

    header_len = df["Fwd Header Length"] + df["Bwd Header Length"]
    total_len = df["Total Length of Fwd Packet"] + df["Total Length of Bwd Packet"]
    df["header_payload_ratio"] = header_len / (total_len + 1)

    df["attack_group"] = df["Attack Name"].map(ATTACK_GROUPS)

    return df


def clean_data(df):
    df = df.copy()

    for col in ["Flow ID", "Src IP", "Dst IP", "Timestamp"]:
        if col in df.columns:
            df = df.drop(columns=[col])

    numeric_cols = df.select_dtypes(include=[np.number]).columns

    variances = df[numeric_cols].var()
    constant_cols = variances[variances < 1e-8].index.tolist()
    if constant_cols:
        df = df.drop(columns=constant_cols)
        print(f"Dropped {len(constant_cols)} near-constant columns: {constant_cols}")

    return df


def remove_correlated(df, target_col="Label", threshold=0.95):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)

    corr_matrix = df[numeric_cols].corr().abs()
    target_corr = df[numeric_cols + [target_col]].corr()[target_col].abs()

    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    pairs = upper.stack()
    pairs = pairs[pairs > threshold]

    to_drop = set()
    for (row, col), _ in pairs.items():
        if target_corr.get(col, 0) < target_corr.get(row, 0):
            to_drop.add(col)
        else:
            to_drop.add(row)

    print(f"Dropping {len(to_drop)} highly correlated columns (threshold={threshold})")
    return df.drop(columns=list(to_drop))


def winsorize(df, cols, lower=0.01, upper=0.99):
    df = df.copy()
    for col in cols:
        low = df[col].quantile(lower)
        high = df[col].quantile(upper)
        df[col] = df[col].clip(low, high)
    return df
