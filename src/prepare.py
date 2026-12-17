"""Stage 1: download/load raw IDS data and write data/prepared/{train,val,test}.csv + meta.json.

Sources (params.yaml -> data.source):
  unsw_nb15  UNSW-NB15 modern cloud IDS benchmark (10 classes; paper Figure 3)
  nsl_kdd    NSL-KDD benchmark mapped to 5 classes (Normal, DoS, Probe, Privilege, Access)
  sample     Synthetic UNSW-NB15-schema sample in data/sample_ids.csv (offline / CI)
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

OUT = Path("data/prepared")
NORMAL_LABEL = "Normal"

UNSW_NUMERIC_COLS = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sloss", "dloss", "sinpkt", "dinpkt", "sjit", "djit",
    "swin", "stcpb", "dtcpb", "dwin", "tcprtt", "synack", "ackdat", "smean",
    "dmean", "trans_depth", "response_body_len", "ct_srv_src", "ct_state_ttl",
    "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm", "ct_dst_src_ltm",
    "is_ftp_login", "ct_ftp_cmd", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports",
]
UNSW_CAT_COLS = ["proto", "service", "state"]

NSL_KDD_COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate", "attack_raw",
]
NSL_CAT_COLS = ["protocol_type", "service", "flag"]
NSL_NUMERIC_COLS = [c for c in NSL_KDD_COLS[:-1] if c not in NSL_CAT_COLS]

NSL_ATTACK_MAP = {
    "normal": "Normal",
    # DoS
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS", "smurf": "DoS",
    "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS", "processtable": "DoS",
    "worm": "DoS", "mailbomb": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    # Privilege (U2R)
    "buffer_overflow": "Privilege", "loadmodule": "Privilege", "perl": "Privilege",
    "rootkit": "Privilege", "httptunnel": "Privilege", "ps": "Privilege",
    "sqlattack": "Privilege", "xterm": "Privilege",
    # Access (R2L)
    "ftp_write": "Access", "guess_passwd": "Access", "imap": "Access",
    "multihop": "Access", "phf": "Access", "spy": "Access", "warezclient": "Access",
    "warezmaster": "Access", "named": "Access", "sendmail": "Access",
    "snmpgetattack": "Access", "snmpguess": "Access", "xlock": "Access",
    "xsnoop": "Access",
}

UNSW_LABEL_NORMALIZATION = {
    "normal": "Normal",
    "generic": "Generic",
    "exploits": "Exploits",
    "fuzzers": "Fuzzers",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "analysis": "Analysis",
    "backdoor": "Backdoor",
    "backdoors": "Backdoor",
    "shellcode": "Shellcode",
    "worms": "Worms",
}


def _clean_dataframe(df: pd.DataFrame, numeric_cols: list[str], cat_cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cat_cols:
        df[c] = df[c].fillna("-").astype(str).str.strip().replace({"": "-"})
    for c in numeric_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
    return df[cat_cols + numeric_cols + ["label"]]


def load_unsw_nb15(
    p: dict, raw_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    from datasets import load_dataset

    ds = load_dataset("Mireu-Lab/UNSW-NB15")
    if raw_dir is not None:
        out_raw = raw_dir / "unsw_nb15"
        out_raw.mkdir(parents=True, exist_ok=True)
        for split_name, split_ds in ds.items():
            split_ds.to_pandas().to_csv(out_raw / f"{split_name}.csv", index=False)
        print(f"saved raw unsw_nb15 splits to {out_raw}/", flush=True)
    # In Mireu-Lab/UNSW-NB15, the 'test' split (175,341 rows) matches the paper's Figure 3
    # distribution (56,000 Normal, 40,000 Generic, ..., 130 Worms).
    df = ds["test"].to_pandas()
    df["label"] = (
        df["attack_cat"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(lambda s: UNSW_LABEL_NORMALIZATION.get(s, s.title()))
    )
    df = _clean_dataframe(df, UNSW_NUMERIC_COLS, UNSW_CAT_COLS)
    train_val, test = train_test_split(
        df, test_size=p["test_size"], random_state=p["seed"], stratify=df["label"]
    )
    train, val = train_test_split(
        train_val, test_size=p["val_size"], random_state=p["seed"], stratify=train_val["label"]
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
        UNSW_NUMERIC_COLS,
        UNSW_CAT_COLS,
    )


def load_nsl_kdd(
    p: dict, raw_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    from huggingface_hub import hf_hub_download

    tr_path = hf_hub_download("An24/IntrusionDetectionSystem-NSL_KDD", "NSL_KDD_Train.csv", repo_type="dataset")
    te_path = hf_hub_download("An24/IntrusionDetectionSystem-NSL_KDD", "NSL_KDD_Test.csv", repo_type="dataset")
    if raw_dir is not None:
        out_raw = raw_dir / "nsl_kdd"
        out_raw.mkdir(parents=True, exist_ok=True)
        shutil.copy2(tr_path, out_raw / "NSL_KDD_Train.csv")
        shutil.copy2(te_path, out_raw / "NSL_KDD_Test.csv")
        print(f"saved raw nsl_kdd files to {out_raw}/", flush=True)
    raw_tr = pd.read_csv(tr_path, header=None, names=NSL_KDD_COLS)
    raw_te = pd.read_csv(te_path, header=None, names=NSL_KDD_COLS)

    for frame in (raw_tr, raw_te):
        frame["label"] = (
            frame["attack_raw"].astype(str).str.strip().str.lower().map(lambda s: NSL_ATTACK_MAP.get(s, "Access"))
        )
    train_val = _clean_dataframe(raw_tr, NSL_NUMERIC_COLS, NSL_CAT_COLS)
    test = _clean_dataframe(raw_te, NSL_NUMERIC_COLS, NSL_CAT_COLS)
    train, val = train_test_split(
        train_val, test_size=p["val_size"], random_state=p["seed"], stratify=train_val["label"]
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
        NSL_NUMERIC_COLS,
        NSL_CAT_COLS,
    )


def load_sample(
    p: dict, raw_dir: Path | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    if raw_dir is not None:
        out_raw = raw_dir / "sample"
        out_raw.mkdir(parents=True, exist_ok=True)
        shutil.copy2("data/sample_ids.csv", out_raw / "sample_ids.csv")
        print(f"saved raw sample file to {out_raw}/", flush=True)
    df = pd.read_csv("data/sample_ids.csv")
    df = _clean_dataframe(df, UNSW_NUMERIC_COLS, UNSW_CAT_COLS)
    train_val, test = train_test_split(
        df, test_size=p["test_size"], random_state=p["seed"], stratify=df["label"]
    )
    train, val = train_test_split(
        train_val, test_size=p["val_size"], random_state=p["seed"], stratify=train_val["label"]
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
        UNSW_NUMERIC_COLS,
        UNSW_CAT_COLS,
    )


def _build_class_examples(test_df: pd.DataFrame, feature_cols: list[str]) -> dict[str, dict]:
    examples = {}
    for label, group in test_df.groupby("label", sort=True):
        row = group.iloc[0][feature_cols].to_dict()
        clean = {}
        for k, v in row.items():
            if pd.isna(v):
                clean[k] = 0.0
            elif isinstance(v, (np.floating, float)):
                clean[k] = round(float(v), 6)
            elif isinstance(v, (np.integer, int)):
                clean[k] = int(v)
            else:
                clean[k] = str(v)
        examples[str(label)] = clean
    return examples


def main():
    ap = argparse.ArgumentParser(description="Download/load IDS data and write prepared train/val/test splits.")
    ap.add_argument("--save-raw", action="store_true", help="Also save raw downloaded dataset files to --raw-dir")
    ap.add_argument("--raw-dir", default="data/raw", help="Directory for raw downloaded datasets")
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir) if args.save_raw else None
    p = yaml.safe_load(open("params.yaml"))["data"]
    src = p["source"]
    if src == "unsw_nb15":
        train, val, test, num_cols, cat_cols = load_unsw_nb15(p, raw_dir=raw_dir)
    elif src == "nsl_kdd":
        train, val, test, num_cols, cat_cols = load_nsl_kdd(p, raw_dir=raw_dir)
    elif src == "sample":
        train, val, test, num_cols, cat_cols = load_sample(p, raw_dir=raw_dir)
    else:
        raise ValueError(f"Unsupported data.source: {src}")

    OUT.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT / "train.csv", index=False)
    val.to_csv(OUT / "val.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)

    feature_cols = cat_cols + num_cols
    labels = sorted(train["label"].unique().tolist())
    meta = {
        "data_source": src,
        "normal_label": NORMAL_LABEL,
        "categorical_cols": cat_cols,
        "numeric_cols": num_cols,
        "feature_cols": feature_cols,
        "labels": labels,
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "class_examples": _build_class_examples(test, feature_cols),
    }
    json.dump(meta, open(OUT / "meta.json", "w"), indent=2)
    print(f"source={src} train={len(train)} val={len(val)} test={len(test)} classes={len(labels)}")
    print(train["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
