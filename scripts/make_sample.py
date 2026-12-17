"""Generate data/sample_ids.csv: synthetic UNSW-NB15-schema network flows for offline runs and CI.

These are synthetic flow records matching the 42 UNSW-NB15 features and 10 classes so the
pipeline, tests, and CI run offline in seconds. Set params.yaml data.source=unsw_nb15 or
nsl_kdd for full benchmark training.
"""
import random
from pathlib import Path

import numpy as np
import pandas as pd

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

CLASS_PROFILES = {
    "Normal": {"count": 400, "proto": "tcp", "service": "http", "state": "FIN",
               "sttl": 31.0, "dttl": 29.0, "sbytes": 1600.0, "dbytes": 4200.0,
               "smean": 110.0, "dmean": 280.0, "rate": 1200.0, "ct_srv_dst": 3.0},
    "Generic": {"count": 220, "proto": "udp", "service": "dns", "state": "INT",
                "sttl": 254.0, "dttl": 0.0, "sbytes": 114.0, "dbytes": 0.0,
                "smean": 57.0, "dmean": 0.0, "rate": 110000.0, "ct_srv_dst": 26.0},
    "Exploits": {"count": 180, "proto": "tcp", "service": "http", "state": "FIN",
                 "sttl": 62.0, "dttl": 252.0, "sbytes": 3800.0, "dbytes": 1800.0,
                 "smean": 310.0, "dmean": 120.0, "rate": 320.0, "ct_srv_dst": 5.0},
    "Fuzzers": {"count": 120, "proto": "tcp", "service": "-", "state": "REQ",
                "sttl": 254.0, "dttl": 252.0, "sbytes": 950.0, "dbytes": 240.0,
                "smean": 190.0, "dmean": 60.0, "rate": 4500.0, "ct_srv_dst": 9.0},
    "DoS": {"count": 110, "proto": "unas", "service": "-", "state": "INT",
            "sttl": 254.0, "dttl": 0.0, "sbytes": 220.0, "dbytes": 0.0,
            "smean": 110.0, "dmean": 0.0, "rate": 95000.0, "ct_srv_dst": 19.0},
    "Reconnaissance": {"count": 90, "proto": "udp", "service": "-", "state": "INT",
                       "sttl": 254.0, "dttl": 0.0, "sbytes": 168.0, "dbytes": 0.0,
                       "smean": 84.0, "dmean": 0.0, "rate": 65000.0, "ct_srv_dst": 14.0},
    "Analysis": {"count": 45, "proto": "ospf", "service": "-", "state": "INT",
                 "sttl": 254.0, "dttl": 0.0, "sbytes": 620.0, "dbytes": 0.0,
                 "smean": 310.0, "dmean": 0.0, "rate": 18000.0, "ct_srv_dst": 11.0},
    "Backdoor": {"count": 40, "proto": "sctp", "service": "-", "state": "INT",
                 "sttl": 254.0, "dttl": 0.0, "sbytes": 410.0, "dbytes": 0.0,
                 "smean": 205.0, "dmean": 0.0, "rate": 24000.0, "ct_srv_dst": 15.0},
    "Shellcode": {"count": 35, "proto": "udp", "service": "-", "state": "INT",
                  "sttl": 254.0, "dttl": 0.0, "sbytes": 520.0, "dbytes": 0.0,
                  "smean": 260.0, "dmean": 0.0, "rate": 42000.0, "ct_srv_dst": 7.0},
    "Worms": {"count": 30, "proto": "tcp", "service": "http", "state": "FIN",
              "sttl": 62.0, "dttl": 252.0, "sbytes": 14500.0, "dbytes": 540.0,
              "smean": 725.0, "dmean": 45.0, "rate": 850.0, "ct_srv_dst": 2.0},
}


def main(seed: int = 42):
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    rows = []
    for label, prof in CLASS_PROFILES.items():
        for _ in range(prof["count"]):
            is_normal = label == "Normal"
            spkts = max(1, int(rng.normal(14 if is_normal else 6, 3)))
            dpkts = max(0, int(rng.normal(16 if is_normal else (4 if prof["dttl"] > 0 else 0), 3)))
            sbytes = max(40.0, float(rng.normal(prof["sbytes"], prof["sbytes"] * 0.12 + 10)))
            dbytes_std = prof["dbytes"] * 0.12 + (5 if prof["dbytes"] > 0 else 0)
            dbytes = max(0.0, float(rng.normal(prof["dbytes"], dbytes_std)))
            dur = max(1e-5, float(rng.exponential(0.45 if is_normal else 0.08)))
            rate = max(1.0, float(rng.normal(prof["rate"], prof["rate"] * 0.08)))
            ct_srv_dst = max(1, int(round(rng.normal(prof["ct_srv_dst"], 1.5))))
            row = {
                "dur": round(dur, 6),
                "proto": prof["proto"] if py_rng.random() < 0.92 else py_rng.choice(["tcp", "udp", "unas"]),
                "service": prof["service"] if py_rng.random() < 0.92 else py_rng.choice(["-", "http", "dns", "ftp"]),
                "state": prof["state"] if py_rng.random() < 0.94 else py_rng.choice(["FIN", "INT", "CON", "REQ"]),
                "spkts": spkts,
                "dpkts": dpkts,
                "sbytes": round(sbytes, 2),
                "dbytes": round(dbytes, 2),
                "rate": round(rate, 2),
                "sttl": max(1, int(round(rng.normal(prof["sttl"], 2.0)))),
                "dttl": max(0, int(round(rng.normal(prof["dttl"], 2.0)))) if prof["dttl"] > 0 else 0,
                "sload": round(sbytes * 8.0 / dur, 2),
                "dload": round(dbytes * 8.0 / dur, 2),
                "sloss": int(spkts * 0.1) if not is_normal and prof["state"] == "INT" else 0,
                "dloss": int(dpkts * 0.05) if dpkts > 0 else 0,
                "sinpkt": round(dur * 1000.0 / spkts, 4),
                "dinpkt": round(dur * 1000.0 / max(1, dpkts), 4) if dpkts > 0 else 0.0,
                "sjit": round(abs(float(rng.normal(25.0 if is_normal else 4.0, 3.0))), 4),
                "djit": round(abs(float(rng.normal(18.0 if is_normal else 1.5, 2.0))), 4) if dpkts > 0 else 0.0,
                "swin": 255 if prof["proto"] == "tcp" else 0,
                "stcpb": int(rng.integers(10000, 9999999)) if prof["proto"] == "tcp" else 0,
                "dtcpb": int(rng.integers(10000, 9999999)) if prof["proto"] == "tcp" and dpkts > 0 else 0,
                "dwin": 255 if prof["proto"] == "tcp" and dpkts > 0 else 0,
                "tcprtt": round(abs(float(rng.normal(0.05, 0.015))), 5) if prof["proto"] == "tcp" else 0.0,
                "synack": round(abs(float(rng.normal(0.025, 0.008))), 5) if prof["proto"] == "tcp" else 0.0,
                "ackdat": round(abs(float(rng.normal(0.025, 0.008))), 5) if prof["proto"] == "tcp" else 0.0,
                "smean": max(20.0, round(float(rng.normal(prof["smean"], prof["smean"] * 0.08 + 5)), 2)),
                "dmean": max(0.0, round(float(rng.normal(prof["dmean"], prof["dmean"] * 0.08 + 2)), 2))
                if prof["dmean"] > 0 else 0.0,
                "trans_depth": 1 if prof["service"] == "http" else 0,
                "response_body_len": int(dbytes * 0.6) if prof["service"] == "http" else 0,
                "ct_srv_src": max(1, ct_srv_dst + int(rng.integers(-1, 2))),
                "ct_state_ttl": 0 if is_normal else (2 if prof["state"] == "INT" else 1),
                "ct_dst_ltm": max(1, int(ct_srv_dst * 0.8)),
                "ct_src_dport_ltm": max(1, int(ct_srv_dst * 0.7)),
                "ct_dst_sport_ltm": max(1, int(ct_srv_dst * 0.6)),
                "ct_dst_src_ltm": max(1, ct_srv_dst),
                "is_ftp_login": 1 if prof["service"] == "ftp" else 0,
                "ct_ftp_cmd": 1 if prof["service"] == "ftp" else 0,
                "ct_flw_http_mthd": 1 if prof["service"] == "http" else 0,
                "ct_src_ltm": max(1, int(ct_srv_dst * 0.9)),
                "ct_srv_dst": ct_srv_dst,
                "is_sm_ips_ports": 0,
                "label": label,
            }
            rows.append(row)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    Path("data").mkdir(exist_ok=True)
    df.to_csv("data/sample_ids.csv", index=False)
    print(f"wrote {len(df)} synthetic IDS flow records to data/sample_ids.csv")


if __name__ == "__main__":
    main()
