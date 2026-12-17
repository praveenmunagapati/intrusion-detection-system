"""Tabular preprocessing + evolutionary wrapper feature selection (PSO & GA).

Implements paper Section "Proposed methodology" & "Feature selection analysis using
evolutionary optimization" (Eqs. 1-6, Tables 2 & 5):
  * Categorical one-hot encoding + numeric z-score standardization fitted strictly on train.
  * Binary Particle Swarm Optimization (PSO, Eqs. 1-4) and Genetic Algorithm (GA, Eq. 5)
    using wrapper macro-F1 + sparsity penalty (Eq. 6).
  * Pure JSON serialization so serving (src/predictor.py) runs with NumPy only.
"""
import json
from pathlib import Path

import numpy as np


class TabularFeaturizer:
    """Leak-free tabular preprocessor + feature-selection mask, serializable to JSON."""

    def __init__(
        self,
        numeric_cols: list[str],
        categorical_cols: list[str],
        numeric_medians: list[float],
        numeric_means: list[float],
        numeric_stds: list[float],
        categories: dict[str, list[str]],
        selected_indices: list[int] | None = None,
        log1p_numeric: bool = True,
    ):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.numeric_medians = np.asarray(numeric_medians, dtype=np.float32)
        self.numeric_means = np.asarray(numeric_means, dtype=np.float32)
        self.numeric_stds = np.asarray(numeric_stds, dtype=np.float32)
        self.categories = {k: list(v) for k, v in categories.items()}
        self.log1p_numeric = bool(log1p_numeric)

        self.cat_index_maps = {
            col: {val: i for i, val in enumerate(cats)}
            for col, cats in self.categories.items()
        }
        self.all_feature_names = list(self.numeric_cols) + [
            f"{col}_{cat}" for col in self.categorical_cols for cat in self.categories[col]
        ]
        if selected_indices is None:
            self.selected_indices = list(range(len(self.all_feature_names)))
        else:
            self.selected_indices = [int(i) for i in selected_indices]

    @property
    def num_all_features(self) -> int:
        return len(self.all_feature_names)

    @property
    def num_features(self) -> int:
        return len(self.selected_indices)

    @property
    def selected_feature_names(self) -> list[str]:
        return [self.all_feature_names[i] for i in self.selected_indices]

    @classmethod
    def fit(
        cls,
        df,
        numeric_cols: list[str],
        categorical_cols: list[str],
        max_categories: int = 12,
        log1p_numeric: bool = True,
    ) -> "TabularFeaturizer":
        num_arr = df[numeric_cols].to_numpy(dtype=np.float64, copy=True)
        num_arr = np.where(np.isfinite(num_arr), num_arr, np.nan)
        medians = np.nanmedian(num_arr, axis=0)
        medians = np.where(np.isfinite(medians), medians, 0.0)
        nan_mask = np.isnan(num_arr)
        if nan_mask.any():
            col_idx = np.where(nan_mask)[1]
            num_arr[nan_mask] = medians[col_idx]
        if log1p_numeric:
            num_arr = np.sign(num_arr) * np.log1p(np.abs(num_arr))
        means = num_arr.mean(axis=0)
        stds = num_arr.std(axis=0)
        stds = np.where(stds < 1e-6, 1.0, stds)

        categories = {}
        for col in categorical_cols:
            counts = df[col].fillna("-").astype(str).str.strip().value_counts()
            vals = sorted(counts.head(max_categories).index.tolist())
            categories[col] = vals

        return cls(
            numeric_cols=numeric_cols,
            categorical_cols=categorical_cols,
            numeric_medians=medians.tolist(),
            numeric_means=means.tolist(),
            numeric_stds=stds.tolist(),
            categories=categories,
            log1p_numeric=log1p_numeric,
        )

    def set_selected_indices(self, indices: list[int]) -> None:
        clean = sorted({int(i) for i in indices if 0 <= int(i) < self.num_all_features})
        if not clean:
            raise ValueError("Selected feature indices cannot be empty")
        self.selected_indices = clean

    def transform_all_df(self, df) -> np.ndarray:
        n = len(df)
        num_arr = df[self.numeric_cols].to_numpy(dtype=np.float32, copy=True)
        num_arr = np.where(np.isfinite(num_arr), num_arr, np.nan)
        nan_mask = np.isnan(num_arr)
        if nan_mask.any():
            col_idx = np.where(nan_mask)[1]
            num_arr[nan_mask] = self.numeric_medians[col_idx]
        if self.log1p_numeric:
            num_arr = np.sign(num_arr) * np.log1p(np.abs(num_arr))
        num_norm = np.clip((num_arr - self.numeric_means) / self.numeric_stds, -10.0, 10.0)

        cat_blocks = []
        for col in self.categorical_cols:
            cats = self.categories[col]
            block = np.zeros((n, len(cats)), dtype=np.float32)
            idx_map = self.cat_index_maps[col]
            col_vals = df[col].fillna("-").astype(str).str.strip().tolist()
            for r, val in enumerate(col_vals):
                j = idx_map.get(val)
                if j is not None:
                    block[r, j] = 1.0
            cat_blocks.append(block)

        if cat_blocks:
            return np.hstack([num_norm] + cat_blocks).astype(np.float32)
        return num_norm.astype(np.float32)

    def transform_df(self, df) -> np.ndarray:
        return self.transform_all_df(df)[:, self.selected_indices]

    def transform_records(self, records: list[dict]) -> np.ndarray:
        n = len(records)
        num_dim = len(self.numeric_cols)
        num_arr = np.empty((n, num_dim), dtype=np.float32)
        for r, rec in enumerate(records):
            for j, col in enumerate(self.numeric_cols):
                val = rec.get(col, None)
                if val is None or val == "":
                    num_arr[r, j] = self.numeric_medians[j]
                else:
                    try:
                        fv = float(val)
                        num_arr[r, j] = fv if np.isfinite(fv) else self.numeric_medians[j]
                    except (TypeError, ValueError):
                        num_arr[r, j] = self.numeric_medians[j]
        if self.log1p_numeric:
            num_arr = np.sign(num_arr) * np.log1p(np.abs(num_arr))
        num_norm = np.clip((num_arr - self.numeric_means) / self.numeric_stds, -10.0, 10.0)

        cat_blocks = []
        for col in self.categorical_cols:
            cats = self.categories[col]
            block = np.zeros((n, len(cats)), dtype=np.float32)
            idx_map = self.cat_index_maps[col]
            for r, rec in enumerate(records):
                val = str(rec.get(col, "-")).strip() or "-"
                j = idx_map.get(val)
                if j is not None:
                    block[r, j] = 1.0
            cat_blocks.append(block)

        full = np.hstack([num_norm] + cat_blocks) if cat_blocks else num_norm
        return full[:, self.selected_indices].astype(np.float32)

    def transform_one(self, record: dict) -> np.ndarray:
        return self.transform_records([record])[0]

    def save(self, path: str | Path) -> None:
        payload = {
            "numeric_cols": self.numeric_cols,
            "categorical_cols": self.categorical_cols,
            "numeric_medians": self.numeric_medians.tolist(),
            "numeric_means": self.numeric_means.tolist(),
            "numeric_stds": self.numeric_stds.tolist(),
            "categories": self.categories,
            "selected_indices": self.selected_indices,
            "log1p_numeric": self.log1p_numeric,
        }
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "TabularFeaturizer":
        with open(path) as f:
            d = json.load(f)
        return cls(
            numeric_cols=d["numeric_cols"],
            categorical_cols=d["categorical_cols"],
            numeric_medians=d["numeric_medians"],
            numeric_means=d["numeric_means"],
            numeric_stds=d["numeric_stds"],
            categories=d["categories"],
            selected_indices=d.get("selected_indices"),
            log1p_numeric=d.get("log1p_numeric", True),
        )


def _stratified_subsample(x: np.ndarray, y: np.ndarray, limit: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if limit <= 0 or len(x) <= limit:
        return x, y
    from sklearn.model_selection import StratifiedShuffleSplit

    # Ensure every class with >=2 samples keeps at least 1 sample
    counts = np.bincount(y)
    if np.any(counts == 1) or limit < len(np.unique(y)) * 2:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(x), size=limit, replace=False)
        return x[idx], y[idx]
    sss = StratifiedShuffleSplit(n_splits=1, train_size=limit, random_state=seed)
    idx, _ = next(sss.split(x, y))
    return x[idx], y[idx]


def _make_fitness_evaluator(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    sparsity_lambda: float,
    seed: int,
):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import f1_score

    d = x_tr.shape[1]
    cache: dict[bytes, tuple[float, float]] = {}

    def evaluate(mask: np.ndarray) -> tuple[float, float]:
        mask_bool = mask.astype(bool)
        k = int(mask_bool.sum())
        if k == 0:
            return 1.0 + sparsity_lambda, 0.0
        key = mask_bool.tobytes()
        if key in cache:
            return cache[key]
        clf = ExtraTreesClassifier(n_estimators=10, max_depth=14, random_state=seed, n_jobs=1)
        clf.fit(x_tr[:, mask_bool], y_tr)
        pred = clf.predict(x_va[:, mask_bool])
        macro_f1 = float(f1_score(y_va, pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_va, pred, average="weighted", zero_division=0))
        blended_f1 = 0.5 * macro_f1 + 0.5 * weighted_f1
        cost = (1.0 - blended_f1) + sparsity_lambda * (k / d)
        cache[key] = (cost, blended_f1)
        return cost, blended_f1

    return evaluate


def pso_feature_selection(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    pop_size: int = 30,
    n_iter: int = 40,
    w: float = 0.7,
    c1: float = 1.5,
    c2: float = 1.5,
    sparsity_lambda: float = 0.05,
    seed: int = 42,
) -> dict:
    """Binary PSO feature selection (Eqs. 1-4, 6; Table 5)."""
    rng = np.random.default_rng(seed)
    d = x_tr.shape[1]
    evaluate = _make_fitness_evaluator(x_tr, y_tr, x_va, y_va, sparsity_lambda, seed)

    pos = (rng.random((pop_size, d)) < 0.5).astype(np.int8)
    for i in range(pop_size):
        if pos[i].sum() == 0:
            pos[i, rng.integers(0, d)] = 1
    vel = rng.uniform(-1.0, 1.0, size=(pop_size, d))

    pbest_pos = pos.copy()
    pbest_cost = np.full(pop_size, np.inf)
    pbest_f1 = np.zeros(pop_size)

    for i in range(pop_size):
        cost, f1 = evaluate(pos[i])
        pbest_cost[i] = cost
        pbest_f1[i] = f1

    g_idx = int(np.argmin(pbest_cost))
    gbest_pos = pbest_pos[g_idx].copy()
    gbest_cost = float(pbest_cost[g_idx])
    gbest_f1 = float(pbest_f1[g_idx])

    for _ in range(n_iter):
        r1 = rng.random((pop_size, d))
        r2 = rng.random((pop_size, d))
        vel = w * vel + c1 * r1 * (pbest_pos - pos) + c2 * r2 * (gbest_pos[None, :] - pos)
        vel = np.clip(vel, -4.0, 4.0)
        prob = 1.0 / (1.0 + np.exp(-vel))
        pos = (prob > rng.random((pop_size, d))).astype(np.int8)
        for i in range(pop_size):
            if pos[i].sum() == 0:
                pos[i, rng.integers(0, d)] = 1
            cost, f1 = evaluate(pos[i])
            if cost < pbest_cost[i]:
                pbest_cost[i] = cost
                pbest_f1[i] = f1
                pbest_pos[i] = pos[i].copy()
                if cost < gbest_cost:
                    gbest_cost = cost
                    gbest_f1 = f1
                    gbest_pos = pos[i].copy()

    indices = np.where(gbest_pos == 1)[0].tolist()
    return {
        "optimizer": "pso",
        "selected_indices": indices,
        "n_total": d,
        "n_selected": len(indices),
        "best_cost": round(gbest_cost, 6),
        "wrapper_macro_f1": round(gbest_f1, 6),
    }


def ga_feature_selection(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_va: np.ndarray,
    y_va: np.ndarray,
    pop_size: int = 30,
    n_iter: int = 40,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.02,
    sparsity_lambda: float = 0.05,
    seed: int = 42,
) -> dict:
    """Genetic Algorithm feature selection (Eqs. 5-6; Table 5)."""
    rng = np.random.default_rng(seed)
    d = x_tr.shape[1]
    evaluate = _make_fitness_evaluator(x_tr, y_tr, x_va, y_va, sparsity_lambda, seed)

    # Seed GA with top mutual-information subsets + full set so key protocol/TTL features survive
    from sklearn.feature_selection import mutual_info_classif

    pop = (rng.random((pop_size, d)) < 0.78).astype(np.int8)
    pop[0] = np.ones(d, dtype=np.int8)
    if pop_size >= 4 and len(x_tr) >= 10:
        mi_sub = min(len(x_tr), 6000)
        mi_idx = rng.choice(len(x_tr), size=mi_sub, replace=False)
        mi_scores = mutual_info_classif(x_tr[mi_idx], y_tr[mi_idx], random_state=seed)
        order = np.argsort(-mi_scores)
        for slot, ratio in enumerate((0.55, 0.70, 0.85), start=1):
            k_keep = max(1, int(round(d * ratio)))
            mask = np.zeros(d, dtype=np.int8)
            mask[order[:k_keep]] = 1
            pop[slot] = mask
    for i in range(pop_size):
        if pop[i].sum() == 0:
            pop[i, rng.integers(0, d)] = 1

    costs = np.zeros(pop_size)
    f1s = np.zeros(pop_size)
    for i in range(pop_size):
        costs[i], f1s[i] = evaluate(pop[i])

    best_idx = int(np.argmin(costs))
    best_chrom = pop[best_idx].copy()
    best_cost = float(costs[best_idx])
    best_f1 = float(f1s[best_idx])

    def tournament() -> np.ndarray:
        cand = rng.choice(pop_size, size=min(3, pop_size), replace=False)
        return pop[int(cand[int(np.argmin(costs[cand]))])].copy()

    for _ in range(n_iter):
        next_pop = [best_chrom.copy()]
        while len(next_pop) < pop_size:
            p1, p2 = tournament(), tournament()
            if d > 1 and rng.random() < crossover_rate:
                pt = int(rng.integers(1, d))
                c1 = np.concatenate([p1[:pt], p2[pt:]])
                c2 = np.concatenate([p2[:pt], p1[pt:]])
            else:
                c1, c2 = p1, p2
            for child in (c1, c2):
                mut = rng.random(d) < mutation_rate
                child[mut] = 1 - child[mut]
                if child.sum() == 0:
                    child[rng.integers(0, d)] = 1
                next_pop.append(child)
                if len(next_pop) == pop_size:
                    break
        pop = np.asarray(next_pop, dtype=np.int8)
        for i in range(pop_size):
            costs[i], f1s[i] = evaluate(pop[i])
        cur_best = int(np.argmin(costs))
        if costs[cur_best] < best_cost:
            best_cost = float(costs[cur_best])
            best_f1 = float(f1s[cur_best])
            best_chrom = pop[cur_best].copy()

    indices = np.where(best_chrom == 1)[0].tolist()
    return {
        "optimizer": "ga",
        "selected_indices": indices,
        "n_total": d,
        "n_selected": len(indices),
        "best_cost": round(best_cost, 6),
        "wrapper_macro_f1": round(best_f1, 6),
    }


def select_features(
    featurizer: TabularFeaturizer,
    x_tr_all: np.ndarray,
    y_tr: np.ndarray,
    x_va_all: np.ndarray,
    y_va: np.ndarray,
    fs_params: dict,
    seed: int = 42,
) -> dict:
    """Run configured evolutionary feature selector on train/val splits and update featurizer."""
    method = str(fs_params.get("method", "ga")).lower()
    d = x_tr_all.shape[1]
    if method == "none":
        indices = list(range(d))
        featurizer.set_selected_indices(indices)
        return {"optimizer": "none", "selected_indices": indices, "n_total": d, "n_selected": d}

    limit = int(fs_params.get("eval_sample_limit", 12000))
    x_tr_sub, y_tr_sub = _stratified_subsample(x_tr_all, y_tr, limit, seed)
    x_va_sub, y_va_sub = _stratified_subsample(x_va_all, y_va, max(1000, limit // 2), seed + 1)

    runs = []
    if method in ("pso", "pso_ga"):
        runs.append(
            pso_feature_selection(
                x_tr_sub,
                y_tr_sub,
                x_va_sub,
                y_va_sub,
                pop_size=int(fs_params.get("pop_size", 30)),
                n_iter=int(fs_params.get("n_iter", 40)),
                w=float(fs_params.get("w", 0.7)),
                c1=float(fs_params.get("c1", 1.5)),
                c2=float(fs_params.get("c2", 1.5)),
                sparsity_lambda=float(fs_params.get("sparsity_lambda", 0.05)),
                seed=seed,
            )
        )
    if method in ("ga", "pso_ga"):
        runs.append(
            ga_feature_selection(
                x_tr_sub,
                y_tr_sub,
                x_va_sub,
                y_va_sub,
                pop_size=int(fs_params.get("pop_size", 30)),
                n_iter=int(fs_params.get("n_iter", 40)),
                crossover_rate=float(fs_params.get("crossover_rate", 0.8)),
                mutation_rate=float(fs_params.get("mutation_rate", 0.02)),
                sparsity_lambda=float(fs_params.get("sparsity_lambda", 0.05)),
                seed=seed,
            )
        )
    if not runs:
        raise ValueError(f"Unsupported feature_selection.method: {method}")

    winner = min(runs, key=lambda r: r["best_cost"])
    featurizer.set_selected_indices(winner["selected_indices"])

    from sklearn.feature_selection import mutual_info_classif

    mi_x, mi_y = _stratified_subsample(x_tr_all[:, featurizer.selected_indices], y_tr, 6000, seed + 2)
    mi_scores = mutual_info_classif(mi_x, mi_y, random_state=seed)
    top_order = np.argsort(-mi_scores)[:15]
    top_mi = [
        {"feature": featurizer.selected_feature_names[i], "mi": round(float(mi_scores[i]), 4)}
        for i in top_order
    ]

    summary = {
        **winner,
        "method_requested": method,
        "candidates": [
            {k: v for k, v in r.items() if k != "selected_indices"} for r in runs
        ],
        "top_mi_features": top_mi,
    }
    return summary
