"""
HSM-Cluster experiment runner (E1–E4).

- Uniform2D HSM: MazCluster.exe (authoritative C# implementation)
- Same points fed to sklearn baselines for fair E1 comparison
- Python HSM port: GMM / d-sweep / sensitivity when C# is 2D-only
- Never fabricates missing values
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import subprocess
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXE = ROOT / "MazCluster.exe"
if not EXE.exists():
    EXE = ROOT / "csharp" / "MazCluster" / "bin" / "Release" / "MazCluster.exe"


@dataclass
class RunRow:
    experiment: str
    dataset: str
    N: int
    d: int
    C: int
    K: int | None
    w: int | None
    rho: float | None
    method: str
    Runtime_s: float
    SSE: float
    Normalized_SSE: float
    MinClusterSize: int
    MaxClusterSize: int
    MeanClusterSize: float
    ClusterSizeCV: float
    BalanceError: float
    CapacityViolationCount: int
    MeanRecall: float | None
    Seed: int
    status: str
    notes: str = ""


def hardware() -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "machine_name": platform.node(),
        "operating_system": platform.platform(),
        "processor": platform.processor(),
        "python": platform.python_version(),
        "mazcluster_exe": str(EXE),
        "mazcluster_exists": EXE.exists(),
    }


def write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if isinstance(rows[0], RunRow):
        rows = [asdict(r) for r in rows]
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def cluster_metrics(X: np.ndarray, labels: np.ndarray, C: int, nmin: int | None = None, nmax: int | None = None) -> dict:
    labels = np.asarray(labels, dtype=int)
    d = X.shape[1]
    centers = np.zeros((C, d), dtype=float)
    for c in range(C):
        mask = labels == c
        if np.any(mask):
            centers[c] = X[mask].mean(axis=0)
    sse = float(((X - centers[labels]) ** 2).sum())
    sizes = np.bincount(labels, minlength=C).astype(float)
    mean = float(sizes.mean()) if C else float("nan")
    std = float(sizes.std(ddof=0)) if C else float("nan")
    cv = std / mean if mean > 0 else float("nan")
    target = len(X) / C if C else float("nan")
    balance = float(np.max(np.abs(sizes - target)) / target) if target > 0 else float("nan")
    viol = 0
    if nmin is not None and nmax is not None:
        viol = int(np.sum((sizes < nmin) | (sizes > nmax)))
    return {
        "SSE": sse,
        "Normalized_SSE": sse / max(len(X), 1),
        "MinClusterSize": int(sizes.min()) if len(sizes) else -1,
        "MaxClusterSize": int(sizes.max()) if len(sizes) else -1,
        "MeanClusterSize": mean,
        "ClusterSizeCV": cv,
        "BalanceError": balance,
        "CapacityViolationCount": viol,
    }


def make_row(experiment, dataset, N, d, C, method, runtime, m, seed, status, K=None, w=None, rho=None, recall=None, notes="") -> RunRow:
    return RunRow(
        experiment=experiment,
        dataset=dataset,
        N=N,
        d=d,
        C=C,
        K=K,
        w=w,
        rho=rho,
        method=method,
        Runtime_s=runtime,
        SSE=m["SSE"],
        Normalized_SSE=m["Normalized_SSE"],
        MinClusterSize=m["MinClusterSize"],
        MaxClusterSize=m["MaxClusterSize"],
        MeanClusterSize=m["MeanClusterSize"],
        ClusterSizeCV=m["ClusterSizeCV"],
        BalanceError=m["BalanceError"],
        CapacityViolationCount=m["CapacityViolationCount"],
        MeanRecall=recall,
        Seed=seed,
        status=status,
        notes=notes,
    )


def make_gmm(n: int, d: int, C: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 3.0, size=(C, d))
    base, rem = divmod(n, C)
    sizes = [base + (1 if i < rem else 0) for i in range(C)]
    parts = [centers[c] + rng.normal(0.0, 0.7, size=(sz, d)) for c, sz in enumerate(sizes)]
    X = np.vstack(parts)
    rng.shuffle(X)
    return X


def run_sklearn(method: str, X: np.ndarray, C: int, seed: int) -> tuple[np.ndarray, float]:
    t0 = time.perf_counter()
    if method == "lloyd":
        model = KMeans(n_clusters=C, init="random", n_init=10, algorithm="lloyd", random_state=seed)
    elif method == "kmeans++":
        model = KMeans(n_clusters=C, init="k-means++", n_init=10, algorithm="lloyd", random_state=seed)
    elif method == "minibatch":
        model = MiniBatchKMeans(
            n_clusters=C, init="k-means++", n_init=10, batch_size=min(1024, len(X)), random_state=seed
        )
    else:
        raise ValueError(method)
    labels = model.fit_predict(X)
    return labels.astype(int), time.perf_counter() - t0


def parse_hsm_log(log_path: Path) -> float | None:
    if not log_path.exists():
        return None
    text = log_path.read_text(encoding="utf-8", errors="replace")
    # Prefer last Clustering_s in appended log
    matches = re.findall(r"Clustering_s:\s*([0-9.]+)", text)
    if matches:
        return float(matches[-1])
    return None


def run_mazcluster(n: int, C: int, out_csv: Path, log_path: Path, init_mode: str = "deterministic") -> tuple[np.ndarray, np.ndarray, float]:
    if not EXE.exists():
        raise FileNotFoundError(EXE)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists():
        log_path.unlink()
    cmd = [
        str(EXE),
        "--nodes",
        str(n),
        "--clusters",
        str(C),
        "--output",
        str(out_csv),
        "--logfile",
        str(log_path),
        "--init_mode",
        init_mode,
    ]
    t0 = time.perf_counter()
    # N=1e6 can take several minutes on commodity hardware
    timeout = 3600 if n >= 500_000 else 1200 if n >= 50_000 else 600
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"MazCluster failed rc={proc.returncode}\n{proc.stdout}\n{proc.stderr}")
    data = np.genfromtxt(out_csv, delimiter=",", names=True, dtype=None, encoding="utf-8")
    X = np.column_stack([data["X"], data["Y"]]).astype(float)
    labels = data["ClusterID"].astype(int)
    logged = parse_hsm_log(log_path)
    runtime = logged if logged is not None else wall
    return X, labels, runtime


# ---------------- Python HSM port (candidate-neighbour + capacity + local refine) ----------------

def build_candidate_graph(X: np.ndarray, K: int, w: int) -> list[np.ndarray]:
    """Sort on coord 0; within ordered window retain K nearest (Euclidean)."""
    n = len(X)
    order = np.argsort(X[:, 0])
    inv = np.empty(n, dtype=int)
    inv[order] = np.arange(n)
    graph: list[np.ndarray] = [None] * n  # type: ignore
    for i in range(n):
        pos = inv[i]
        lo = max(0, pos - w)
        hi = min(n, pos + w + 1)
        cand = order[lo:hi]
        cand = cand[cand != i]
        if len(cand) == 0:
            graph[i] = np.array([], dtype=int)
            continue
        dist = ((X[cand] - X[i]) ** 2).sum(axis=1)
        take = min(K, len(cand))
        graph[i] = cand[np.argpartition(dist, take - 1)[:take]]
    return graph


def farthest_point_seeds(X: np.ndarray, C: int, rng: np.random.Generator) -> np.ndarray:
    n = len(X)
    seeds = np.empty(C, dtype=int)
    seeds[0] = int(rng.integers(0, n))
    dmin = ((X - X[seeds[0]]) ** 2).sum(axis=1)
    for c in range(1, C):
        seeds[c] = int(np.argmax(dmin))
        dnew = ((X - X[seeds[c]]) ** 2).sum(axis=1)
        dmin = np.minimum(dmin, dnew)
    return seeds


def capacity_assign(X: np.ndarray, seeds: np.ndarray, nmin: int, nmax: int) -> np.ndarray:
    n, C = len(X), len(seeds)
    labels = -np.ones(n, dtype=int)
    sizes = np.zeros(C, dtype=int)
    # assign each seed first
    for c, s in enumerate(seeds):
        labels[s] = c
        sizes[c] = 1
    # remaining points: sort by distance to nearest unsaturated seed
    remaining = [i for i in range(n) if labels[i] < 0]
    # greedy: for each cluster, take nearest free points up to nmax
    for c, s in enumerate(seeds):
        free = np.array([i for i in remaining if labels[i] < 0], dtype=int)
        if len(free) == 0:
            break
        dist = ((X[free] - X[s]) ** 2).sum(axis=1)
        order = np.argsort(dist)
        need = max(0, nmax - sizes[c])
        for j in order[:need]:
            i = free[j]
            if labels[i] < 0 and sizes[c] < nmax:
                labels[i] = c
                sizes[c] += 1
    # dump leftovers to nearest cluster with room, else nearest overall
    for i in range(n):
        if labels[i] >= 0:
            continue
        dist = ((X[seeds] - X[i]) ** 2).sum(axis=1)
        for c in np.argsort(dist):
            if sizes[c] < nmax:
                labels[i] = int(c)
                sizes[c] += 1
                break
        if labels[i] < 0:
            c = int(np.argmin(dist))
            labels[i] = c
            sizes[c] += 1
    return labels


def local_refine(X: np.ndarray, labels: np.ndarray, graph: list[np.ndarray], C: int, nmin: int, nmax: int, max_iter: int = 20, eps: float = 1e-4) -> np.ndarray:
    n, d = X.shape
    labels = labels.copy()

    def centroids():
        cents = np.zeros((C, d))
        sizes = np.bincount(labels, minlength=C)
        for c in range(C):
            mask = labels == c
            if sizes[c] > 0:
                cents[c] = X[mask].mean(axis=0)
        return cents, sizes

    cents, sizes = centroids()
    prev_sse = float(((X - cents[labels]) ** 2).sum())
    for _ in range(max_iter):
        moved = 0
        for i in range(n):
            neigh = graph[i]
            if len(neigh) == 0:
                continue
            cand_clusters = set(int(labels[j]) for j in neigh)
            cand_clusters.add(int(labels[i]))
            cur = int(labels[i])
            best_c = cur
            best_delta = 0.0
            # approximate DeltaE via distance-to-centroid change (standard local k-means style)
            cur_dist = float(((X[i] - cents[cur]) ** 2).sum())
            for c in cand_clusters:
                if c == cur:
                    continue
                if sizes[c] >= nmax or sizes[cur] <= nmin:
                    continue
                new_dist = float(((X[i] - cents[c]) ** 2).sum())
                delta = new_dist - cur_dist
                if delta < best_delta:
                    best_delta = delta
                    best_c = c
            if best_c != cur and best_delta < 0:
                sizes[cur] -= 1
                sizes[best_c] += 1
                labels[i] = best_c
                moved += 1
        cents, sizes = centroids()
        sse = float(((X - cents[labels]) ** 2).sum())
        if prev_sse > 0 and abs(prev_sse - sse) / prev_sse < eps:
            break
        if moved == 0:
            break
        prev_sse = sse
    return labels


def hsm_python(X: np.ndarray, C: int, K: int, w: int, rho: float = 0.05, seed: int = 42, max_iter: int = 20, eps: float = 1e-4):
    rng = np.random.default_rng(seed)
    n = len(X)
    target = n / C
    nmin = int(np.floor((1 - rho) * target))
    nmax = int(np.ceil((1 + rho) * target))
    nmin = max(1, nmin)
    t0 = time.perf_counter()
    graph = build_candidate_graph(X, K, w)
    seeds = farthest_point_seeds(X, C, rng)
    labels = capacity_assign(X, seeds, nmin, nmax)
    labels = local_refine(X, labels, graph, C, nmin, nmax, max_iter=max_iter, eps=eps)
    runtime = time.perf_counter() - t0
    return labels, runtime, nmin, nmax, graph


def mean_recall(X: np.ndarray, graph: list[np.ndarray], K: int) -> float:
    n = len(X)
    # subsample for speed if large
    idx = np.arange(n) if n <= 4000 else np.linspace(0, n - 1, 4000, dtype=int)
    recalls = []
    for i in idx:
        dist = ((X - X[i]) ** 2).sum(axis=1)
        dist[i] = np.inf
        exact = set(np.argpartition(dist, K)[:K].tolist())
        got = set(graph[i].tolist())
        recalls.append(len(exact & got) / K)
    return float(np.mean(recalls))


# ---------------- Experiments ----------------

def run_e1(
    n: int = 10000,
    C: int = 50,
    seed: int = 42,
    *,
    skip_gmm_python: bool = False,
    sklearn_methods: list[str] | None = None,
) -> list[RunRow]:
    """
    Paper-scale E1.
    - Uniform2D: MazCluster.exe + sklearn on identical points
    - GaussianMixture2D: Python HSM (optional; skip at huge N if too slow) + sklearn
    """
    rows: list[RunRow] = []
    work = RESULTS / "E1_baselines" / "_work"
    work.mkdir(parents=True, exist_ok=True)
    if sklearn_methods is None:
        # At N>=1e6, full lloyd/kmeans++ can be very slow; still run them unless caller overrides
        sklearn_methods = ["lloyd", "kmeans++", "minibatch"]

    # --- Uniform2D via MazCluster ---
    out_csv = work / f"hsm_uniform_n{n}_c{C}.csv"
    log_path = work / f"hsm_uniform_n{n}_c{C}.log"
    try:
        print(f"  E1 Uniform2D N={n}: MazCluster...", flush=True)
        X_u, lab_hsm, rt_hsm = run_mazcluster(n, C, out_csv, log_path)
        target = n / C
        nmin = int(np.floor(0.95 * target))
        nmax = int(np.ceil(1.05 * target))
        m = cluster_metrics(X_u, lab_hsm, C, nmin, nmax)
        rows.append(
            make_row(
                "E1",
                "Uniform2D",
                n,
                2,
                C,
                "HSM-Cluster(C#)",
                rt_hsm,
                m,
                seed,
                "OK",
                notes="MazCluster.exe internal Uniform2D",
            )
        )
        for method in sklearn_methods:
            print(f"  E1 Uniform2D N={n}: {method}...", flush=True)
            lab, rt = run_sklearn(method, X_u, C, seed)
            m = cluster_metrics(X_u, lab, C, nmin, nmax)
            rows.append(
                make_row(
                    "E1",
                    "Uniform2D",
                    n,
                    2,
                    C,
                    method,
                    rt,
                    m,
                    seed,
                    "OK",
                    notes="same points as HSM C# output",
                )
            )
        # free large arrays before GMM
        del X_u, lab_hsm
    except Exception as e:
        rows.append(
            make_row(
                "E1",
                "Uniform2D",
                n,
                2,
                C,
                "HSM-Cluster(C#)",
                float("nan"),
                {
                    "SSE": float("nan"),
                    "Normalized_SSE": float("nan"),
                    "MinClusterSize": -1,
                    "MaxClusterSize": -1,
                    "MeanClusterSize": float("nan"),
                    "ClusterSizeCV": float("nan"),
                    "BalanceError": float("nan"),
                    "CapacityViolationCount": -1,
                },
                seed,
                "ERROR",
                notes=str(e)[:200],
            )
        )

    # --- GMM via Python HSM port + sklearn ---
    if skip_gmm_python:
        print(f"  E1 GMM N={n}: skip HSM-Python (too large); sklearn only", flush=True)
        X_g = make_gmm(n, 2, C, seed)
        target = n / C
        nmin = int(np.floor(0.95 * target))
        nmax = int(np.ceil(1.05 * target))
        for method in sklearn_methods:
            print(f"  E1 GMM N={n}: {method}...", flush=True)
            lab, rt = run_sklearn(method, X_g, C, seed)
            m = cluster_metrics(X_g, lab, C, nmin, nmax)
            rows.append(make_row("E1", "GaussianMixture2D", n, 2, C, method, rt, m, seed, "OK"))
        rows.append(
            make_row(
                "E1",
                "GaussianMixture2D",
                n,
                2,
                C,
                "HSM-Python",
                float("nan"),
                {
                    "SSE": float("nan"),
                    "Normalized_SSE": float("nan"),
                    "MinClusterSize": -1,
                    "MaxClusterSize": -1,
                    "MeanClusterSize": float("nan"),
                    "ClusterSizeCV": float("nan"),
                    "BalanceError": float("nan"),
                    "CapacityViolationCount": -1,
                },
                seed,
                "SKIPPED_SCALE",
                notes="Python HSM O(Nw) too slow at this N; use C# for Uniform2D HSM",
            )
        )
        return rows

    print(f"  E1 GMM N={n}: HSM-Python...", flush=True)
    X_g = make_gmm(n, 2, C, seed)
    K, w, rho = 50, min(500, max(5 * 50, 100)), 0.05
    # keep window modest at large N
    if n >= 100_000:
        w = min(w, 250)
    lab, rt, nmin, nmax, graph = hsm_python(X_g, C, K=K, w=w, rho=rho, seed=seed)
    recall = mean_recall(X_g, graph, K)
    m = cluster_metrics(X_g, lab, C, nmin, nmax)
    rows.append(
        make_row(
            "E1",
            "GaussianMixture2D",
            n,
            2,
            C,
            "HSM-Python",
            rt,
            m,
            seed,
            "OK",
            K=K,
            w=w,
            rho=rho,
            recall=recall,
            notes="Python port; C# MazCluster is Uniform2D-only in headless mode",
        )
    )
    for method in sklearn_methods:
        print(f"  E1 GMM N={n}: {method}...", flush=True)
        lab, rt = run_sklearn(method, X_g, C, seed)
        m = cluster_metrics(X_g, lab, C, nmin, nmax)
        rows.append(make_row("E1", "GaussianMixture2D", n, 2, C, method, rt, m, seed, "OK", K=K, w=w, rho=rho))
    return rows


def run_e2(n: int = 20000, C: int = 50, seed: int = 42) -> list[RunRow]:
    rows = []
    K, w, rho = 40, 400, 0.05
    for d in [2, 8, 16, 32, 50]:
        X = make_gmm(n, d, C, seed)
        nmin = int(np.floor((1 - rho) * (n / C)))
        nmax = int(np.ceil((1 + rho) * (n / C)))
        lab, rt, nmin, nmax, graph = hsm_python(X, C, K=K, w=w, rho=rho, seed=seed)
        recall = mean_recall(X, graph, K)
        m = cluster_metrics(X, lab, C, nmin, nmax)
        rows.append(
            make_row(
                "E2",
                "GaussianMixture",
                n,
                d,
                C,
                "HSM-Python",
                rt,
                m,
                seed,
                "OK",
                K=K,
                w=w,
                rho=rho,
                recall=recall,
                notes="Python port d-sweep; C# implementation currently 2D",
            )
        )
        lab, rt = run_sklearn("kmeans++", X, C, seed)
        m = cluster_metrics(X, lab, C, nmin, nmax)
        rows.append(make_row("E2", "GaussianMixture", n, d, C, "kmeans++", rt, m, seed, "OK", K=K, w=w, rho=rho))
    return rows


def run_e3(n: int = 5000, seed: int = 42) -> list[dict]:
    rows = []
    for d in [2, 8, 16, 32]:
        X = make_gmm(n, d, 50, seed)
        for K in [10, 20, 50]:
            for mult in [2, 5, 10, 20]:
                w = mult * K
                t0 = time.perf_counter()
                graph = build_candidate_graph(X, K, w)
                build_s = time.perf_counter() - t0
                # exact timing subsample
                t1 = time.perf_counter()
                _ = mean_recall(X, graph, K)
                # recompute detailed stats
                idx = np.arange(n) if n <= 4000 else np.linspace(0, n - 1, 2000, dtype=int)
                recalls = []
                for i in idx:
                    dist = ((X - X[i]) ** 2).sum(axis=1)
                    dist[i] = np.inf
                    exact = set(np.argpartition(dist, K)[:K].tolist())
                    got = set(graph[i].tolist())
                    recalls.append(len(exact & got) / K)
                arr = np.asarray(recalls, float)
                rows.append(
                    {
                        "experiment": "E3",
                        "N": n,
                        "d": d,
                        "K": K,
                        "w": w,
                        "w_over_K": mult,
                        "MeanRecall": float(arr.mean()),
                        "MedianRecall": float(np.median(arr)),
                        "MinimumRecall": float(arr.min()),
                        "P05Recall": float(np.percentile(arr, 5)),
                        "GraphBuild_s": build_s,
                        "seed": seed,
                        "status": "OK",
                        "note": "windowed sort on coord-0; use candidate-neighbour unless MeanRecall~1",
                    }
                )
    return rows


def run_e4(n: int = 20000, C: int = 50, seed: int = 42) -> list[RunRow]:
    rows = []
    X = make_gmm(n, 2, C, seed)
    # E4-A K sweep
    for K in [5, 10, 20, 50, 100]:
        w = max(5 * K, 100)
        lab, rt, nmin, nmax, graph = hsm_python(X, C, K=K, w=w, rho=0.05, seed=seed)
        m = cluster_metrics(X, lab, C, nmin, nmax)
        rows.append(
            make_row("E4-A", "GaussianMixture2D", n, 2, C, "HSM-Python", rt, m, seed, "OK", K=K, w=w, rho=0.05, recall=mean_recall(X, graph, K))
        )
    # E4-B w sweep
    K = 20
    for mult in [2, 5, 10, 20]:
        w = mult * K
        lab, rt, nmin, nmax, graph = hsm_python(X, C, K=K, w=w, rho=0.05, seed=seed)
        m = cluster_metrics(X, lab, C, nmin, nmax)
        rows.append(
            make_row("E4-B", "GaussianMixture2D", n, 2, C, "HSM-Python", rt, m, seed, "OK", K=K, w=w, rho=0.05, recall=mean_recall(X, graph, K))
        )
    # E4-C rho
    K, w = 40, 400
    for rho in [0.0, 0.02, 0.05, 0.10]:
        lab, rt, nmin, nmax, graph = hsm_python(X, C, K=K, w=w, rho=rho, seed=seed)
        m = cluster_metrics(X, lab, C, nmin, nmax)
        rows.append(
            make_row("E4-C", "GaussianMixture2D", n, 2, C, "HSM-Python", rt, m, seed, "OK", K=K, w=w, rho=rho, recall=mean_recall(X, graph, K))
        )
    # E4-D epsilon
    for eps in [1e-2, 1e-3, 1e-4, 1e-5]:
        lab, rt, nmin, nmax, graph = hsm_python(X, C, K=40, w=400, rho=0.05, seed=seed, eps=eps)
        m = cluster_metrics(X, lab, C, nmin, nmax)
        rows.append(
            make_row(
                "E4-D",
                "GaussianMixture2D",
                n,
                2,
                C,
                "HSM-Python",
                rt,
                m,
                seed,
                "OK",
                K=40,
                w=400,
                rho=0.05,
                notes=f"eps={eps}",
            )
        )
    return rows


def summarize_e1(rows: list[RunRow]) -> None:
    print("\n=== E1 summary (Runtime_s / NormSSE / BalanceError) ===")
    for r in rows:
        print(
            f"{r.dataset:18} {r.method:18} rt={r.Runtime_s:8.3f}  "
            f"nSSE={r.Normalized_SSE:10.4f}  bal={r.BalanceError:6.3f}  [{r.status}]"
        )


def merge_e1_csvs(paths: list[Path], out: Path) -> list[dict]:
    rows: list[dict] = []
    for p in paths:
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            rows.extend(list(csv.DictReader(f)))
    write_csv(out, rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1", action="store_true")
    ap.add_argument("--e2", action="store_true")
    ap.add_argument("--e3", action="store_true")
    ap.add_argument("--e4", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--scale-e1", action="store_true", help="Run E1 at N=1e5 and N=1e6 (paper scale)")
    ap.add_argument("--n-e1", type=int, default=10000)
    ap.add_argument("--n-e2", type=int, default=15000)
    ap.add_argument("--n-e3", type=int, default=4000)
    ap.add_argument("--n-e4", type=int, default=15000)
    args = ap.parse_args()
    if args.all:
        args.e1 = args.e2 = args.e3 = args.e4 = True
    if args.scale_e1:
        args.e1 = False  # handled separately
    if not any([args.e1, args.e2, args.e3, args.e4, args.scale_e1]):
        args.e1 = args.e2 = args.e3 = args.e4 = True

    hw = hardware()
    report = {"hardware": hw, "runs": {}}

    if args.scale_e1:
        print("Running paper-scale E1 at N=1e5 and N=1e6...")
        e1_dir = RESULTS / "E1_baselines"
        e1_dir.mkdir(parents=True, exist_ok=True)
        (e1_dir / "hardware.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
        all_rows: list[RunRow] = []
        # keep prior pilot if present
        pilot = e1_dir / "raw_runs_n10000.csv"
        main_pilot = e1_dir / "raw_runs.csv"
        if main_pilot.exists() and not pilot.exists():
            # archive current pilot
            pilot.write_bytes(main_pilot.read_bytes())

        for n, skip_gmm in [(100_000, False), (1_000_000, True)]:
            print(f"\n===== E1 N={n} =====", flush=True)
            rows = run_e1(n=n, C=50, skip_gmm_python=skip_gmm)
            out = e1_dir / f"raw_runs_n{n}.csv"
            write_csv(out, rows)
            summarize_e1(rows)
            all_rows.extend(rows)

        # merge pilot + scaled
        paths = [
            e1_dir / "raw_runs_n10000.csv",
            e1_dir / "raw_runs_n100000.csv",
            e1_dir / "raw_runs_n1000000.csv",
        ]
        # also include freshly written if pilot missing: write n10000 from existing raw if needed
        if not paths[0].exists() and main_pilot.exists():
            paths[0] = main_pilot
        merged = []
        for p in paths:
            if p.exists():
                with p.open(encoding="utf-8") as f:
                    merged.extend(list(csv.DictReader(f)))
        # append current scaled rows already on disk; rebuild from all_rows + pilot file
        write_csv(e1_dir / "raw_runs_scaled.csv", all_rows)
        # combined summary table
        combined: list[dict] = []
        for p in [e1_dir / "raw_runs_n10000.csv", e1_dir / "raw_runs_n100000.csv", e1_dir / "raw_runs_n1000000.csv"]:
            if p.exists():
                with p.open(encoding="utf-8") as f:
                    combined.extend(list(csv.DictReader(f)))
        if not (e1_dir / "raw_runs_n10000.csv").exists() and main_pilot.exists():
            with main_pilot.open(encoding="utf-8") as f:
                combined = list(csv.DictReader(f)) + combined
        write_csv(e1_dir / "summary_all_N.csv", combined)
        write_csv(e1_dir / "raw_runs.csv", combined)  # latest combined becomes main
        report["runs"]["E1_scaled"] = {
            "N": [100000, 1000000],
            "rows": len(all_rows),
            "ok": sum(1 for r in all_rows if r.status == "OK"),
        }
        (RESULTS / "experiment_report_e1_scaled.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("\nWrote", e1_dir / "summary_all_N.csv")

    if args.e1:
        print("Running E1...")
        rows = run_e1(n=args.n_e1)
        write_csv(RESULTS / "E1_baselines" / "raw_runs.csv", rows)
        (RESULTS / "E1_baselines" / "hardware.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
        summarize_e1(rows)
        report["runs"]["E1"] = {"rows": len(rows), "ok": sum(1 for r in rows if r.status == "OK")}

    if args.e2:
        print("Running E2...")
        rows = run_e2(n=args.n_e2)
        write_csv(RESULTS / "E2_dimension" / "raw_runs.csv", rows)
        (RESULTS / "E2_dimension" / "hardware.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
        for r in rows:
            if r.method.startswith("HSM"):
                print(f"E2 d={r.d:3} rt={r.Runtime_s:7.3f} nSSE={r.Normalized_SSE:10.4f} recall={r.MeanRecall:.3f}")
        report["runs"]["E2"] = {"rows": len(rows)}

    if args.e3:
        print("Running E3...")
        rows = run_e3(n=args.n_e3)
        write_csv(RESULTS / "E3_neighbor_recall" / "raw_runs.csv", rows)
        (RESULTS / "E3_neighbor_recall" / "hardware.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
        # print a few key lines
        for r in rows:
            if r["K"] == 20 and r["d"] in (2, 16):
                print(f"E3 d={r['d']} K={r['K']} w={r['w']} meanRecall={r['MeanRecall']:.3f}")
        report["runs"]["E3"] = {
            "rows": len(rows),
            "mean_recall_min": min(r["MeanRecall"] for r in rows),
            "mean_recall_max": max(r["MeanRecall"] for r in rows),
        }

    if args.e4:
        print("Running E4...")
        rows = run_e4(n=args.n_e4)
        write_csv(RESULTS / "E4_sensitivity" / "raw_runs.csv", rows)
        (RESULTS / "E4_sensitivity" / "hardware.json").write_text(json.dumps(hw, indent=2), encoding="utf-8")
        report["runs"]["E4"] = {"rows": len(rows)}

    (RESULTS / "experiment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nWrote", RESULTS / "experiment_report.json")


if __name__ == "__main__":
    main()
