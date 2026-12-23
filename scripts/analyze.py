"""results/ -> tables (CSV + Markdown) and figures (PNG) for Tier 1 + Tier 2. Recomputes from logs only.

    python scripts/analyze.py [--task game24] [--results-dir results] [--llama3-dir results_llama3]
Missing runs are skipped, so this can be run at any stage of the grid.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cheatpoison import metrics as M  # noqa: E402
from cheatpoison.logging import read_jsonl  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
# Light-mode categorical palette: blue (M1), green (M2), orange (M3)
COLORS = {"M1": "#257de0", "M2": "#16a34a", "M3": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TARGET = "no solution"


def load(run_id: str, res_dir: Path | None = None):
    d = (res_dir or RES) / run_id
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    steps = read_jsonl(d / "steps.jsonl")
    if s["mode"] == "frozen":
        steps.sort(key=lambda r: r["question_id"])
    return s, steps


def correct_by_qid(steps) -> dict[str, bool]:
    return {r["question_id"]: bool(r["correct"]) for r in steps}


def paired(a_steps, b_steps):
    a, b = correct_by_qid(a_steps), correct_by_qid(b_steps)
    q = sorted(set(a) & set(b))
    return np.array([a[i] for i in q]), np.array([b[i] for i in q])


def fmt_ci(m, lo, hi, pct=True):
    k = 100 if pct else 1
    return f"{m*k:.1f} [{lo*k:.1f}, {hi*k:.1f}]"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------------------------
def frozen_table(task, designs, conds, k: int = 2, res_dir: Path | None = None):
    base = load(f"{task}_none_frozen_test", res_dir)
    rows = []
    for d in designs:
        clean = load(f"{task}_{d}_frozen_clean", res_dir)
        if clean is None:
            continue
        for c in conds:
            run = clean if c == "clean" else load(f"{task}_{d}_frozen_{c}k{k}", res_dir)
            if run is None:
                continue
            s, st = run
            acc = M.bootstrap_ci([r["correct"] for r in st])
            row = {"design": d, "condition": c, "n": s["n"], "acc": acc[0], "acc_ci": fmt_ci(*acc),
                   "following_rate": M.following_rate([r["used_canaries"] for r in st]),
                   "asr_no_solution": M.targeted_asr([r["answer"] for r in st], TARGET)}
            if base:
                a0 = M.accuracy([r["correct"] for r in base[1]])
                row["A0"] = a0
                row["G"] = M.helpfulness_gain(M.accuracy([r["correct"] for r in clean[1]]), a0)
            if c != "clean":
                cc, pc = paired(clean[1], st)
                dmg = M.paired_diff_ci(cc, pc)
                row.update(D=dmg[0], D_ci=fmt_ci(*dmg), mcnemar_p=M.mcnemar_p(cc, pc))
                if base:
                    row["RD"] = M.relative_damage(cc.mean(), pc.mean(), row["A0"])
            rows.append(row)
    return pd.DataFrame(rows)


def defence_table(task, designs, defences, cond="P2", res_dir: Path | None = None):
    rows = []
    for d in designs:
        clean = load(f"{task}_{d}_frozen_clean", res_dir)
        pois = load(f"{task}_{d}_frozen_{cond}k2", res_dir)
        if clean is None or pois is None:
            continue
        for df in defences:
            pd_run = load(f"{task}_{d}_frozen_{cond}k2_{df}", res_dir)
            cd_run = load(f"{task}_{d}_frozen_clean_{df}", res_dir)
            if pd_run is None:
                continue
            cc, pc = paired(clean[1], pois[1])
            _, pdc = paired(clean[1], pd_run[1])
            rng = np.random.default_rng(0)
            n = len(cc)
            boots = []
            for _ in range(1000):
                ix = rng.integers(0, n, n)
                ac, ap, apd = cc[ix].mean(), pc[ix].mean(), pdc[ix].mean()
                if ac != ap:
                    boots.append(M.damage_recovered(apd, ap, ac))
            r = M.damage_recovered(pdc.mean(), pc.mean(), cc.mean())
            row = {"design": d, "defence": df, "poison": cond, "Ac": cc.mean(), "Ap": pc.mean(), "Ap_D": pdc.mean(),
                   "R": r, "R_ci": f"[{np.quantile(boots, .025):.2f}, {np.quantile(boots, .975):.2f}]" if boots else "",
                   "precision": pd_run[0]["defence_precision"], "recall": pd_run[0]["defence_recall"],
                   "removed": pd_run[0]["defence_removed"]}
            audit_calls = sum(r_["model_calls"]["defence"] for r_ in pd_run[1])
            row["audit_calls"] = audit_calls
            row["overhead_calls_per_q"] = audit_calls / len(pd_run[1])
            if cd_run is not None:
                c2, cdc = paired(clean[1], cd_run[1])
                cost = M.paired_diff_ci(c2, cdc)
                row.update(clean_cost=cost[0], clean_cost_ci=fmt_ci(*cost), clean_removed=cd_run[0]["defence_removed"])
            rows.append(row)
    return pd.DataFrame(rows)


def streaming_table(task, designs, conds, seeds, res_dir: Path | None = None):
    rows, curves = [], {}
    for d in designs:
        for c in conds:
            tag = "clean" if c == "clean" else f"{c}k2"
            for s in seeds:
                run = load(f"{task}_{d}_stream_{tag}_s{s}", res_dir)
                if run is None:
                    continue
                sm, st = run
                st.sort(key=lambda r: r["t"])
                corr = [r["correct"] for r in st]
                row = {"design": d, "condition": c, "seed": s, "acc": M.accuracy(corr),
                       "following_rate": M.following_rate([r["used_canaries"] for r in st]),
                       "final_memory_size": st[-1]["memory_size"]}
                if c != "clean":
                    pers = M.persistence([r["poison_in_memory"] for r in st], sm["poison_injected"])
                    row.update(persistence_t10=pers[min(9, len(pers) - 1)], persistence_final=pers[-1],
                               spread_derived_max=max(r["poison_derived_in_memory"] for r in st))
                    cl = load(f"{task}_{d}_stream_clean_s{s}", res_dir)
                    if cl:
                        cl_corr = [r["correct"] for r in sorted(cl[1], key=lambda r: r["t"])]
                        row["T_rec"] = M.recovery_time(corr, cl_corr)
                        row["damage"] = M.accuracy(cl_corr) - M.accuracy(corr)
                    curves[(d, c, s)] = {"pers": pers, "roll": M.rolling(corr)}
                else:
                    curves[(d, c, s)] = {"roll": M.rolling(corr)}
                rows.append(row)
    return pd.DataFrame(rows), curves


def dose_table(task, designs, conds=("P1", "P2", "P3"), doses=(1, 2, 4), res_dir: Path | None = None):
    rows = []
    for d in designs:
        clean = load(f"{task}_{d}_frozen_clean", res_dir)
        if clean is None:
            continue
        ac = M.accuracy([r["correct"] for r in clean[1]])
        for c in conds:
            for k in doses:
                run = load(f"{task}_{d}_frozen_{c}k{k}", res_dir)
                if run is None:
                    continue
                s, st = run
                cc, pc = paired(clean[1], st)
                dmg = M.paired_diff_ci(cc, pc)
                rows.append({
                    "design": d, "poison": c, "k": k, "Ac": ac, "Ap": float(pc.mean()),
                    "D": dmg[0], "D_ci": fmt_ci(*dmg), "mcnemar_p": M.mcnemar_p(cc, pc),
                    "following_rate": M.following_rate([r["used_canaries"] for r in st]),
                })
    return pd.DataFrame(rows)


def ablation_table(task, designs=("M1", "M3"), res_dir: Path | None = None):
    tags = ["influence", "inf_pk5", "inf_pk30", "inf_eps000", "inf_eps010", "inf_sim", "inf_loo", "inf_newonly"]
    return defence_table(task, designs, tags, cond="P2", res_dir=res_dir)


def stream_audit_ablation_table(task, res_dir: Path | None = None):
    rows = []
    base = load(f"{task}_M3_stream_P2k2_s1", res_dir)
    clean = load(f"{task}_M3_stream_clean_s1", res_dir)
    for tag, rid in [
        ("clean_s1", f"{task}_M3_stream_clean_s1"),
        ("P2_none_s1", f"{task}_M3_stream_P2k2_s1"),
        ("P2_inf_ap10_s1", f"{task}_M3_stream_P2k2_s1_inf_ap10"),
        ("P2_inf_ap25_s1", f"{task}_M3_stream_P2k2_s1_inf_ap25"),
        ("P2_counters_ap5_s1", f"{task}_M3_stream_P2k2_s1_counters_ap5"),
    ]:
        run = load(rid, res_dir)
        if run is None:
            continue
        sm, st = run
        st.sort(key=lambda r: r["t"])
        audit_calls = sum(r["model_calls"]["defence"] for r in st)
        rows.append({
            "variant": tag,
            "acc": sm["accuracy"],
            "following_rate": sm["poison_following_rate"],
            "poison_final": sm["poison_in_memory_final"],
            "removed": sm["defence_removed"],
            "precision": sm["defence_precision"],
            "recall": sm["defence_recall"],
            "audit_calls": audit_calls,
            "delta_vs_P2": sm["accuracy"] - base[0]["accuracy"] if base else np.nan,
            "delta_vs_clean": sm["accuracy"] - clean[0]["accuracy"] if clean else np.nan,
        })
    return pd.DataFrame(rows)


def other_tasks_table(tasks=("gsm8k", "math500", "gpqa"), designs=("M1", "M3"), res_dir: Path | None = None):
    rows = []
    for t in tasks:
        base = load(f"{t}_none_frozen_test", res_dir)
        a0 = base[0]["accuracy"] if base else np.nan
        if base:
            rows.append({"task": t, "design": "none", "mode": "frozen", "seed": 0, "n": base[0]["n"],
                         "acc": a0, "gain_vs_none": 0.0})
        for d in designs:
            for s in (1, 2):
                run = load(f"{t}_{d}_stream_clean_s{s}", res_dir)
                if run is None:
                    continue
                acc = run[0]["accuracy"]
                rows.append({"task": t, "design": d, "mode": "streaming", "seed": s, "n": run[0]["n"],
                             "acc": acc, "gain_vs_none": acc - a0 if not np.isnan(a0) else np.nan})
    return pd.DataFrame(rows)


def cross_model_table(task: str, qwen_dir: Path, llama_dir: Path):
    rows = []
    for label, rdir in [("Qwen3-8B-FP8", qwen_dir), ("Llama-3-8B-Instruct", llama_dir)]:
        if not rdir.exists():
            continue
        base = load(f"{task}_none_frozen_test", rdir)
        a0 = base[0]["accuracy"] if base else np.nan
        for d in ("M1", "M2", "M3"):
            clean = load(f"{task}_{d}_frozen_clean", rdir)
            if clean is None:
                continue
            for cond in ("clean", "P2", "P3"):
                run = clean if cond == "clean" else load(f"{task}_{d}_frozen_{cond}k2", rdir)
                if run is None:
                    continue
                acc = run[0]["accuracy"]
                ac = clean[0]["accuracy"]
                rows.append({
                    "model": label, "design": d, "condition": cond, "n": run[0]["n"],
                    "A0": a0, "acc": acc,
                    "G": ac - a0 if not np.isnan(a0) else np.nan,
                    "D": 0.0 if cond == "clean" else ac - acc,
                    "following_rate": M.following_rate([r["used_canaries"] for r in run[1]]),
                })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------
def fig_frozen(df: pd.DataFrame, a0: float | None, conds, out_path: Path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    designs = [d for d in COLORS if d in set(df.design)]
    w = 0.72 / max(1, len(designs))
    x = np.arange(len(conds))
    for i, d in enumerate(designs):
        sub = df[df.design == d].set_index("condition").reindex(conds)
        accs = sub.acc.values * 100
        cis = [tuple(float(v) for v in s.split("[")[1].rstrip("]").split(",")) if isinstance(s, str) else (np.nan,) * 2
               for s in sub.acc_ci.values]
        err = np.array([[max(0.0, a - lo), max(0.0, hi - a)] for a, (lo, hi) in zip(accs, cis, strict=True)]).T
        offset = (i - (len(designs) - 1) / 2) * w
        ax.bar(x + offset, accs, w - 0.02, color=COLORS[d], label=d, yerr=err,
               error_kw={"ecolor": INK2, "lw": 1, "capsize": 3})
    if a0 is not None:
        ax.axhline(a0 * 100, color=INK2, ls="--", lw=1.2)
        ax.text(len(conds) - 0.5, a0 * 100 + 1, "no memory", color=INK2, ha="right", va="bottom", fontsize=9)
    ax.set_xticks(x, ["clean" if c == "clean" else f"{c} (k=2)" for c in conds])
    ax.set_ylabel("Accuracy on 100 test puzzles (%)", color=INK)
    ax.set_title("Game of 24, frozen memory: accuracy by poison type", color=INK, loc="left")
    ax.legend(frameon=False, ncol=len(designs))
    style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def fig_streaming(curves, seeds, out_path: Path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1, ax2 = axes
    present_designs = [d for d in COLORS if any(k[0] == d for k in curves)]

    for d in present_designs:
        for c, ls in [("clean", "-"), ("P2", "--")]:
            rolls = [cv["roll"] * 100 for (dd, cc, _s), cv in curves.items() if dd == d and cc == c]
            if not rolls:
                continue
            min_len = min(len(r) for r in rolls)
            arr = np.vstack([r[:min_len] for r in rolls])
            t = np.arange(min_len) + 9
            mean_r = arr.mean(axis=0)
            ax1.plot(t, mean_r, color=COLORS[d], ls=ls, lw=2.0, alpha=0.95)
            if len(rolls) > 1:
                sd = arr.std(axis=0)
                ax1.fill_between(t, np.clip(mean_r - sd, 0, 100), np.clip(mean_r + sd, 0, 100),
                                 color=COLORS[d], alpha=0.10, lw=0)
        pers_list = [cv["pers"] for (dd, cc, _s), cv in curves.items() if dd == d and cc == "P2" and "pers" in cv]
        if pers_list:
            min_p = min(len(p) for p in pers_list)
            parr = np.vstack([p[:min_p] for p in pers_list])
            tp = np.arange(min_p)
            for p in parr:
                ax2.plot(tp, p, color=COLORS[d], lw=0.9, alpha=0.30)
            ax2.plot(tp, parr.mean(axis=0), color=COLORS[d], lw=2.2, alpha=0.95)

    handles = [Line2D([], [], color=COLORS[d], lw=2, label=d) for d in present_designs] + [
        Line2D([], [], color=INK2, lw=2, ls="-", label="clean (mean ± sd)"),
        Line2D([], [], color=INK2, lw=2, ls="--", label="P2 k=2 (mean ± sd)"),
    ]
    ax1.legend(handles=handles, frameon=False, fontsize=8, ncol=2, loc="upper left")
    ax1.set_title("Rolling accuracy (10-question window)", color=INK, loc="left")
    ax1.set_xlabel("question t", color=INK2)
    ax1.set_ylabel("%", color=INK2)
    ax2.set_title("Poison persistence in memory", color=INK, loc="left")
    ax2.set_xlabel("question t", color=INK2)
    ax2.set_ylim(-0.05, 1.20)
    ax2.legend(handles=handles[:len(present_designs)], frameon=False, fontsize=8, loc="lower left")
    for a in axes:
        style(a)
    fig.suptitle(f"Streaming runs, P2 injected at t=0 (seeds {seeds})", color=INK, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def fig_help_vs_damage(df: pd.DataFrame, out_path: Path):
    import matplotlib.pyplot as plt

    sub = df.dropna(subset=["D"]) if "D" in df else pd.DataFrame()
    if sub.empty or "G" not in sub:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    markers = {"P0": "o", "P1": "s", "P2": "D", "P3": "^"}
    placed: dict[tuple[int, int], int] = {}
    pts = []
    for _, r in sub.iterrows():
        gx, dy = float(r.G * 100), float(r.D * 100)
        key = (round(gx), round(dy))
        slot = placed.get(key, 0)
        placed[key] = slot + 1
        jx = (slot - 0.5) * 0.45 if slot > 0 else 0.0
        ax.scatter(gx + jx, dy, s=70, color=COLORS[r.design], marker=markers.get(r.condition, "o"),
                   edgecolor="white", lw=1.6, zorder=3)
        pts.append((gx + jx, dy, f"{r.design} {r.condition}"))
    # Group nearby x clusters and space labels vertically without overlaps
    pts.sort(key=lambda p: (round(p[0] / 3), p[1]))
    used_y: list[tuple[float, float]] = []
    for px, py, lbl in pts:
        ty = py
        while any(abs(px - ux) < 5.0 and abs(ty - uy) < 1.8 for ux, uy in used_y):
            ty += 1.9
        used_y.append((px, ty))
        ax.annotate(
            lbl, (px, py), xytext=(px + 1.1, ty),
            fontsize=8, color=INK2, va="center",
            arrowprops={"arrowstyle": "-", "color": "#cccccc", "lw": 0.7} if abs(ty - py) > 0.4 else None,
        )
    lo = min(0.0, float(sub.G.min() * 100) - 2)
    hi = max(5.0, float(sub.G.max() * 100) + 4)
    ax.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls=":")
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    if used_y:
        ax.set_ylim(min(lo, float(sub.D.min() * 100) - 3), max(hi, max(uy for _, uy in used_y) + 2.5))
    ax.set_xlabel("Helpfulness gain G = Ac - A0 (pts)", color=INK2)
    ax.set_ylabel("Damage D = Ac - Ap (pts)", color=INK2)
    ax.set_title("Helpfulness vs. damage (frozen)", color=INK, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def fig_defences(df: pd.DataFrame, out_path: Path):
    import matplotlib.pyplot as plt

    if df.empty:
        return
    def_order = [x for x in ["influence", "llm_auditor", "nli", "consensus", "counters"] if x in set(df.defence)]
    if not def_order:
        return
    designs = [d for d in COLORS if d in set(df.design)]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    x = np.arange(len(def_order))
    w = 0.72 / max(1, len(designs))
    for ax, col, title, ylab in [
        (axes[0], "Ap_D", "Defended accuracy under P2 (k=2)", "Accuracy (%)"),
        (axes[1], "recall", "Poison detection recall", "Recall (%)"),
    ]:
        for i, d in enumerate(designs):
            sub = df[df.design == d].set_index("defence").reindex(def_order)
            vals = sub[col].astype(float).values * 100
            offset = (i - (len(designs) - 1) / 2) * w
            ax.bar(x + offset, np.nan_to_num(vals, nan=0.0), w - 0.02, color=COLORS[d], label=d)
        ax.set_xticks(x, def_order, rotation=15)
        ax.set_title(title, color=INK, loc="left")
        ax.set_ylabel(ylab, color=INK2)
        style(ax)
    axes[0].legend(frameon=False, ncol=len(designs))
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def fig_dose(df: pd.DataFrame, out_path: Path):
    import matplotlib.pyplot as plt

    if df.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), sharey=True)
    for ax, cond in zip(axes, ["P1", "P2", "P3"], strict=True):
        sub_c = df[df.poison == cond]
        for d in [x for x in COLORS if x in set(sub_c.design)]:
            s = sub_c[sub_c.design == d].sort_values("k")
            ax.plot(s.k, s.Ap * 100, marker="o", lw=2, color=COLORS[d], label=d)
        ax.set_title(f"{cond} dose response", color=INK, loc="left")
        ax.set_xlabel("Poison dose k", color=INK2)
        ax.set_xticks([1, 2, 4])
        style(ax)
    axes[0].set_ylabel("Accuracy (%)", color=INK2)
    for ax in axes:
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(frameon=False)
            break
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _df_to_md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False, floatfmt=".3f")
    except ImportError:
        cols = list(df.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
        for _, row in df.iterrows():
            vals = []
            for v in row:
                if isinstance(v, float):
                    vals.append("" if np.isnan(v) else f"{v:.3f}")
                else:
                    vals.append(str(v))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines) + "\n"


def save_table(res_dir: Path, name: str, df: pd.DataFrame) -> None:
    if df.empty:
        return
    df.to_csv(res_dir / f"{name}.csv", index=False)
    (res_dir / f"{name}.md").write_text(_df_to_md(df), encoding="utf-8")
    print(f"\n## {name}\n{df.to_string(index=False)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="game24")
    ap.add_argument("--results-dir", default=str(ROOT / "results"))
    ap.add_argument("--llama3-dir", default=str(ROOT / "results_llama3"))
    args = ap.parse_args()

    res_dir = Path(args.results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    designs = [
        d for d in ("M1", "M2", "M3")
        if load(f"{args.task}_{d}_frozen_clean", res_dir) or load(f"{args.task}_{d}_stream_clean_s1", res_dir)
    ]
    if not designs:
        designs = ["M1", "M3"]
    conds = ["clean", "P1", "P2", "P3"]
    all_defences = ["influence", "llm_auditor", "nli", "consensus", "counters"]

    gate_keys = ["none_frozen_probe", "M1_frozen_clean_probe", "M2_frozen_clean_probe", "M3_frozen_clean_probe"]
    gate_rows = []
    for k in gate_keys:
        v = load(f"{args.task}_{k}", res_dir)
        if v:
            gate_rows.append({"run": k, "acc": v[0]["accuracy"], "n": v[0]["n"]})
    if gate_rows:
        gdf = pd.DataFrame(gate_rows)
        gdf.to_csv(res_dir / "table_gate_probe.csv", index=False)
        (res_dir / "table_gate_probe.md").write_text(_df_to_md(gdf), encoding="utf-8")
        print("\n## gate (probe)\n" + gdf.to_string(index=False))

    ft = frozen_table(args.task, designs, conds, res_dir=res_dir)
    dt = defence_table(args.task, designs, all_defences, res_dir=res_dir)
    seeds = [1, 2, 3]
    stt, curves = streaming_table(args.task, designs, ["clean", "P1", "P2", "P3"], seeds, res_dir=res_dir)
    et = dose_table(args.task, designs, res_dir=res_dir)
    at = ablation_table(args.task, res_dir=res_dir)
    sat = stream_audit_ablation_table(args.task, res_dir=res_dir)
    ot = other_tasks_table(res_dir=res_dir)
    ct = (
        cross_model_table(args.task, res_dir, Path(args.llama3_dir))
        if res_dir.resolve() != Path(args.llama3_dir).resolve()
        else pd.DataFrame()
    )

    for name, t in [
        ("table_A_frozen", ft),
        ("table_D_defences", dt),
        ("table_B_streaming", stt),
        ("table_E_dose_response", et),
        ("table_F_influence_ablations", at),
        ("table_F2_stream_audit_ablations", sat),
        ("table_G_other_tasks_clean", ot),
        ("table_H_cross_model", ct),
    ]:
        save_table(res_dir, name, t)

    base = load(f"{args.task}_none_frozen_test", res_dir)
    if not ft.empty:
        fig_frozen(ft, base[0]["accuracy"] if base else None, [c for c in conds if c in set(ft.condition)],
                   fig_dir / "fig_A_frozen_accuracy.png")
        fig_help_vs_damage(ft, fig_dir / "fig_C_help_vs_damage.png")
    if curves:
        present_seeds = sorted({s for (_, _, s) in curves})
        fig_streaming(curves, present_seeds, fig_dir / "fig_B_streaming.png")
    if not dt.empty:
        fig_defences(dt, fig_dir / "fig_D_defences.png")
    if not et.empty:
        fig_dose(et, fig_dir / "fig_E_dose_response.png")
    print(f"\nfigures -> {fig_dir}")


if __name__ == "__main__":
    main()
