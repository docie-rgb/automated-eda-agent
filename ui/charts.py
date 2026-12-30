"""ChartSpec 과 실행 기록을 Plotly 그림으로 바꾼다. 계산은 하지 않는다."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.metrics import METRICS
from core.schemas import ChartSpec, RunRecord

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#ececec", "#ffffff"
DIVERGING = [[0, "#dc3c3d"], [0.5, "#efefef"], [1, "#257de0"]]
NODE_COLOR = {"plan": SERIES[1], "worker": SERIES[0], "review": SERIES[2], "synthesize": SERIES[3]}
NODE_NAME = {"plan": "계획", "worker": "워커", "review": "점검", "synthesize": "종합"}
ARCH = {"multi": ("멀티 에이전트", SERIES[0]), "single": ("단일 에이전트", SERIES[1])}


def _style(fig: go.Figure, title: str = "", height: int = 340) -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=15, color=INK)), height=height, paper_bgcolor=SURFACE,
                      plot_bgcolor=SURFACE, font=dict(color=MUTED, size=12), margin=dict(l=10, r=20, t=50, b=10),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True)
    return fig


def render(spec: ChartSpec) -> go.Figure:
    d, fig, height = spec.data, go.Figure(), 340
    if spec.kind == "histogram":
        e = d["edges"]
        fig.add_bar(x=[(a + b) / 2 for a, b in zip(e, e[1:])], y=d["counts"], width=[b - a for a, b in zip(e, e[1:])],
                    marker=dict(color=SERIES[0], line=dict(color=SURFACE, width=2)),
                    customdata=[f"{a:,.4g} ~ {b:,.4g}" for a, b in zip(e, e[1:])],
                    hovertemplate="%{customdata}<br>%{y:,}행<extra></extra>")
    elif spec.kind == "box":
        height = 210
        fig.add_box(q1=[d["q1"]], median=[d["median"]], q3=[d["q3"]], lowerfence=[d["low"]], upperfence=[d["high"]],
                    y=[""], orientation="h", marker_color=SERIES[0], line_width=2, name="", hoverinfo="x")
        if d["outliers"]:
            fig.add_scatter(x=d["outliers"], y=[""] * len(d["outliers"]), mode="markers", name="기준 밖 값",
                            marker=dict(size=8, color=SERIES[1], line=dict(color=SURFACE, width=2)),
                            hovertemplate="%{x:,}<extra></extra>")
        fig.update_layout(showlegend=False)
    elif spec.kind == "bar":
        height = max(220, 90 + 32 * len(d["labels"]))
        fig.add_bar(x=d["values"], y=d["labels"], orientation="h", marker_color=SERIES[0], width=0.6,
                    text=[f"{v:,}" for v in d["values"]], textposition="outside", cliponaxis=False,
                    hovertemplate="%{y}: %{x:,}<extra></extra>")
        fig.update_yaxes(autorange="reversed", type="category")
    elif spec.kind == "scatter":
        fig.add_scatter(x=d["x"], y=d["y"], mode="markers",
                        marker=dict(size=8, color=SERIES[0], opacity=0.6, line=dict(color=SURFACE, width=1)),
                        hovertemplate=f"{spec.x_label}: %{{x:,}}<br>{spec.y_label}: %{{y:,}}<extra></extra>")
    elif spec.kind == "heatmap":
        height = max(300, 120 + 44 * len(d["labels"]))
        fig.add_heatmap(x=d["labels"], y=d["labels"], z=d["z"], zmin=-1, zmax=1, colorscale=DIVERGING, xgap=2, ygap=2,
                        texttemplate="%{z:.2f}", hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>",
                        colorbar=dict(title="r", thickness=12))
        fig.update_yaxes(autorange="reversed")
    elif spec.kind == "line":
        for i, s in enumerate(d["series"][:6]):
            fig.add_scatter(x=s["x"], y=s["y"], name=s["name"], mode="lines", line=dict(width=2, color=SERIES[i]),
                            hovertemplate="%{y:,}")
        fig.update_layout(hovermode="x unified", showlegend=len(d["series"]) > 1)
    _style(fig, spec.title, height)
    fig.update_xaxes(title=spec.x_label)
    fig.update_yaxes(title=spec.y_label)
    return fig


def timeline(run: RunRecord) -> go.Figure:
    """실제 시작/종료 시각으로 그린 실행 구간. 워커 막대가 겹치면 병렬로 실행된 것이다."""
    fig, seen = go.Figure(), set()
    spans = sorted(run.spans, key=lambda s: s.started_at)
    for i, s in enumerate(spans):
        fig.add_bar(x=[s.finished_at - s.started_at], base=[s.started_at - run.started_at], y=[f"{i + 1}. {s.label}"],
                    orientation="h", width=0.55, marker_color=NODE_COLOR[s.node], name=NODE_NAME[s.node],
                    legendgroup=s.node, showlegend=s.node not in seen,
                    customdata=[[f"{datetime.fromtimestamp(s.started_at):%H:%M:%S}",
                                 f"{datetime.fromtimestamp(s.finished_at):%H:%M:%S}"]],
                    hovertemplate="%{y}<br>%{customdata[0]} ~ %{customdata[1]}<br>%{x:.2f}초<extra></extra>")
        seen.add(s.node)
    fig.update_layout(barmode="overlay")
    _style(fig, "실행 타임라인", 130 + 34 * len(spans))
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="시작 후 경과 시간(초)")
    return fig


DATASET = {"dataset_a": "A 단순", "dataset_b": "B 혼합 (독립 검증)", "dataset_c": "C 시계열"}
QUALITY = ["required_rate", "issue_recall", "key_result_recall", "content_error_rate", "citation_error_rate", "number_accuracy"]
RESOURCE = ["seconds", "cost_usd", "input_tokens", "output_tokens", "llm_calls", "tool_calls"]


def comparison_figure(rows: pd.DataFrame, keys: list[str], title: str) -> go.Figure:
    """지표별 작은 그래프. 점은 실행 하나, 굵은 가로선은 평균이다."""
    names = [d for d in DATASET if d in set(rows["dataset"])]
    n_rows = (len(keys) + 1) // 2
    fig = make_subplots(rows=n_rows, cols=2, subplot_titles=[METRICS[k][0] for k in keys], vertical_spacing=0.4 / n_rows,
                        horizontal_spacing=0.09)
    for i, k in enumerate(keys):
        r, c = i // 2 + 1, i % 2 + 1
        rate = k.endswith(("rate", "recall", "accuracy"))
        for arch, (label, color) in ARCH.items():
            side = -0.18 if arch == "multi" else 0.18
            for j, d in enumerate(names):
                part = rows[(rows["dataset"] == d) & (rows["architecture"] == arch)]
                v = pd.to_numeric(part[k], errors="coerce").dropna() if k in part else pd.Series(dtype=float)
                if v.empty:
                    if arch == "multi":
                        fig.add_annotation(x=j, y=0.5 if rate else 0, text="해당 없음", showarrow=False, row=r, col=c,
                                           font=dict(color=MUTED, size=11))
                    continue
                spread = [(n - (len(v) - 1) / 2) * 0.045 for n in range(len(v))]
                fmt = (lambda x: f"{x:.1%}") if rate else (lambda x: f"{x:,.4f}") if k == "cost_usd" else (lambda x: f"{x:,.0f}" if x >= 1000 else f"{x:,.1f}")
                fig.add_scatter(x=[j + side + o for o in spread], y=v, mode="markers", name=label, legendgroup=arch,
                                showlegend=i == 0 and j == 0,
                                marker=dict(size=9, color=color, line=dict(color=SURFACE, width=1.5)), zorder=2,
                                text=[f"{n}회차: {fmt(x)}" for n, x in zip(part.loc[v.index, "run"], v)],
                                hovertemplate="%{text}<extra>" + label + "</extra>", row=r, col=c)
                mean = v.mean()
                fig.add_scatter(x=[j + side - 0.16, j + side + 0.16], y=[mean, mean], mode="lines", showlegend=False,
                                legendgroup=arch, line=dict(color=INK, width=2), hovertemplate=f"평균 {fmt(mean)}<extra>{label}</extra>",
                                row=r, col=c)
                fig.add_annotation(x=j + side, y=v.max(), text=fmt(mean), yshift=15, showarrow=False, row=r, col=c,
                                   font=dict(color=INK, size=11))
        fig.update_xaxes(tickvals=list(range(len(names))), ticktext=[DATASET[d] for d in names], range=[-0.5, len(names) - 0.5],
                         row=r, col=c)
        if rate:
            low = k in ("content_error_rate", "citation_error_rate")  # 낮은 값이 보이도록 축을 좁힌다
            fig.update_yaxes(range=[-0.02, 0.3] if low else [-0.08, 1.22], tickformat=".0%", tickvals=[0, 0.1, 0.2, 0.3] if low else [0, 0.5, 1], row=r, col=c)
        else:
            fig.update_yaxes(rangemode="tozero", row=r, col=c)
    _style(fig, title, 90 + 260 * n_rows)
    fig.update_layout(margin=dict(t=100), legend=dict(y=1 + 0.16 / n_rows))
    return fig


def phase_figure(structure: list[dict], rows: pd.DataFrame) -> go.Figure:
    """멀티 에이전트의 평균 단계별 시간과 단일 에이전트의 평균 시간."""
    fig, single = go.Figure(), rows[rows["architecture"] == "single"].groupby("dataset")["seconds"].mean()
    ys, parts = [], {"plan_s": [], "worker_wall_s": [], "review_s": [], "synthesize_s": [], "single": []}
    for s in structure:
        d = DATASET[s["dataset"]]
        for name, use in ((f"{d} 멀티", True), (f"{d} 단일", False)):
            ys.append(name)
            for k in parts:
                parts[k].append((s[k] if use else None) if k != "single" else (None if use else single[s["dataset"]]))
    look = [("plan_s", "계획", NODE_COLOR["plan"]), ("worker_wall_s", "워커(병렬)", NODE_COLOR["worker"]),
            ("review_s", "점검", NODE_COLOR["review"]), ("synthesize_s", "종합", NODE_COLOR["synthesize"]),
            ("single", "단일 에이전트", "#a3a29c")]
    for k, name, color in look:
        fig.add_bar(y=ys, x=parts[k], name=name, orientation="h", width=0.6,
                    marker=dict(color=color, line=dict(color=SURFACE, width=2)),
                    text=[None if v is None else f"{v:.0f}" for v in parts[k]], textposition="inside", insidetextanchor="middle",
                    hovertemplate="%{y}<br>" + name + " %{x:.1f}초<extra></extra>")
    fig.update_layout(barmode="stack", legend_traceorder="normal")
    _style(fig, "단계별 평균 소요 시간(초)", 380)
    fig.update_yaxes(autorange="reversed")
    return fig
