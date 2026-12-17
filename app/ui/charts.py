"""Biểu đồ Plotly cho giao diện: bảng màu Okabe-Ito (an toàn cho người mù màu), nét/ký hiệu khác nhau để không chỉ dựa vào màu.

Trục thời gian định dạng số kiểu Việt Nam (dd/mm, mm/yyyy) thay cho tên tháng tiếng Anh mặc định của Plotly.
"""
import plotly.graph_objects as go

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
DASHES = ["solid", "dash", "dot", "dashdot", "longdash", "solid", "dash"]
BENCH = "#7A8794"
GRID = "rgba(128, 128, 128, 0.18)"
_LAYOUT = {"margin": {"l": 10, "r": 10, "t": 40, "b": 10}, "legend": {"orientation": "h", "y": -0.18},
           "hovermode": "x unified", "plot_bgcolor": "rgba(0,0,0,0)", "paper_bgcolor": "rgba(0,0,0,0)",
           "title": {"font": {"size": 16}}, "separators": ",."}
_DAY = 86_400_000
DATE_STOPS = [{"dtickrange": [None, _DAY], "value": "%H:%M"},
              {"dtickrange": [_DAY, 40 * _DAY], "value": "%d/%m"},
              {"dtickrange": [40 * _DAY, 200 * _DAY], "value": "%m/%Y"},
              {"dtickrange": [200 * _DAY, None], "value": "%Y"}]


def _style(fig, dates=True, intraday=False):
    fig.update_xaxes(showgrid=False, showline=True, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    if dates:
        fig.update_xaxes(tickformatstops=DATE_STOPS, hoverformat="%H:%M %d/%m" if intraday else "%d/%m/%Y")
    return fig


def line_fig(df, ytitle, pct=False, title=None, bench=None, intraday=False, highlight=None):
    """Mỗi cột của `df` một đường; `pct`: trục y dạng phần trăm (giá trị là phân số); `bench`: tên cột vẽ xám, nét đứt (tham chiếu);
    `highlight`: tên cột vẽ đậm, các đường khác mờ đi (vẫn giữ trong chú giải để bật/tắt)."""
    fig = go.Figure()
    i = 0
    for c in df.columns:
        if c == bench:
            fig.add_scatter(x=df.index, y=df[c], name=str(c), mode="lines", line={"color": BENCH, "dash": "dot", "width": 2})
            continue
        hl = highlight is None or c == highlight
        fig.add_scatter(x=df.index, y=df[c], name=str(c), mode="lines", opacity=1.0 if hl else 0.35,
                        line={"color": COLORS[i % len(COLORS)], "dash": DASHES[i % len(DASHES)],
                              "width": 3 if highlight is not None and hl else (2 if hl else 1.3)})
        i += 1
    fig.update_layout(**_LAYOUT)
    fig.update_layout(title_text=title, yaxis_title=ytitle, yaxis_tickformat=".0%" if pct else None)
    return _style(fig, intraday=intraday)


def area_fig(series, ytitle, title=None, pct=True, color=COLORS[1]):
    """Một chuỗi tô vùng xuống 0 (dùng cho drawdown: vùng càng sâu càng sụt giảm nhiều)."""
    fill = color.lstrip("#")
    rgba = f"rgba({int(fill[0:2], 16)}, {int(fill[2:4], 16)}, {int(fill[4:6], 16)}, 0.25)"
    fig = go.Figure(go.Scatter(x=series.index, y=series.values, mode="lines", fill="tozeroy", name=str(series.name or ""),
                               line={"color": color, "width": 1.5}, fillcolor=rgba))
    fig.update_layout(**_LAYOUT)
    fig.update_layout(title_text=title, yaxis_title=ytitle, yaxis_tickformat=".0%" if pct else None, showlegend=False)
    return _style(fig)


def bar_fig(series, ytitle, title=None, horizontal=False):
    """Cột của `Series` (phân số → %), màu theo dấu kèm nhãn số trên cột."""
    s = series.dropna()
    colors = [COLORS[0] if v >= 0 else COLORS[1] for v in s]
    text = [f"{100 * v:+.2f}%".replace(".", ",") for v in s]
    fig = go.Figure(go.Bar(x=s.values if horizontal else s.index, y=s.index if horizontal else s.values,
                           orientation="h" if horizontal else "v", marker_color=colors, text=text, textposition="auto"))
    fig.update_layout(**{k: v for k, v in _LAYOUT.items() if k not in ("legend", "hovermode")})
    fig.update_layout(title_text=title, showlegend=False)
    fig.update_xaxes(tickformat=".0%") if horizontal else fig.update_yaxes(tickformat=".0%", title=ytitle)
    if horizontal:
        fig.update_yaxes(autorange="reversed")
        if len(s):
            pad = 0.45 * max(abs(s.min()), abs(s.max()), 1e-9)
            fig.update_xaxes(range=[min(s.min(), 0) - pad, max(s.max(), 0) + pad])
        fig.update_traces(textposition="outside", cliponaxis=False)
    return _style(fig, dates=False)


def weights_fig(series, title=None):
    """Tỷ trọng từng mã (phân số), thanh ngang một màu, sắp giảm dần, nhãn % ở đầu thanh."""
    s = series.dropna().sort_values(ascending=True)
    text = [f"{100 * v:.1f}%".replace(".", ",") for v in s]
    fig = go.Figure(go.Bar(x=s.values, y=[str(i) for i in s.index], orientation="h", marker_color=COLORS[0], text=text,
                           textposition="outside", cliponaxis=False, hovertemplate="%{y}: %{text}<extra></extra>"))
    fig.update_layout(**{k: v for k, v in _LAYOUT.items() if k not in ("legend", "hovermode")})
    fig.update_layout(title_text=title, showlegend=False, height=max(220, 34 * len(s) + 80))
    fig.update_xaxes(tickformat=".0%", range=[0, max(float(s.max()) * 1.25, 0.05)] if len(s) else None)
    return _style(fig, dates=False)


def frontier_fig(curve, corners, points):
    """Biên hiệu quả: đường, danh mục góc (kim cương) và các phương án (`points`: {tên: (độ lệch chuẩn, lợi suất)})."""
    fig = go.Figure()
    fig.add_scatter(x=curve["vol"], y=curve["ret"], mode="lines", name="Biên hiệu quả (CLA)",
                    line={"color": COLORS[0], "width": 2})
    fig.add_scatter(x=corners["vol"], y=corners["ret"], mode="markers", name="Danh mục góc",
                    marker={"symbol": "diamond", "size": 7, "color": COLORS[5], "line": {"width": 1, "color": COLORS[6]}})
    symbols = ["circle", "square", "triangle-up", "x", "star", "cross"]
    for i, (name, (v, r)) in enumerate(points.items()):
        fig.add_scatter(x=[v], y=[r], mode="markers+text", name=name, text=[name], textposition="top center",
                        marker={"symbol": symbols[i % len(symbols)], "size": 10, "color": COLORS[(i + 1) % len(COLORS)]})
    fig.update_layout(**{k: v for k, v in _LAYOUT.items() if k != "hovermode"})
    fig.update_layout(xaxis_title="Độ lệch chuẩn (kỳ H phiên)", yaxis_title="Lợi suất kỳ vọng (kỳ H phiên)",
                      xaxis_tickformat=".1%", yaxis_tickformat=".1%")
    return _style(fig, dates=False)
