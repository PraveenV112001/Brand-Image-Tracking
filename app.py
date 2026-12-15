import html
import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config + Power BI-style theme
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Brand Image Tracking", page_icon="📊", layout="wide")

# Power BI default palette
BLUE, TEAL, NAVY = "#118DFF", "#01B8AA", "#12239E"
RED, ORANGE, YELLOW = "#FD625E", "#FE9666", "#F2C811"
INK, GREY, CANVAS, LINE = "#252423", "#605E5C", "#F3F2F1", "#E1DFDD"

st.markdown(
    f"""
<style>
html, body, .stApp, [class*="st-"] {{
    font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
}}
.stApp {{ background: {CANVAS}; color: {INK}; }}
[data-testid="stHeader"] {{ background: transparent; }}
footer {{ visibility: hidden; }}
.block-container {{ padding: 0.6rem 1.6rem 2rem 1.6rem; max-width: 100%; }}

/* Filter pane */
[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid {LINE}; }}
[data-testid="stSidebar"] .block-container {{ padding-top: 1rem; }}
.pane-title {{ font-size: 15px; font-weight: 600; margin: 4px 0 2px 0; color: {INK}; }}
.pane-sub {{ font-size: 12px; color: {GREY}; margin-bottom: 8px; }}
[data-testid="stSidebar"] label p {{ font-size: 12.5px; font-weight: 600; color: {INK}; }}

/* Top bar */
.pbi-top {{
    background: {INK}; color: #fff; border-radius: 3px; padding: 12px 18px;
    display: flex; align-items: center; gap: 14px; margin-bottom: 12px;
    border-left: 6px solid {YELLOW};
}}
.pbi-title {{ font-size: 19px; font-weight: 600; line-height: 1.2; }}
.pbi-sub {{ font-size: 12px; color: #C8C6C4; margin-top: 2px; }}

/* Context chips */
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 12px 0; }}
.chip {{
    background: #fff; border: 1px solid {LINE}; border-radius: 14px;
    padding: 3px 12px; font-size: 12.5px; color: {INK};
}}
.chip b {{ font-weight: 600; }}

/* KPI cards */
.kpi {{
    background: #fff; border: 1px solid {LINE}; border-left: 4px solid {BLUE};
    border-radius: 3px; padding: 10px 14px; height: 100%;
}}
.kpi-label {{ font-size: 12.5px; color: {GREY}; }}
.kpi-value {{ font-size: 26px; font-weight: 600; color: {INK}; line-height: 1.25; margin: 2px 0; word-break: break-word; }}
.kpi-sub {{ font-size: 12px; color: {GREY}; }}

/* Visual cards */
[data-testid="stVerticalBlockBorderWrapper"] {{
    background: #fff; border: 1px solid {LINE}; border-radius: 3px;
}}
.vis-title {{ font-size: 14px; font-weight: 600; color: {INK}; margin: 2px 0 0 0; }}
.vis-sub {{ font-size: 12px; color: {GREY}; margin-bottom: 6px; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ height: 40px; padding: 0 14px; }}
.stTabs [data-baseweb="tab"] p {{ font-size: 13.5px; font-weight: 600; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {YELLOW}; height: 3px; }}

/* Buttons */
[data-testid="stBaseButton-primary"] {{
    background: {YELLOW}; color: {INK}; border: 1px solid {YELLOW}; font-weight: 600;
}}
[data-testid="stBaseButton-primary"]:hover {{ background: #E0B800; border-color: #E0B800; color: {INK}; }}

.empty-card {{
    background: #fff; border: 1px solid {LINE}; border-radius: 3px;
    padding: 28px 32px; color: {INK};
}}
.empty-card h3 {{ margin: 0 0 8px 0; font-size: 18px; font-weight: 600; }}
.empty-card li {{ margin: 4px 0; font-size: 14px; color: {GREY}; }}
</style>
""",
    unsafe_allow_html=True,
)

ID_LIKE_PATTERN = re.compile(
    r"(^|[_\s])(id|respondent|resp|serial|date|weight|wt|age|gender|region|city)($|[_\s])"
)
WAVE_PERIOD_LABELS = ["Jan-Mar 2025", "Apr-Jun 2025", "Jul-Sep 2025", "Oct-Dec 2025"]
ALL_WAVES = "__ALL_WAVES__"
OUTPUT_OPTIONS = ["Difference Table", "Attribute rating", "Profile", "Perceptual Map"]
PLOT_CONFIG = {"displayModeBar": False}


def pretty(name) -> str:
    return str(name).replace("_", " ")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def detect_attribute_columns(df: pd.DataFrame):
    """Every numeric column except Wave, Brand and ID-like columns."""
    cols = []
    for c in df.columns:
        name = str(c).strip().lower()
        if name in ("wave", "brand") or name.startswith("unnamed") or ID_LIKE_PATTERN.search(name):
            continue
        numeric = pd.to_numeric(df[c], errors="coerce")
        if numeric.notna().mean() >= 0.5:
            cols.append(c)
    return cols


@st.cache_data(show_spinner=False)
def get_sheet_names(file_bytes: bytes):
    return pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names


@st.cache_data(show_spinner="Reading Excel file...")
def load_data(file_bytes: bytes, sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)


def prepare_data(df: pd.DataFrame, attributes):
    df = df.copy()
    df["Brand"] = df["Brand"].astype(str).str.strip()
    df["Wave"] = df["Wave"].astype(str).str.strip()
    for col in attributes:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def calculate_top2_table(wave_data: pd.DataFrame, attributes) -> pd.DataFrame:
    """Attribute x brand table of Top-2-Box percentages."""
    result = pd.DataFrame(index=attributes)
    for brand in sorted(wave_data["Brand"].dropna().unique()):
        brand_data = wave_data.loc[wave_data["Brand"] == brand]
        scores = {}
        for attribute in attributes:
            valid = brand_data[attribute].dropna()
            scores[attribute] = np.nan if len(valid) == 0 else valid.isin([4, 5]).mean() * 100
        result[brand] = pd.Series(scores)
    return result


def calculate_expected_table(observed: pd.DataFrame) -> pd.DataFrame:
    """Expected values under an independence model."""
    row_means = observed.mean(axis=1)
    col_means = observed.mean(axis=0)
    overall_mean = observed.to_numpy(dtype=float).mean()
    if pd.isna(overall_mean) or np.isclose(overall_mean, 0):
        return pd.DataFrame(np.nan, index=observed.index, columns=observed.columns)
    return pd.DataFrame(
        np.outer(row_means, col_means) / overall_mean,
        index=observed.index,
        columns=observed.columns,
    )


def analyse_wave(wave_data, attributes, brand, competition_mode):
    """Returns (result dict, error message)."""
    observed = calculate_top2_table(wave_data, attributes)
    if brand not in observed.columns:
        return None, f"{brand} is not available in this wave."

    # Expected values reflect the full market (all brands, all attributes)
    expected = calculate_expected_table(observed)
    difference = observed - expected
    positive_attrs = difference.index[difference[brand] > 0].tolist()

    if competition_mode == "COMPETITOR":
        # 1) attributes where the brand is positive  2) brands positive on any of them
        # 3) every output uses only those attributes (rows) and brands (columns)
        if not positive_attrs:
            return None, (
                f"{brand} has no positive attributes in this wave, so there is "
                "nothing to compare against competitors."
            )
        shortlisted = [
            b for b in difference.columns
            if b != brand and (difference.loc[positive_attrs, b] > 0).any()
        ]
        cols = [brand] + shortlisted
        view = dict(
            observed=observed.loc[positive_attrs, cols],
            expected=expected.loc[positive_attrs, cols],
            difference=difference.loc[positive_attrs, cols],
        )
    else:
        shortlisted = [b for b in difference.columns if b != brand]
        view = dict(observed=observed, expected=expected, difference=difference)

    return dict(
        positive_attrs=positive_attrs,
        shortlisted=shortlisted,
        total_attrs=len(attributes),
        **view,
    ), None


# ---------------------------------------------------------------------------
# Charts (Plotly)
# ---------------------------------------------------------------------------
def style_fig(fig, height):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=24, t=8, b=8),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=False,
        font=dict(family="Segoe UI, Helvetica Neue, Arial, sans-serif", size=12, color=INK),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    return fig


def rating_chart(observed, brand):
    s = observed[brand].dropna().sort_values()
    s.index = [pretty(i) for i in s.index]
    fig = go.Figure(go.Bar(
        x=s.values, y=s.index, orientation="h", marker_color=BLUE,
        text=[f"{v:.1f}%" for v in s.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
    ))
    fig.update_xaxes(title="Top-2-Box (%)", gridcolor="#EDEBE9", range=[0, max(s.max() * 1.18, 10)],
                     zeroline=False)
    fig.update_yaxes(title=None)
    return style_fig(fig, max(320, 36 * len(s) + 70))


def profile_chart(observed, difference, brand):
    order = observed[brand].dropna().sort_values().index  # same order as rating chart
    d = difference[brand].reindex(order).dropna()
    labels = [pretty(i) for i in d.index]
    fig = go.Figure(go.Bar(
        x=d.values, y=labels, orientation="h",
        marker_color=[TEAL if v >= 0 else RED for v in d.values],
        text=[f"{v:+.1f}" for v in d.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:+.1f} pp<extra></extra>",
    ))
    pad = max(abs(d).max() * 0.25, 1)
    fig.update_xaxes(title="Observed − Expected (pp)", gridcolor="#EDEBE9",
                     zeroline=True, zerolinecolor=INK, zerolinewidth=1.2,
                     range=[d.min() - pad if d.min() < 0 else -pad, d.max() + pad])
    fig.update_yaxes(title=None)
    return style_fig(fig, max(320, 36 * len(d) + 70))


def perceptual_map(difference, brand, competition_mode):
    matrix = difference.astype(float).dropna(axis=0, how="all").dropna(axis=1, how="all").fillna(0)
    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        return None, "Not enough attributes or brands to draw a perceptual map."

    U, sv, Vt = np.linalg.svd(matrix.to_numpy(), full_matrices=False)
    if len(sv) < 2:
        return None, "Only one dimension is available, so the map was skipped."

    scale = np.sqrt(sv[:2])
    attr_xy = U[:, :2] * scale
    brand_xy = Vt[:2, :].T * scale

    fig = go.Figure()

    # Attribute vectors
    lx, ly = [], []
    for x, y in attr_xy:
        lx += [0, x, None]
        ly += [0, y, None]
    fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color=ORANGE, width=1),
                             opacity=0.45, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=attr_xy[:, 0], y=attr_xy[:, 1], mode="markers+text",
        text=[pretty(a) for a in matrix.index], textposition="top right",
        textfont=dict(color="#A4262C", size=11),
        marker=dict(color=ORANGE, size=9, symbol="circle"),
        name="Attributes", hovertemplate="%{text}<extra></extra>",
    ))

    # Brands
    other_idx = [i for i, b in enumerate(matrix.columns) if b != brand]
    if other_idx:
        fig.add_trace(go.Scatter(
            x=brand_xy[other_idx, 0], y=brand_xy[other_idx, 1], mode="markers+text",
            text=[str(matrix.columns[i]) for i in other_idx], textposition="top right",
            textfont=dict(color=NAVY, size=12),
            marker=dict(color=BLUE, size=13, symbol="square"),
            name="Competitor brands" if competition_mode == "COMPETITOR" else "Other brands",
            hovertemplate="%{text}<extra></extra>",
        ))
    if brand in matrix.columns:
        i = list(matrix.columns).index(brand)
        fig.add_trace(go.Scatter(
            x=[brand_xy[i, 0]], y=[brand_xy[i, 1]], mode="markers+text",
            text=[str(brand)], textposition="top right", textfont=dict(color=INK, size=14),
            marker=dict(color=YELLOW, size=20, symbol="square", line=dict(color=INK, width=2)),
            name="Selected brand", hovertemplate="%{text}<extra></extra>",
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="#A19F9D", line_width=1)
    fig.add_vline(x=0, line_dash="dash", line_color="#A19F9D", line_width=1)
    fig.update_xaxes(title="Dimension 1", gridcolor="#EDEBE9", zeroline=False)
    fig.update_yaxes(title="Dimension 2", gridcolor="#EDEBE9", zeroline=False)
    style_fig(fig, 640)
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    return fig, None


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------
def safe_sheet_name(prefix: str, wave: str) -> str:
    return re.sub(r"[\[\]:*?/\\]", "_", f"{prefix}_{wave}")[:31]


def build_excel(tables) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for wave, res in tables.items():
            res["observed"].to_excel(writer, sheet_name=safe_sheet_name("Observed", wave))
            res["expected"].to_excel(writer, sheet_name=safe_sheet_name("Expected", wave))
            res["difference"].to_excel(writer, sheet_name=safe_sheet_name("Diff", wave))
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# UI building blocks
# ---------------------------------------------------------------------------
def kpi(label, value, sub="", color=BLUE) -> str:
    return (
        f'<div class="kpi" style="border-left-color:{color}">'
        f'<div class="kpi-label">{html.escape(str(label))}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'<div class="kpi-sub">{html.escape(str(sub))}</div></div>'
    )


def vis_title(title, sub=""):
    st.markdown(
        f'<div class="vis-title">{html.escape(title)}</div>'
        f'<div class="vis-sub">{html.escape(sub)}</div>',
        unsafe_allow_html=True,
    )


def render_kpis(res, brand, competition_mode):
    obs, diff = res["observed"][brand], res["difference"][brand]
    best, worst = diff.idxmax(), diff.idxmin()
    n_pos = len(res["positive_attrs"])

    cards = [
        kpi("Average Top-2-Box", f"{obs.mean():.1f}%",
            "across " + ("positive attributes" if competition_mode == "COMPETITOR" else "all attributes"),
            BLUE),
        kpi("Positive attributes", f"{n_pos} of {res['total_attrs']}",
            "above expected", TEAL),
        kpi("Competitors shortlisted" if competition_mode == "COMPETITOR" else "Brands compared",
            len(res["shortlisted"]),
            "positive on the same attributes" if competition_mode == "COMPETITOR" else "in this wave",
            NAVY),
        kpi("Strongest attribute", pretty(best), f"{diff[best]:+.1f} pp vs expected", YELLOW),
        kpi("Weakest attribute", pretty(worst), f"{diff[worst]:+.1f} pp vs expected", RED),
    ]
    for col, card in zip(st.columns(5), cards):
        col.markdown(card, unsafe_allow_html=True)
    st.write("")


def render_wave(res, brand, wave, competition_mode, outputs):
    render_kpis(res, brand, competition_mode)

    if competition_mode == "COMPETITOR":
        st.markdown(
            f'<div class="chips"><span class="chip"><b>Positive attributes:</b> '
            f'{html.escape(", ".join(pretty(a) for a in res["positive_attrs"]))}</span>'
            f'<span class="chip"><b>Shortlisted competitors:</b> '
            f'{html.escape(", ".join(res["shortlisted"]) if res["shortlisted"] else "None")}</span></div>',
            unsafe_allow_html=True,
        )

    show_diff = "Difference Table" in outputs
    show_rating = "Attribute rating" in outputs
    show_profile = "Profile" in outputs
    show_map = "Perceptual Map" in outputs

    tab_names = []
    if show_diff:
        tab_names.append("Difference table")
    if show_rating or show_profile:
        tab_names.append("Attribute rating & profile")
    if show_map:
        tab_names.append("Perceptual map")

    tabs = st.tabs(tab_names)
    tab_iter = iter(tabs)

    if show_diff:
        with next(tab_iter):
            with st.container(border=True):
                vis_title("Observed minus expected (percentage points)",
                          "Green = above expected, red = below expected")
                table = res["difference"].rename(index=pretty)
                styled = (
                    table.style.format("{:+.1f}")
                    .background_gradient(cmap="RdYlGn", vmin=-15, vmax=15, axis=None)
                    .set_properties(subset=[brand], **{"font-weight": "700"})
                )
                st.dataframe(styled, width="stretch")

    if show_rating or show_profile:
        with next(tab_iter):
            cols = st.columns(2) if (show_rating and show_profile) else [st.container()]
            slot = iter(cols)
            if show_rating:
                with next(slot):
                    with st.container(border=True):
                        vis_title(f"{brand} | Attribute rating", "Share rating the brand 4 or 5 (Top-2-Box)")
                        st.plotly_chart(rating_chart(res["observed"], brand),
                                        config=PLOT_CONFIG, key=f"rating_{wave}")
            if show_profile:
                with next(slot):
                    with st.container(border=True):
                        vis_title(f"{brand} | Profile", "Observed minus expected, in percentage points")
                        st.plotly_chart(profile_chart(res["observed"], res["difference"], brand),
                                        config=PLOT_CONFIG, key=f"profile_{wave}")

    if show_map:
        with next(tab_iter):
            with st.container(border=True):
                suffix = "competitors only" if competition_mode == "COMPETITOR" else "all brands"
                vis_title("Perceptual map", f"Attributes and brands in two dimensions ({suffix})")
                fig, msg = perceptual_map(res["difference"], brand, competition_mode)
                if fig is not None:
                    st.plotly_chart(fig, config=PLOT_CONFIG, key=f"map_{wave}")
                else:
                    st.info(msg)


def run_brand_analysis(df, waves, wave_label_map, attributes, brand, selected_wave,
                       competition_mode, outputs):
    if not outputs:
        st.warning("Select at least one output in the filter pane.")
        return
    if df.loc[df["Brand"] == brand].empty:
        st.error(f"No records found for {brand}.")
        return

    waves_to_analyse = waves if selected_wave == ALL_WAVES else [selected_wave]
    comp_label = "Competitor" if competition_mode == "COMPETITOR" else "All brands"
    wave_text = "All the waves" if selected_wave == ALL_WAVES else wave_label_map.get(selected_wave, selected_wave)

    st.markdown(
        f'<div class="chips">'
        f'<span class="chip"><b>Brand:</b> {html.escape(brand)}</span>'
        f'<span class="chip"><b>Wave:</b> {html.escape(wave_text)}</span>'
        f'<span class="chip"><b>Competition:</b> {comp_label}</span></div>',
        unsafe_allow_html=True,
    )

    results = {}
    for wave in waves_to_analyse:
        wave_data = df.loc[df["Wave"] == wave]
        if wave_data.empty:
            continue
        res, err = analyse_wave(wave_data, attributes, brand, competition_mode)
        results[wave] = (res, err)

    if not results:
        st.info("No records found for the selected wave.")
        return

    labels = [wave_label_map.get(w, w) for w in results]
    containers = st.tabs(labels) if len(results) > 1 else [st.container()]

    exportable = {}
    for (wave, (res, err)), box in zip(results.items(), containers):
        with box:
            if err:
                st.warning(err)
            else:
                exportable[wave] = res
                render_wave(res, brand, wave, competition_mode, outputs)

    if exportable:
        st.download_button(
            "Download tables as Excel",
            data=build_excel(exportable),
            file_name=f"brand_analysis_{brand}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="pbi-top"><div>'
    '<div class="pbi-title">Brand Image Tracking</div>'
    '<div class="pbi-sub">Top-2-Box ratings, observed vs. expected profiles and perceptual maps by wave</div>'
    '</div></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown('<div class="pane-title">Filters</div><div class="pane-sub">Upload data, then choose what to analyse</div>',
                unsafe_allow_html=True)
    uploaded = st.file_uploader("Excel file", type=["xlsx", "xls"])

if uploaded is None:
    st.markdown(
        '<div class="empty-card"><h3>Upload your survey file to begin</h3>'
        '<ul><li>Use the filter pane on the left to upload an Excel file.</li>'
        '<li>The sheet needs <b>Wave</b> and <b>Brand</b> columns plus one column per attribute (rated 1–5).</li>'
        '<li>Pick a brand, wave and competition setting, then select <b>Run brand analysis</b>.</li></ul></div>',
        unsafe_allow_html=True,
    )
    st.stop()

file_bytes = uploaded.getvalue()
try:
    sheet_names = get_sheet_names(file_bytes)
except Exception as e:
    st.error(f"Could not read the Excel file: {e}")
    st.stop()

default_sheet = sheet_names.index("Survey_Data") if "Survey_Data" in sheet_names else 0
with st.sidebar:
    sheet_name = st.selectbox("Sheet", sheet_names, index=default_sheet)

raw_df = load_data(file_bytes, sheet_name)

missing_core = [c for c in ("Wave", "Brand") if c not in raw_df.columns]
if missing_core:
    st.error("Missing required columns: " + ", ".join(missing_core))
    with st.expander("Available columns"):
        st.write(raw_df.columns.tolist())
    st.stop()

with st.sidebar:
    attributes = st.multiselect(
        "Attribute columns",
        options=[c for c in raw_df.columns if c not in ("Wave", "Brand")],
        default=detect_attribute_columns(raw_df),
        help="Detected from the Excel columns. Add or remove columns if needed.",
    )

if not attributes:
    st.error("Select at least one attribute column in the filter pane.")
    st.stop()

df = prepare_data(raw_df, attributes)
brands = sorted(df["Brand"].dropna().unique().tolist())
waves = sorted(df["Wave"].dropna().unique().tolist())

wave_label_map = {
    w: (f"Wave {i + 1} ({WAVE_PERIOD_LABELS[i]})" if i < len(WAVE_PERIOD_LABELS) else f"Wave {i + 1}")
    for i, w in enumerate(waves)
}
wave_label_map[ALL_WAVES] = "All the waves"

with st.sidebar:
    st.divider()
    brand = st.selectbox("Select brand", brands)
    wave = st.selectbox("Select wave", [ALL_WAVES] + waves,
                        format_func=lambda v: wave_label_map.get(v, v))
    competition_label = st.selectbox(
        "Competition", ["All (Competitor and Non Competitor)", "Competitor"]
    )
    competition_mode = "COMPETITOR" if competition_label == "Competitor" else "ALL"
    outputs = st.multiselect("Outputs", OUTPUT_OPTIONS, default=OUTPUT_OPTIONS)
    run = st.button("Run brand analysis", type="primary", width="stretch")

with st.expander(f"Data preview: {df.shape[0]:,} rows, {df.shape[1]} columns"):
    st.dataframe(df.head(20), width="stretch")

# Keep results visible across reruns (e.g. after clicking the download button)
if run:
    st.session_state["params"] = dict(
        brand=brand, wave=wave, competition_mode=competition_mode,
        outputs=outputs, attributes=list(attributes),
    )

params = st.session_state.get("params")
if params and not all(a in df.columns for a in params["attributes"]):
    st.session_state.pop("params", None)
    params = None

if params is None:
    st.markdown(
        '<div class="empty-card"><h3>Ready to analyse</h3>'
        '<ul><li>Choose a brand, wave and competition setting in the filter pane.</li>'
        '<li>Select <b>Run brand analysis</b> to build the dashboard.</li></ul></div>',
        unsafe_allow_html=True,
    )
else:
    run_brand_analysis(
        df, waves, wave_label_map, params["attributes"], params["brand"],
        params["wave"], params["competition_mode"], params["outputs"],
    )
