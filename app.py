import io
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Brand Analysis", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")

ID_LIKE_PATTERN = re.compile(
    r"(^|[_\s])(id|respondent|resp|serial|date|weight|wt|age|gender|region|city)($|[_\s])"
)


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


WAVE_PERIOD_LABELS = ["Jan-Mar 2025", "Apr-Jun 2025", "Jul-Sep 2025", "Oct-Dec 2025"]
ALL_WAVES = "__ALL_WAVES__"
OUTPUT_OPTIONS = ["Difference Table", "Attribute rating", "Profile", "Perceptual Map"]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_sheet_names(file_bytes: bytes):
    return pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names


@st.cache_data(show_spinner="Reading Excel file...")
def load_data(file_bytes: bytes, sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet_name)
    return df


def prepare_data(df: pd.DataFrame, attributes):
    required = ["Wave", "Brand"] + attributes
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    df = df.copy()
    df["Brand"] = df["Brand"].astype(str).str.strip()
    df["Wave"] = df["Wave"].astype(str).str.strip()
    for col in attributes:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Analysis functions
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


def get_competitor_brands(difference: pd.DataFrame, selected_brand: str):
    """Selected brand first, then brands positive on any attribute where it is positive."""
    if selected_brand not in difference.columns:
        return []

    positive_attrs = difference.index[difference[selected_brand] > 0]
    if len(positive_attrs) == 0:
        return [selected_brand]

    others = [b for b in difference.columns if b != selected_brand]
    shortlisted = [b for b in others if (difference.loc[positive_attrs, b] > 0).any()]
    return [selected_brand] + shortlisted


# ---------------------------------------------------------------------------
# Plot functions (return figures; Streamlit renders them)
# ---------------------------------------------------------------------------
def plot_selected_brand_profile(observed, difference, selected_brand, wave,
                                show_rating=True, show_profile=True):
    if not show_rating and not show_profile:
        return None
    if selected_brand not in observed.columns:
        return None

    plot_data = pd.DataFrame({
        "Top 2 Box (%)": observed[selected_brand],
        "Difference vs Expected (pp)": difference[selected_brand],
    }).dropna()

    if plot_data.empty:
        return None

    y = np.arange(len(plot_data))
    fig_height = max(6, len(plot_data) * 0.55)

    if show_rating and show_profile:
        fig, (ax1, ax2) = plt.subplots(
            ncols=2, figsize=(16, fig_height),
            gridspec_kw={"width_ratios": [1.2, 1]},
        )
    elif show_rating:
        fig, ax1 = plt.subplots(figsize=(10, fig_height))
        ax2 = None
    else:
        fig, ax2 = plt.subplots(figsize=(10, fig_height))
        ax1 = None

    if ax1 is not None:
        ax1.barh(y, plot_data["Top 2 Box (%)"], color="#8DBB58", edgecolor="black")
        ax1.set_yticks(y)
        ax1.set_yticklabels(plot_data.index)
        ax1.invert_yaxis()
        ax1.set_xlabel("Top-2-Box (%)")
        ax1.set_title(f"{selected_brand} | Attribute rating")
        ax1.grid(axis="x", linestyle=":", alpha=0.5)
        for idx, value in enumerate(plot_data["Top 2 Box (%)"]):
            ax1.text(value + 0.6, idx, f"{value:.1f}%", va="center", fontsize=9)

    if ax2 is not None:
        diffs = plot_data["Difference vs Expected (pp)"]
        colors = ["#79B84A" if v >= 0 else "#E53935" for v in diffs]
        ax2.barh(y, diffs, color=colors, edgecolor="black")
        ax2.axvline(0, color="black", linewidth=0.9)
        ax2.set_yticks(y)
        ax2.set_yticklabels([] if show_rating else plot_data.index)
        ax2.invert_yaxis()
        ax2.set_xlabel("Percentage-point difference")
        ax2.set_title("Profile: Observed − Expected")
        ax2.grid(axis="x", linestyle=":", alpha=0.5)
        for idx, value in enumerate(diffs):
            offset = 0.4 if value >= 0 else -0.4
            ax2.text(value + offset, idx, f"{value:+.1f}", va="center",
                     ha="left" if value >= 0 else "right", fontsize=9)

    fig.suptitle(f"Brand Profile — {selected_brand} | Wave {wave}",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_perceptual_map(difference, selected_brand, wave, competition_mode="ALL"):
    matrix = difference.astype(float).dropna(axis=0, how="all").dropna(axis=1, how="all")
    matrix = matrix.fillna(0)

    if matrix.shape[0] < 2 or matrix.shape[1] < 2:
        return None, f"Not enough attributes/brands to create a perceptual map for Wave {wave}."

    U, singular_values, Vt = np.linalg.svd(matrix.to_numpy(), full_matrices=False)
    if len(singular_values) < 2:
        return None, f"Only one dimension is available for Wave {wave}; map skipped."

    scale = np.sqrt(singular_values[:2])
    attr_xy = U[:, :2] * scale
    brand_xy = Vt[:2, :].T * scale

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(attr_xy[:, 0], attr_xy[:, 1], marker="o", s=55,
               color="#D9534F", label="Attributes")

    for i, attribute in enumerate(matrix.index):
        x, y = attr_xy[i]
        ax.plot([0, x], [0, y], color="#D9534F", alpha=0.25, linewidth=1)
        ax.annotate(attribute, (x, y), xytext=(5, 5), textcoords="offset points",
                    fontsize=8, color="darkred")

    other_label = "Competitor brands" if competition_mode == "COMPETITOR" else "Other brands"
    other_labeled = False

    for i, brand in enumerate(matrix.columns):
        x, y = brand_xy[i]
        is_selected = brand == selected_brand
        if is_selected:
            label = "Selected brand"
        elif not other_labeled:
            label = other_label
            other_labeled = True
        else:
            label = None

        ax.scatter(
            x, y, marker="s",
            s=180 if is_selected else 100,
            color="#F39C12" if is_selected else "#2878B5",
            edgecolor="black" if is_selected else "none",
            linewidth=1.2, zorder=5, label=label,
        )
        ax.annotate(
            brand, (x, y), xytext=(6, 6), textcoords="offset points",
            fontsize=10,
            fontweight="bold" if is_selected else "normal",
            color="#9A5B00" if is_selected else "navy",
        )

    suffix = " (Competitors Only)" if competition_mode == "COMPETITOR" else " (All Brands)"
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_title(f"Perceptual Map — Wave {wave}{suffix}", fontweight="bold")
    ax.set_xlabel("Dimension 1")
    ax.set_ylabel("Dimension 2")
    ax.grid(linestyle=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    return fig, None


# ---------------------------------------------------------------------------
# Excel export
# ---------------------------------------------------------------------------
def safe_sheet_name(prefix: str, wave: str) -> str:
    name = re.sub(r"[\[\]:*?/\\]", "_", f"{prefix}_{wave}")
    return name[:31]


def build_excel(observed_tables, expected_tables, difference_tables) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for wave in observed_tables:
            observed_tables[wave].to_excel(writer, sheet_name=safe_sheet_name("Observed", wave))
            expected_tables[wave].to_excel(writer, sheet_name=safe_sheet_name("Expected", wave))
            difference_tables[wave].to_excel(writer, sheet_name=safe_sheet_name("Diff", wave))
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Main analysis + rendering
# ---------------------------------------------------------------------------
def run_brand_analysis(df, waves, wave_label_map, attributes, selected_brand,
                       selected_wave, competition_mode, selected_outputs):
    if not selected_outputs:
        st.warning("Please select at least one output option.")
        return

    if df.loc[df["Brand"] == selected_brand].empty:
        st.error(f"No records found for {selected_brand}.")
        return

    waves_to_analyse = waves if selected_wave == ALL_WAVES else [selected_wave]
    comp_label = "Competitor" if competition_mode == "COMPETITOR" else "All (Competitor and Non Competitor)"

    st.markdown(
        f"- **Brand:** {selected_brand}\n"
        f"- **Wave:** {'All the waves' if selected_wave == ALL_WAVES else wave_label_map.get(selected_wave, selected_wave)}\n"
        f"- **Competition filter:** {comp_label}\n"
        f"- **Outputs:** {', '.join(selected_outputs)}"
    )

    observed_tables, expected_tables, difference_tables = {}, {}, {}

    for wave in waves_to_analyse:
        wave_data = df.loc[df["Wave"] == wave]
        if wave_data.empty:
            st.info(f"No records found for {wave}.")
            continue

        # Full-market tables first so Expected values reflect all brands/attributes
        observed = calculate_top2_table(wave_data, attributes)
        expected = calculate_expected_table(observed)
        difference = observed - expected

        st.divider()
        st.subheader(f"{selected_brand} | {wave_label_map.get(wave, wave)}")

        if selected_brand not in observed.columns:
            st.warning(f"{selected_brand} is not available in {wave}.")
            continue

        # ---- Competition filter -------------------------------------------
        # Step 1: attributes where the selected brand has a positive difference
        # Step 2: brands that are also positive on at least one of those attributes
        # Step 3: ALL outputs use only those attributes (rows) and brands (columns)
        if competition_mode == "COMPETITOR":
            positive_attrs = difference.index[difference[selected_brand] > 0].tolist()

            if not positive_attrs:
                st.warning(
                    f"{selected_brand} has no positive attributes in this wave, "
                    "so there is nothing to compare against competitors."
                )
                continue

            shortlisted = [
                b for b in difference.columns
                if b != selected_brand and (difference.loc[positive_attrs, b] > 0).any()
            ]
            active_brands = [selected_brand] + shortlisted

            st.markdown(
                f"- **Positive attributes ({len(positive_attrs)}):** {', '.join(positive_attrs)}\n"
                f"- **Shortlisted competitors ({len(shortlisted)}):** "
                f"{', '.join(shortlisted) if shortlisted else 'None'}"
            )

            view_observed = observed.loc[positive_attrs, active_brands]
            view_expected = expected.loc[positive_attrs, active_brands]
            view_difference = difference.loc[positive_attrs, active_brands]
        else:
            view_observed, view_expected, view_difference = observed, expected, difference

        observed_tables[wave] = view_observed
        expected_tables[wave] = view_expected
        difference_tables[wave] = view_difference

        # Output 1: Difference table
        if "Difference Table" in selected_outputs:
            st.markdown("**Difference Table — Observed minus Expected (percentage points)**")
            styled = (
                view_difference.style
                .format("{:+.2f}")
                .background_gradient(cmap="RdBu_r", vmin=-15, vmax=15, axis=None)
            )
            st.dataframe(styled, use_container_width=True)

        # Outputs 2 & 3: Attribute rating / Profile
        show_rating = "Attribute rating" in selected_outputs
        show_profile = "Profile" in selected_outputs
        if show_rating or show_profile:
            fig = plot_selected_brand_profile(
                view_observed, view_difference, selected_brand, wave,
                show_rating=show_rating, show_profile=show_profile,
            )
            if fig is not None:
                st.pyplot(fig)
                plt.close(fig)

        # Output 4: Perceptual map
        if "Perceptual Map" in selected_outputs:
            fig, msg = plot_perceptual_map(
                view_difference, selected_brand, wave, competition_mode
            )
            if fig is not None:
                st.pyplot(fig)
                plt.close(fig)
            elif msg:
                st.info(msg)

    if observed_tables:
        st.divider()
        st.download_button(
            "⬇️ Download tables as Excel",
            data=build_excel(observed_tables, expected_tables, difference_tables),
            file_name=f"brand_analysis_{selected_brand}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("📊 Brand Analysis Dashboard")
st.caption("Top-2-Box ratings vs. expected values, brand profile and perceptual map.")

with st.sidebar:
    st.header("1. Upload data")
    uploaded = st.file_uploader("Excel file (.xlsx)", type=["xlsx", "xls"])

if uploaded is None:
    st.info("Upload your Excel survey file from the sidebar to get started.")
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

# Attributes are taken from the Excel columns (editable in the sidebar)
detected_attributes = detect_attribute_columns(raw_df)
with st.sidebar:
    attributes = st.multiselect(
        "Attribute columns",
        options=[c for c in raw_df.columns if c not in ("Wave", "Brand")],
        default=detected_attributes,
        help="Auto-detected from the Excel columns. Add or remove columns if needed.",
    )

if not attributes:
    st.error("Select at least one attribute column in the sidebar.")
    st.stop()

df = prepare_data(raw_df, attributes)

brands = sorted(df["Brand"].dropna().unique().tolist())
waves = sorted(df["Wave"].dropna().unique().tolist())

wave_label_map = {}
for i, w in enumerate(waves):
    wave_label_map[w] = (
        f"Wave {i + 1} ({WAVE_PERIOD_LABELS[i]})" if i < len(WAVE_PERIOD_LABELS) else f"Wave {i + 1}"
    )
wave_label_map[ALL_WAVES] = "All the waves"

with st.expander(f"Dataset preview — {df.shape[0]:,} rows × {df.shape[1]} columns"):
    st.dataframe(df.head(20), use_container_width=True)

with st.sidebar:
    st.header("2. Filters")
    brand = st.selectbox("Select brand", brands)
    wave = st.selectbox(
        "Select wave",
        [ALL_WAVES] + waves,
        index=0,
        format_func=lambda v: wave_label_map.get(v, v),
    )
    competition_label = st.selectbox(
        "Competition",
        ["All (Competitor and Non Competitor)", "Competitor"],
    )
    competition_mode = "COMPETITOR" if competition_label == "Competitor" else "ALL"
    outputs = st.multiselect("Outputs", OUTPUT_OPTIONS, default=OUTPUT_OPTIONS)
    run = st.button("Run brand analysis", type="primary", use_container_width=True)

# Keep results visible across reruns (e.g. after clicking the download button)
if run:
    st.session_state["params"] = dict(
        brand=brand, wave=wave, competition_mode=competition_mode,
        outputs=outputs, attributes=list(attributes),
    )

params = st.session_state.get("params")

# Drop stale results if a different file/sheet no longer has these columns
if params and not all(a in df.columns for a in params["attributes"]):
    st.session_state.pop("params", None)
    params = None

if params is None:
    st.info("Choose your filters in the sidebar and click **Run brand analysis**.")
else:
    run_brand_analysis(
        df, waves, wave_label_map, params["attributes"],
        params["brand"], params["wave"], params["competition_mode"], params["outputs"],
    )
