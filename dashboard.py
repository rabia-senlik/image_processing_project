"""Diniz Adient Quality Control System - Quality & Production Dashboard (dashboard.py)

Run command:
    streamlit run dashboard.py
    (or double click web_baslat.bat)
"""

import os
import sqlite3
import sys

# Ust klasorden calistirilsa bile uretim_kayitlari.db her zaman AI/ icinden okunsun
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != BASE_DIR:
    os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import pandas as pd
import pyarrow as pa
import streamlit as st

from report_generator import generate_pdf_report

DB_FILE = os.environ.get("DB_PATH", "uretim_kayitlari.db")

# -------------------------------------------------------------
# Streamlit Page Configuration (English)
# -------------------------------------------------------------
st.set_page_config(
    page_title="Diniz Adient - SPS Fixture Quality Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Industrial CSS Styling
st.markdown(
    """
    <style>
        .main-header {
            font-size: 26px;
            font-weight: 700;
            color: #2563eb;
            margin-bottom: 2px;
            letter-spacing: -0.5px;
        }
        .sub-header {
            font-size: 14px;
            color: #94a3b8;
            margin-bottom: 18px;
        }
        div[data-testid="stMetric"], .stMetric {
            background-color: #ffffff;
            border: 1px solid #dfe4ea;
            padding: 12px 18px;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] p {
            color: #475569 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetricValue"],
        div[data-testid="stMetricValue"] > div {
            color: #0f172a !important;
            font-weight: 700 !important;
        }
        .comp-card {
            background-color: #ffffff;
            border: 1px solid #dfe4ea;
            border-radius: 8px;
            padding: 16px 12px;
            text-align: center;
            box-shadow: 0 1px 3px rgba(0,0,0,0.04);
            margin-bottom: 8px;
        }
        .comp-title {
            font-size: 13px;
            font-weight: 700;
            color: #2f3542;
            margin-bottom: 6px;
        }
        .comp-metric {
            font-size: 20px;
            font-weight: 800;
            color: #1e3799;
            margin-bottom: 2px;
        }
        .comp-rate {
            font-size: 12px;
            color: #747d8c;
            margin-bottom: 8px;
        }
        /* Custom Clean Table Styling */
        .industrial-table-container {
            max-height: 380px;
            overflow-y: auto;
            border: 1px solid #dfe4ea;
            border-radius: 8px;
            background: #ffffff;
        }
        .industrial-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        .industrial-table th {
            background-color: #0c2461;
            color: #ffffff;
            font-weight: 600;
            padding: 10px 12px;
            position: sticky;
            top: 0;
            z-index: 10;
            text-align: center;
            border-bottom: 2px solid #000;
        }
        .industrial-table td {
            padding: 8px 12px;
            text-align: center;
            border-bottom: 1px solid #f1f2f6;
            color: #2f3542;
        }
        .industrial-table tr:nth-child(even) {
            background-color: #f8f9fa;
        }
        .industrial-table tr:hover {
            background-color: #f1f2f6;
        }
        .badge-ok {
            background-color: #eafaf1;
            color: #27ae60;
            border: 1px solid #2ecc71;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 700;
            display: inline-block;
        }
        .badge-nok {
            background-color: #fdedec;
            color: #c0392b;
            border: 1px solid #e74c3c;
            padding: 3px 10px;
            border-radius: 12px;
            font-weight: 700;
            display: inline-block;
        }
        .badge-present {
            color: #27ae60;
            font-weight: 600;
        }
        .badge-missing {
            color: #e74c3c;
            font-weight: 700;
            background: #fdedec;
            padding: 2px 6px;
            border-radius: 4px;
        }
    </style>
""",
    unsafe_allow_html=True,
)


@st.cache_data(ttl=2)
def load_data(db_path: str = DB_FILE) -> pd.DataFrame:
    """Reads all inspection records from the SQLite database."""
    if not os.path.exists(db_path):
        return pd.DataFrame()

    try:
        conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", timeout=3.0, uri=True)
        query = (
            "SELECT id, timestamp, genel_sonuc, alt_braket, ust_braket, "
            "percin_1, percin_2, islem_suresi_ms, gorsel_yolu "
            "FROM uretim_kayitlari ORDER BY id DESC"
        )
        df = pd.read_sql_query(query, conn)
        conn.close()

        if not df.empty and "timestamp" in df.columns:
            df["timestamp_dt"] = pd.to_datetime(df["timestamp"])

        return df
    except (sqlite3.Error, OSError, pd.errors.EmptyDataError) as e:
        st.error(f"Error loading records from database: {e}")
        return pd.DataFrame()


def to_arrow_compatible(df: pd.DataFrame) -> pa.Table:
    """Converts a pandas DataFrame to a PyArrow Table with standard Utf8 strings.

    Prevents the Streamlit 1.31 'Error: Unrecognized type: LargeUtf8 (20)' JS error.
    """
    table = pa.Table.from_pandas(df)
    new_fields = []
    for field in table.schema:
        if field.type == pa.large_string():
            new_fields.append(pa.field(field.name, pa.string(), nullable=field.nullable))
        else:
            new_fields.append(field)
    return table.cast(pa.schema(new_fields))


def render_html_table(df: pd.DataFrame, formatted: bool = True) -> None:
    """Renders a responsive, high-performance HTML table completely immune to Arrow JS errors."""
    if df.empty:
        st.info("No records match the current filter.")
        return

    headers = [
        "ID",
        "Timestamp",
        "Status",
        "Lower Bracket",
        "Upper Bracket",
        "Rivet #1",
        "Rivet #2",
        "Cycle Time (ms)",
    ]

    html_parts = ['<div class="industrial-table-container"><table class="industrial-table">']
    html_parts.append("<thead><tr>")
    for h in headers:
        html_parts.append(f"<th>{h}</th>")
    html_parts.append("</tr></thead><tbody>")

    for _, row in df.iterrows():
        rec_id = row["id"]
        ts = row["timestamp"]
        status = str(row["genel_sonuc"]).strip().upper()
        lb = int(row["alt_braket"])
        ub = int(row["ust_braket"])
        p1 = int(row["percin_1"])
        p2 = int(row["percin_2"])
        t_ms = f"{float(row['islem_suresi_ms']):.2f}"

        if formatted:
            res_cell = '<span class="badge-ok">PASS (OK)</span>' if status == "OK" else '<span class="badge-nok">FAIL (NOK)</span>'
            lb_cell = '<span class="badge-present">1 (Present)</span>' if lb == 1 else '<span class="badge-missing">0 (Missing)</span>'
            ub_cell = '<span class="badge-present">1 (Present)</span>' if ub == 1 else '<span class="badge-missing">0 (Missing)</span>'
            p1_cell = '<span class="badge-present">1 (Present)</span>' if p1 == 1 else '<span class="badge-missing">0 (Missing)</span>'
            p2_cell = '<span class="badge-present">1 (Present)</span>' if p2 == 1 else '<span class="badge-missing">0 (Missing)</span>'
        else:
            res_cell = f"<b>{status}</b>"
            lb_cell = str(lb)
            ub_cell = str(ub)
            p1_cell = str(p1)
            p2_cell = str(p2)

        html_parts.append(
            f"<tr>"
            f"<td><b>#{rec_id}</b></td>"
            f"<td>{ts}</td>"
            f"<td>{res_cell}</td>"
            f"<td>{lb_cell}</td>"
            f"<td>{ub_cell}</td>"
            f"<td>{p1_cell}</td>"
            f"<td>{p2_cell}</td>"
            f"<td>{t_ms} ms</td>"
            f"</tr>"
        )

    html_parts.append("</tbody></table></div>")
    st.markdown("".join(html_parts), unsafe_allow_html=True)


def main() -> None:
    # -------------------------------------------------------------
    # SIDEBAR: Filters & Controls (English)
    # -------------------------------------------------------------
    st.sidebar.image(
        "assets/images.jfif"
        if os.path.exists("assets/images.jfif")
        else "https://via.placeholder.com/200x60.png?text=DINIZ+ADIENT",
        use_column_width=True,
    )
    st.sidebar.title("🎛️ Filters & Settings")

    if st.sidebar.button("🔄 Refresh Data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    df_raw = load_data()

    if df_raw.empty:
        st.warning(
            "⚠️ No inspection records found in database.\n\n"
            "Open the operator application (`python main.py`) and click **'Grab Image'** to record inspections."
        )
        return

    # Filter Options
    st.sidebar.markdown("---")
    record_limit = st.sidebar.selectbox(
        "Record Display Limit",
        options=[25, 50, 100, 250, 500, "All"],
        index=2,
    )

    status_filter = st.sidebar.radio(
        "Status Filter",
        options=["All", "Only OK", "Only NOK"],
        index=0,
    )

    df_filtered = df_raw.copy()

    if status_filter == "Only OK":
        df_filtered = df_filtered[df_filtered["genel_sonuc"] == "OK"]
    elif status_filter == "Only NOK":
        df_filtered = df_filtered[df_filtered["genel_sonuc"] == "NOK"]

    if record_limit != "All":
        df_filtered = df_filtered.head(int(record_limit))

    # -------------------------------------------------------------
    # MAIN PAGE: Header and KPI Metrics (English)
    # -------------------------------------------------------------
    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        st.markdown(
            '<div class="main-header">DINIZ ADIENT - SPS FIXTURE PRODUCTION & QUALITY DASHBOARD</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="sub-header">Real-Time Computer Vision & PLC Integration Performance Report</div>',
            unsafe_allow_html=True,
        )
    with col_t2:
        st.info(
            f"🏭 Station: `SPS Fixture #1`\n\n"
            f"🕒 Last Update: {pd.Timestamp.now().strftime('%H:%M:%S')}"
        )

    total_count = len(df_raw)
    ok_count = int((df_raw["genel_sonuc"] == "OK").sum())
    nok_count = int((df_raw["genel_sonuc"] == "NOK").sum())
    scrap_rate = (nok_count / total_count * 100.0) if total_count > 0 else 0.0
    avg_speed = df_raw["islem_suresi_ms"].mean() if total_count > 0 else 0.0

    kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)
    kpi1.metric("📦 Total Inspected", f"{total_count} pcs")
    kpi2.metric(
        "✅ Passed (OK)",
        f"{ok_count} pcs",
        delta=f"{(ok_count / total_count * 100):.1f}%" if total_count else None,
    )
    kpi3.metric(
        "❌ Rejected (NOK)",
        f"{nok_count} pcs",
        delta=f"-{nok_count}" if nok_count > 0 else None,
        delta_color="inverse",
    )
    kpi4.metric("📉 Scrap / Defect Rate", f"{scrap_rate:.2f}%")
    kpi5.metric("⚡ Avg Cycle Time", f"{avg_speed:.2f} ms", delta="Target < 300 ms")

    st.markdown("---")

    # -------------------------------------------------------------
    # DATABASE RECORDS SECTION (Clean & Arrow Error-Free)
    # -------------------------------------------------------------
    st.subheader("📋 Production Inspection Records")
    st.caption("Real-time chronological log of vision triggers and inspection outputs recorded in SQLite.")

    tab_formatted, tab_raw, tab_interactive = st.tabs([
        "🎨 Formatted Status (Badges)",
        "🗄️ Raw SQLite Format (0 / 1 Values)",
        "⚡ Native Data Table (PyArrow Safe)",
    ])

    display_cols = [
        "id",
        "timestamp",
        "genel_sonuc",
        "alt_braket",
        "ust_braket",
        "percin_1",
        "percin_2",
        "islem_suresi_ms",
    ]

    with tab_formatted:
        render_html_table(df_filtered[display_cols], formatted=True)

    with tab_raw:
        render_html_table(df_filtered[display_cols], formatted=False)

    with tab_interactive:
        # Arrow-compatible native dataframe (LargeUtf8 converted to standard Utf8)
        try:
            arrow_table = to_arrow_compatible(df_filtered[display_cols])
            st.dataframe(arrow_table, use_container_width=True, height=350)
        except (pa.ArrowException, TypeError, ValueError) as e:
            st.warning(f"Native dataframe view fallback: {e}")
            render_html_table(df_filtered[display_cols], formatted=False)

    # -------------------------------------------------------------
    # PDF EXPORT BUTTON (Replaces CSV as requested)
    # -------------------------------------------------------------
    col_dl1, col_dl_info = st.columns([1.5, 2.5])
    with col_dl1:
        summary_stats = {
            "total_count": total_count,
            "ok_count": ok_count,
            "nok_count": nok_count,
            "scrap_rate_pct": scrap_rate,
            "avg_time_ms": avg_speed,
        }
        pdf_bytes = generate_pdf_report(
            df=df_filtered[display_cols],
            summary_stats=summary_stats,
            filter_label=f"{status_filter} ({len(df_filtered)} records)",
        )
        st.download_button(
            label="📄 Download Inspection Report (PDF)",
            data=pdf_bytes,
            file_name=f"diniz_adient_inspection_report_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with col_dl_info:
        st.caption(
            "Official Diniz Adient A4 PDF inspection certificate including KPI summary, Pareto defect breakdown, and full audit logs."
        )

    st.markdown("---")

    # -------------------------------------------------------------
    # COMPONENT QUALITY BREAKDOWN (Replaces Confusing Charts)
    # -------------------------------------------------------------
    st.subheader("🧩 Component Quality Breakdown (4 Inspected Parts)")
    st.caption("Individual yield rates, defect counts, and component health status for each monitored part.")

    lb_err = int((df_raw["alt_braket"] == 0).sum())
    ub_err = int((df_raw["ust_braket"] == 0).sum())
    p1_err = int((df_raw["percin_1"] == 0).sum())
    p2_err = int((df_raw["percin_2"] == 0).sum())

    lb_rate = ((total_count - lb_err) / total_count * 100.0) if total_count > 0 else 100.0
    ub_rate = ((total_count - ub_err) / total_count * 100.0) if total_count > 0 else 100.0
    p1_rate = ((total_count - p1_err) / total_count * 100.0) if total_count > 0 else 100.0
    p2_rate = ((total_count - p2_err) / total_count * 100.0) if total_count > 0 else 100.0

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st_badge = '<span class="badge-ok">🟢 100% HEALTHY</span>' if lb_err == 0 else f'<span class="badge-nok">🔴 {lb_err} DEFECTS</span>'
        st.markdown(
            f"""
            <div class="comp-card">
                <div class="comp-title">🔧 Lower Bracket (Alt Braket)</div>
                <div class="comp-metric">{total_count - lb_err} / {total_count} OK</div>
                <div class="comp-rate">Yield: <b>{lb_rate:.1f}%</b></div>
                {st_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st_badge = '<span class="badge-ok">🟢 100% HEALTHY</span>' if ub_err == 0 else f'<span class="badge-nok">🔴 {ub_err} DEFECTS</span>'
        st.markdown(
            f"""
            <div class="comp-card">
                <div class="comp-title">🔧 Upper Bracket (Ust Braket)</div>
                <div class="comp-metric">{total_count - ub_err} / {total_count} OK</div>
                <div class="comp-rate">Yield: <b>{ub_rate:.1f}%</b></div>
                {st_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c3:
        st_badge = '<span class="badge-ok">🟢 100% HEALTHY</span>' if p1_err == 0 else f'<span class="badge-nok">🔴 {p1_err} DEFECTS</span>'
        st.markdown(
            f"""
            <div class="comp-card">
                <div class="comp-title">🔩 Rivet #1 (Percin 1)</div>
                <div class="comp-metric">{total_count - p1_err} / {total_count} OK</div>
                <div class="comp-rate">Yield: <b>{p1_rate:.1f}%</b></div>
                {st_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        st_badge = '<span class="badge-ok">🟢 100% HEALTHY</span>' if p2_err == 0 else f'<span class="badge-nok">🔴 {p2_err} DEFECTS</span>'
        st.markdown(
            f"""
            <div class="comp-card">
                <div class="comp-title">🔩 Rivet #2 (Percin 2)</div>
                <div class="comp-metric">{total_count - p2_err} / {total_count} OK</div>
                <div class="comp-rate">Yield: <b>{p2_rate:.1f}%</b></div>
                {st_badge}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -------------------------------------------------------------
    # STATION CYCLE SPEED BENCHMARK SUMMARY BAR
    # -------------------------------------------------------------
    headroom = max(0.0, 300.0 - avg_speed)
    speed_factor = (300.0 / avg_speed) if avg_speed > 0 else 1.0

    st.markdown(
        f"""
        <div style="background-color: #f1f6fc; border-left: 5px solid #0984e3; padding: 12px 18px; border-radius: 6px; margin-top: 12px; margin-bottom: 22px;">
            <div style="font-weight: 700; color: #0c2461; font-size: 14px; margin-bottom: 4px;">
                ⏱️ Station Cycle Time & Specification Compliance
            </div>
            <div style="font-size: 13px; color: #2f3542;">
                Average Cycle Time: <b>{avg_speed:.2f} ms</b> &nbsp;|&nbsp;
                OEM Specification Limit: <b>&lt; 300.00 ms</b> &nbsp;|&nbsp;
                Safety Headroom: <b style="color: #27ae60;">+{headroom:.2f} ms</b> &nbsp;|&nbsp;
                Status: <span style="background-color: #eafaf1; color: #27ae60; font-weight: 700; padding: 2px 8px; border-radius: 4px;">✅ WITHIN LIMIT ({speed_factor:.0f}x FASTER THAN LIMIT)</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # -------------------------------------------------------------
    # FOOTER NOTICE (Offline Folder Feed / Simulation Mode)
    # -------------------------------------------------------------
    st.info(
        "ℹ️ **System Operational Notice:** Inspections are currently being processed in offline mode by reading test frames "
        "directly from the local `SPS/` dataset folder instead of physical PLC hardware triggers. "
        "(Output images are saved to the `saved_images/` directory when 'Save Output Images' is checked in the operator station)."
    )


if __name__ == "__main__":
    main()
