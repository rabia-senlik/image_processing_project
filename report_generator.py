"""Diniz Adient Kalite Kontrol Sistemi - PDF Rapor Uretici (report_generator.py)

Bu modul, kalite kontrol uretim kayitlarini profesyonel, endustriyel standartlarda
A4 PDF raporuna donusturur.
"""

import io
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class NumberedCanvas(canvas.Canvas):
    """Her sayfaya 'Sayfa X / Y' seklinde toplam sayfa sayisini basan ozel canvas."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            super().showPage()
        super().save()

    def draw_page_number(self, page_count: int) -> None:
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#7f8c8d"))

        # Footer text and line
        page_width, _ = A4
        self.setStrokeColor(colors.HexColor("#bdc3c7"))
        self.setLineWidth(0.5)
        self.line(30, 30, page_width - 30, 30)

        left_text = "DINIZ ADIENT Automotive - SPS Seat Slide Fixture Quality Assurance"
        right_text = f"Page {self._pageNumber} of {page_count}"
        self.drawString(30, 18, left_text)
        self.drawRightString(page_width - 30, 18, right_text)

        self.restoreState()


def generate_pdf_report(
    df: pd.DataFrame,
    summary_stats: dict[str, Any] | None = None,
    filter_label: str = "All Records",
) -> bytes:
    """Uretim kayitlari tablosunu ve KPI ozetini profesyonel bir PDF'e donusturur.

    Args:
        df: Raporlanacak uretim kayitlari DataFrame'i.
        summary_stats: Toplam, OK, NOK ve ortalama sure bilgileri.
        filter_label: Uygulanan filtre bilgisi ('All', 'Only OK', 'Only NOK').

    Returns:
        bytes: Olusturulan PDF dosyasinin bayt icerigi.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=30,
        rightMargin=30,
        topMargin=35,
        bottomMargin=45,
    )

    styles = getSampleStyleSheet()

    # Ozel Stiller
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=21,
        textColor=colors.HexColor("#1e3799"),
        alignment=0,
    )
    subtitle_style = ParagraphStyle(
        "ReportSub",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#57606f"),
        alignment=0,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#2f3542"),
        spaceAfter=6,
    )
    cell_style = ParagraphStyle(
        "CellNormal",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        alignment=1,
    )
    cell_bold = ParagraphStyle(
        "CellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )

    story: list[Any] = []

    # 1. HEADER (Baslik ve Uretim Istasyonu Bilgisi)
    report_time = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    header_table_data = [
        [
            Paragraph("DINIZ ADIENT - PRODUCTION & QUALITY REPORT", title_style),
            Paragraph(
                f"<b>Generated:</b> {report_time}<br/><b>Station:</b> SPS Fixture #1",
                ParagraphStyle("HeaderMeta", parent=styles["Normal"], fontSize=8.5, leading=12, alignment=2, textColor=colors.HexColor("#57606f")),
            ),
        ],
        [
            Paragraph("Automated Computer Vision & PLC Cycle Inspection Log", subtitle_style),
            Paragraph(f"<b>Filter:</b> {filter_label}", ParagraphStyle("HeaderFilter", parent=styles["Normal"], fontSize=8.5, leading=12, alignment=2, textColor=colors.HexColor("#1e3799"))),
        ],
    ]
    t_header = Table(header_table_data, colWidths=[360, 175])
    t_header.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    story.append(t_header)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1e3799"), spaceAfter=12))

    # 2. KPI OZET KARTLARI
    total_recs = len(df)
    if summary_stats is None:
        ok_cnt = int((df["genel_sonuc"] == "OK").sum()) if not df.empty else 0
        nok_cnt = int((df["genel_sonuc"] == "NOK").sum()) if not df.empty else 0
        scrap = (nok_cnt / total_recs * 100.0) if total_recs > 0 else 0.0
        avg_ms = df["islem_suresi_ms"].mean() if total_recs > 0 else 0.0
    else:
        total_recs = summary_stats.get("total_count", total_recs)
        ok_cnt = summary_stats.get("ok_count", 0)
        nok_cnt = summary_stats.get("nok_count", 0)
        scrap = summary_stats.get("scrap_rate_pct", 0.0)
        avg_ms = summary_stats.get("avg_time_ms", 0.0)

    story.append(Paragraph("Executive Summary & Quality KPIs", section_style))

    kpi_table_data = [
        ["Total Inspected", "Passed (OK)", "Rejected (NOK)", "Scrap Rate", "Avg Cycle Time"],
        [
            f"{total_recs} pcs",
            f"{ok_cnt} pcs",
            f"{nok_cnt} pcs",
            f"{scrap:.2f}%",
            f"{avg_ms:.2f} ms",
        ],
    ]
    t_kpi = Table(kpi_table_data, colWidths=[107, 107, 107, 107, 107])
    t_kpi.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3799")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.5),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#f8f9fa")),
        ("TEXTCOLOR", (0, 1), (-1, 1), colors.HexColor("#2f3542")),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 10.5),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dcdde1")),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        # NOK Column highlight
        ("TEXTCOLOR", (2, 1), (2, 1), colors.HexColor("#c0392b")),
        ("TEXTCOLOR", (1, 1), (1, 1), colors.HexColor("#27ae60")),
    ]))
    story.append(t_kpi)
    story.append(Spacer(1, 14))

    # 3. HATA DAGILIMI OZETI (Pareto Summary)
    nok_df = df[df["genel_sonuc"] == "NOK"] if not df.empty else pd.DataFrame()
    if not nok_df.empty:
        r1_err = int((nok_df["percin_1"] == 0).sum())
        r2_err = int((nok_df["percin_2"] == 0).sum())
        ub_err = int((nok_df["ust_braket"] == 0).sum())
        lb_err = int((nok_df["alt_braket"] == 0).sum())

        story.append(Paragraph("Defect Breakdown (Pareto Analysis)", section_style))
        defect_data = [
            ["Component / Check", "Defect Count", "Share of Total Defects", "Primary Root Cause"],
            [
                "Rivet #1 (Percin 1)",
                f"{r1_err}",
                f"{(r1_err/nok_cnt*100):.1f}%" if nok_cnt else "0%",
                "Missing rivet or misaligned hole insertion",
            ],
            [
                "Rivet #2 (Percin 2)",
                f"{r2_err}",
                f"{(r2_err/nok_cnt*100):.1f}%" if nok_cnt else "0%",
                "Missing rivet or dark reflection shadow",
            ],
            [
                "Upper Bracket (Ust Braket)",
                f"{ub_err}",
                f"{(ub_err/nok_cnt*100):.1f}%" if nok_cnt else "0%",
                "Seat slide mounting bracket missing",
            ],
            [
                "Lower Bracket (Alt Braket)",
                f"{lb_err}",
                f"{(lb_err/nok_cnt*100):.1f}%" if nok_cnt else "0%",
                "Base mounting bracket missing",
            ],
        ]
        t_defect = Table(defect_data, colWidths=[150, 75, 110, 200])
        t_defect.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f3542")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("ALIGN", (1, 0), (2, -1), "CENTER"),
            ("ALIGN", (3, 0), (3, -1), "LEFT"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#ced6e0")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t_defect)
        story.append(Spacer(1, 14))

    # 4. DETAYLI DENETIM TABLOSU (Production Records Table)
    story.append(Paragraph(f"Detailed Production Inspection Log ({len(df)} Records)", section_style))

    if df.empty:
        story.append(Paragraph("No records found to display.", styles["Normal"]))
    else:
        table_rows: list[list[Any]] = [
            [
                Paragraph("<b>ID</b>", cell_bold),
                Paragraph("<b>Timestamp</b>", cell_bold),
                Paragraph("<b>Result</b>", cell_bold),
                Paragraph("<b>Lower Brk</b>", cell_bold),
                Paragraph("<b>Upper Brk</b>", cell_bold),
                Paragraph("<b>Rivet #1</b>", cell_bold),
                Paragraph("<b>Rivet #2</b>", cell_bold),
                Paragraph("<b>Time (ms)</b>", cell_bold),
            ]
        ]

        row_styles = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0c2461")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dcdde1")),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]

        for i, (_, row) in enumerate(df.iterrows(), start=1):
            is_ok = str(row["genel_sonuc"]).strip().upper() == "OK"

            # Color formatting for Status
            res_color = "#27ae60" if is_ok else "#c0392b"
            res_text = f"<font color='{res_color}'><b>{row['genel_sonuc']}</b></font>"

            # Format components
            lb = "<font color='#27ae60'>OK (1)</font>" if row["alt_braket"] == 1 else "<font color='#c0392b'><b>NOK (0)</b></font>"
            ub = "<font color='#27ae60'>OK (1)</font>" if row["ust_braket"] == 1 else "<font color='#c0392b'><b>NOK (0)</b></font>"
            p1 = "<font color='#27ae60'>OK (1)</font>" if row["percin_1"] == 1 else "<font color='#c0392b'><b>NOK (0)</b></font>"
            p2 = "<font color='#27ae60'>OK (1)</font>" if row["percin_2"] == 1 else "<font color='#c0392b'><b>NOK (0)</b></font>"

            t_ms = f"{float(row['islem_suresi_ms']):.2f}"

            table_rows.append([
                Paragraph(str(row["id"]), cell_style),
                Paragraph(str(row["timestamp"]), cell_style),
                Paragraph(res_text, cell_style),
                Paragraph(lb, cell_style),
                Paragraph(ub, cell_style),
                Paragraph(p1, cell_style),
                Paragraph(p2, cell_style),
                Paragraph(t_ms, cell_style),
            ])

            if i % 2 == 0:
                row_styles.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f8f9fa")))

        t_data = Table(
            table_rows,
            colWidths=[35, 115, 50, 68, 68, 65, 65, 69],
            repeatRows=1,
        )
        t_data.setStyle(TableStyle(row_styles))
        story.append(t_data)

    doc.build(story, canvasmaker=NumberedCanvas)
    return buffer.getvalue()
