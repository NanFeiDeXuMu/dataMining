"""Fill the course Report_Template.docx with the Group 24 report and save Report.docx.

Usage: python build_report.py <template.docx> <Code dir> <out.docx>
Text marked [[...]] is a placeholder for the team and is highlighted in yellow.
"""

import re
import sys
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

TEMPLATE, CODE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
FIG_POSTER = CODE / "materials_v2" / "figures"
FIG_REPORT = CODE / "report" / "figures"

MEMBERS = [("Yixuan Liu", "50027321"), ("Zhike Tang", "50028026"), ("Zizhou Huang", "50026470")]

doc = Document(TEMPLATE)
body = doc.element.body

# ---------------------------------------------------------------- title block
title, group = doc.paragraphs[0], doc.paragraphs[1]
title.runs[0].text = "Spatiotemporal Association Patterns in NYC Taxi Trips"
group.runs[0].text = "Group 24"
members = doc.tables[0]
# The template lays out four members in a 2 x 2 grid; the group has three, so put them in one row of three
# equal columns: move the first cell of row 2 into row 1, then drop row 2 (and its unused fourth cell).
row1, row2 = members._tbl.tr_lst[:2]
row1.append(row2.tc_lst[0])
members._tbl.remove(row2)
col_w = str(9024 // 3)                         # the template's two 4512-twip columns, split three ways
grid = members._tbl.tblGrid
for gc in list(grid):
    grid.remove(gc)
for _ in range(3):
    gc = OxmlElement("w:gridCol"); gc.set(qn("w:w"), col_w); grid.append(gc)
cells = members.rows[0].cells
for i, cell in enumerate(cells):
    cell._tc.get_or_add_tcPr().get_or_add_tcW().set(qn("w:w"), col_w)
    name_run, id_run = cell.paragraphs[0].runs[:2]
    name, sid = MEMBERS[i]
    name_run.text = name
    placeholder = sid.startswith("[[")
    id_run.text = "\n" + (f"[{sid[2:-2]}]" if placeholder else sid)   # "\n" becomes the template's line break
    if placeholder:
        id_run.font.highlight_color = WD_COLOR_INDEX.YELLOW

# remove everything after the member table (keep the final section properties)
after = False
for child in list(body):
    if child is members._tbl:
        after = True
        continue
    if after and child.tag != qn("w:sectPr"):
        body.remove(child)


# ---------------------------------------------------------------- helpers
def add_runs(p, text, size=None):
    """**bold**, *italic*, `code`, [[placeholder]] (highlighted) and plain text."""
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*|`.+?`|\[\[.+?\]\])", text):
        if not part:
            continue
        if part.startswith("`"):
            r = p.add_run(part[1:-1]); r.font.name = "Courier New"; r.font.size = Pt(size or 10)
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("[["):
            r = p.add_run(f"[{part[2:-2]}]"); r.font.highlight_color = WD_COLOR_INDEX.YELLOW
        elif part.startswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
    return p


def para(text, style=None, align=None, size=None, keep_next=False):
    p = doc.add_paragraph(style=style)
    add_runs(p, text, size)
    if align is not None:
        p.alignment = align
    if keep_next:
        p.paragraph_format.keep_with_next = True
    return p


def h1(text):
    p = doc.add_paragraph(text, style="Heading 1")
    p.paragraph_format.keep_with_next = True
    return p


def h2(text):
    p = doc.add_paragraph(text, style="Heading 2")
    p.paragraph_format.keep_with_next = True
    return p


def fix_widths(t, widths_cm):
    """Set grid columns, every cell and the table width: WPS and Word read the grid, not just the cells."""
    tblPr = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    tblW = OxmlElement("w:tblW"); tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(sum(widths_cm) * 567)))
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed")
    tblPr.append(tblW); tblPr.append(layout)
    for j, w in enumerate(widths_cm):
        t.columns[j].width = Cm(w)
        for cell in t.columns[j].cells:
            cell.width = Cm(w)


def caption(text, above=False):
    p = para(text, style="Caption", align=WD_ALIGN_PARAGRAPH.CENTER)
    if above:
        p.paragraph_format.keep_with_next = True
    return p


def figure(path, width_cm, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    caption(text)


def figure_pair(left, right, widths, text):
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    fix_widths(t, [w + 0.3 for w in widths])
    for cell, path, w in zip(t.rows[0].cells, (left, right), widths):
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True       # keep the image row with its caption
        p.add_run().add_picture(str(path), width=Cm(w))
        cell.vertical_alignment = 1
    caption(text)


def border(el, edges, size=8):
    borders = OxmlElement("w:tcBorders" if el.tag == qn("w:tcPr") else "w:tblBorders")
    for edge in edges:
        b = OxmlElement(f"w:{edge}")
        b.set(qn("w:val"), "single"); b.set(qn("w:sz"), str(size)); b.set(qn("w:color"), "000000")
        borders.append(b)
    el.append(borders)


def table(header, rows, widths_cm, text, size=9.5, align=None, bold_rows=()):
    caption(text, above=True)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    fix_widths(t, widths_cm)
    border(t._tbl.tblPr, ["top", "bottom"], size=10)
    align = align or (["left"] + ["right"] * (len(header) - 1))
    for i, values in enumerate([header, *rows]):
        row = t.rows[i]
        trpr = row._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit"); trpr.append(cant)
        if i == 0:
            hdr = OxmlElement("w:tblHeader"); trpr.append(hdr)
        for j, value in enumerate(values):
            cell = row.cells[j]
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.space_after = Pt(1); pf.space_before = Pt(1); pf.line_spacing = 1.0
            pf.keep_with_next = i < len(rows)
            p.alignment = {"left": WD_ALIGN_PARAGRAPH.LEFT, "right": WD_ALIGN_PARAGRAPH.RIGHT,
                           "center": WD_ALIGN_PARAGRAPH.CENTER}[align[j]]
            add_runs(p, str(value), size)
            if i == 0 or i - 1 in bold_rows:
                for r in p.runs:
                    r.bold = True
            if i == 0:
                border(cell._tc.get_or_add_tcPr(), ["bottom"], size=6)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 0.8
    return t


def reference(number, text):
    p = para(f"[{number}] {text}")
    pf = p.paragraph_format
    pf.left_indent = Cm(0.75); pf.first_line_indent = Cm(-0.75); pf.space_after = Pt(1.8)
    return p


# ---------------------------------------------------------------- 1. Introduction
h1("1. Introduction")
para("New York City's yellow taxis record millions of trips every month, each with pickup and drop-off "
     "times, taxi zones, distance, fare, payment type and passenger count [1]. These public records are a good "
     "test bed for data mining. They are large enough that naive counting is slow. They contain both real travel "
     "regularities and recording artefacts, and anyone can check the numbers. This project asks three questions. "
     "**(Q1)** Which combinations of trip attributes, such as origin borough, time of day and destination borough, "
     "occur together more often than their individual frequencies suggest? **(Q2)** Can the number of pickups in each "
     "taxi zone in the next hour be forecast more accurately than with simple seasonal baselines? **(Q3)** Do the "
     "patterns found in one month still hold in the following months?")
para("We built *UrbanPulse*, a reproducible pipeline over the January–March 2025 yellow-taxi records. Our "
     "contributions are: (i) a cleaning stage that attaches 13 Boolean quality flags to each record instead of "
     "deleting rows, with 7 of them defining the default clean view; (ii) a weighted-basket encoding that "
     "compresses 3.45 million January trips into 14,074 distinct baskets with exact counts, mined by our own "
     "weighted Apriori and FP-Growth implementations, which must return identical results; (iii) rule "
     "evaluation that keeps the full 2×2 contingency counts, reports lift together with the Kulczynski measure "
     "(Kulc) and the imbalance ratio (IR), and recounts highlighted rules from the trip records; (iv) a "
     "next-hour forecasting model with strictly past features and a time-ordered split, compared with "
     "previous-day and previous-week baselines; and (v) a forward validation in which the January rules and a "
     "January case study are frozen and then recounted in February and March. An offline rebuild from the raw "
     "trips reproduced all eight files in the frozen-rule and validation results. Forecast scores can vary "
     "slightly between machines.")

# ---------------------------------------------------------------- 2. Related work
h1("2. Related Work")
para("**Frequent patterns and interestingness.** Apriori [2] prunes candidate itemsets level by level using the "
     "downward closure of support. FP-Growth [3] compresses transactions into a prefix tree and mines it without "
     "generating candidates. Lift, originally called interest, measures departure from independence [4]. Tan et al. [5] "
     "showed that interestingness measures can rank the same patterns very differently. Wu et al. [6] argued for "
     "null-invariant measures such as Kulc, used together with IR to expose skewed relationships; both are covered "
     "in standard texts [7]. We implement both algorithms for weighted transactions and use their agreement as a "
     "correctness check rather than only as a speed comparison. We report several measures side by side because "
     "lift depends strongly on the base rate of the consequent (Section 5.3).")
para("**Validating discovered patterns.** Webb [8] found that many patterns discovered by exploratory search do not "
     "survive testing on held-out data, and proposed discovering patterns on one part of the data and assessing them "
     "on a separate holdout. Gama et al. [9] survey concept drift, where relationships between variables change over "
     "time. Our forward validation applies the holdout idea along time: rules are discovered in January only and "
     "assessed on later months, which exposes both sampling noise and drift. We report retention rates descriptively "
     "and do not run significance tests.")
para("**Taxi trips and demand forecasting.** Ferreira et al. [10] built visual queries for exploring NYC taxi trips "
     "in space and time, and Castro et al. [11] survey what taxi traces reveal about urban mobility. For short-term "
     "demand, Moreira-Matias et al. [12] combined time-series predictors over streaming taxi data, while Ke et al. [13] "
     "and Zhang et al. [14] used deep spatio-temporal networks with external inputs such as weather. Our forecasting "
     "component is deliberately simpler: gradient-boosted trees [15, 16] with lagged and calendar features and no "
     "external data. Following Hyndman and Koehler [17], we compare against naive seasonal baselines and use MAE, RMSE "
     "and WAPE rather than MAPE, which is undefined when the actual count is zero, as it often is for a zone-hour.")

# ---------------------------------------------------------------- 3. Problem formulation
h1("3. Problem Formulation")
para("**Transactions.** Let *T* be the cleaned trips of one month and *N* = |*T*|. Each trip is encoded as a "
     "transaction of exactly eight items, one per categorical field in Table 2 (for example, *pickup borough = "
     "Brooklyn* or *time slot = 20:00–23:59*). Trips with identical items are merged into one basket whose weight is "
     "the number of trips.")
para("**Association rules.** For disjoint itemsets *A* and *B*, *n*(*A*) is the number of trips containing *A* and "
     "*n*(*AB*) the number containing both. Support = *n*(*AB*)/*N*, confidence = *n*(*AB*)/*n*(*A*), "
     "lift = confidence/*P*(*B*) with *P*(*B*) = *n*(*B*)/*N*, Kulc = ½[*n*(*AB*)/*n*(*A*) + *n*(*AB*)/*n*(*B*)] and "
     "IR = |*n*(*A*) − *n*(*B*)| / [*n*(*A*) + *n*(*B*) − *n*(*AB*)]. The mining task is to find all itemsets with "
     "support ≥ 1% and at most three items, then list every rule direction inside them. The default view keeps "
     "directions with confidence ≥ 0.35 and lift ≥ 1.05. Rules describe co-occurrence only, not causation.")
para("**Forecasting.** Let *y*(*z*, *h*) be the number of recorded pickups in taxi zone *z* during hour *h* (TLC "
     "local time). Using information up to hour *h* − 1 only, predict *y*(*z*, *h*). Inputs are features computed from "
     "past counts, the calendar and the zone's borough; the output is a non-negative count. The target is recorded "
     "trips, not total demand, because unserved requests are not observed.")
para("**Forward validation.** Fix the set *R* of rules discovered in January and the thresholds above. For each later "
     "month, recompute every rule in *R* from all of that month's transactions, including rules that fall below the "
     "mining floor, and report the share of *R* that still meets the thresholds (retention). The same protocol is "
     "applied to one route case study selected using January data only.")

# ---------------------------------------------------------------- 4. Methodology
h1("4. Methodology")
para("**Pipeline.** Figure 1 summarises the workflow. Data are stored as Parquet and queried with DuckDB [18]. For "
     "each month the pipeline records the URL, size and SHA-256 hash of every downloaded file and writes derived results "
     "to a new run directory. A run becomes the active one only after all of its checks pass.")
figure(FIG_REPORT / "fig_workflow.png", 15.5,
       "Figure 1. UrbanPulse workflow. Top: rule mining on weighted baskets. Bottom: next-hour forecasting on the "
       "zone × hour grid, and forward validation of the frozen January rules.")
para("**Quality flags and cleaning.** Each record receives 13 Boolean flags instead of being deleted (Appendix "
     "Table A1). Seven flags define the default clean view: missing timestamps, non-positive duration, pickup outside "
     "the target month, missing or negative distance, missing amount, and unknown pickup or drop-off zone. The other "
     "six (zero distance, negative amount, total above $300, duration above 4 h, speed above 100 mph and missing "
     "passenger count) are kept for inspection but not excluded, because they can be genuine short trips, refunds or "
     "long airport runs. In January the default rules exclude 29,827 of 3,475,226 records (0.86%); one record can "
     "carry several flags.")
para("**Encoding and weighted mining.** Distance, total amount and passenger count are binned as in Table 2. "
     "Missing passenger counts have their own item. The frozen payment encoding pools code 0 (Flex Fare) with "
     "other unlisted or missing values. For interpretation we return to the original field. In January, "
     "3,445,399 trips reduce to 14,074 weighted baskets (245× fewer). Apriori and FP-Growth must return "
     "identical itemsets and counts on these baskets. For each rule direction we store the four counts: trips "
     "with both itemsets, with the first alone, with the second alone and with neither. Display thresholds can "
     "be changed at query time. Discovering itemsets below the original 1% support floor requires another "
     "mining run.")
para("**Evidence tracing.** For any selected rule, the application recounts *n*(*A*), *n*(*B*), *n*(*AB*) and *N* "
     "from the trip-level table with separate SQL, compares them with the stored counts and shows example trips. The "
     "four poster rules and the case-study counts are also recounted from the raw TLC fields with independent SQL.")
para("**Forecasting.** Pickups are aggregated into a complete zone × hour grid over the 263 usable zones, with "
     "missing hours filled as zero. The 25 features are: lags of 1, 2, 3, 24, 48 and 168 hours; rolling means and "
     "standard deviations over 3, 24 and 168 hours; the zone's past mean and same-hour past mean; sine and cosine "
     "encodings of hour and weekday; a weekend flag; and one-hot borough. Every window ends at hour *h* − 1. The model "
     "is scikit-learn's HistGradientBoostingRegressor [16] with Poisson loss, which suits non-negative counts. The "
     "baselines predict *y*(*z*, *h* − 24) (previous day) and *y*(*z*, *h* − 168) (previous week).")
para("**Forward validation.** A protocol file fixes the discovery month, thresholds, rule cohorts and "
     "route-selection rule, and a lock file stores the January rule list and its hash. Validation recounts "
     "each frozen rule from the month's complete transactions rather than from that month's own mined rules, "
     "so rules below the mining floor are still counted. A replay script copies only the raw files and source "
     "code into a fresh directory, rebuilds all three months offline, and checks the eight frozen-rule and "
     "validation files byte for byte.")

# ---------------------------------------------------------------- 5. Experiments
h1("5. Experiments")
h2("5.1 Dataset")
para("We use the NYC TLC Yellow Taxi Trip Records for January, February and March 2025, with the Taxi Zone Lookup "
     "table and zone shapefile [1]. Each record has pickup and drop-off timestamps, pickup and drop-off taxi-zone IDs "
     "(265 IDs mapped to boroughs), trip distance, fare and total amount, payment type and passenger count. Table 1 "
     "summarises the three months. January is the discovery month for all main results. February and March are used "
     "for forward validation and to repeat the forecasting experiment.")
table(["Month", "Raw records", "Excluded", "Clean trips (kept)", "Weighted baskets", "Frequent itemsets",
       "Rule directions", "Default view"],
      [["Jan 2025", "3,475,226", "29,827", "3,445,399 (99.14%)", "14,074", "1,068", "5,182", "887"],
       ["Feb 2025", "3,577,543", "29,658", "3,547,885 (99.17%)", "13,678", "1,090", "5,286", "1,024"],
       ["Mar 2025", "4,145,257", "50,047", "4,095,210 (98.79%)", "15,095", "1,147",
        "5,580", "1,131"]],
      [1.8, 1.9, 1.8, 3.1, 1.8, 1.8, 1.9, 1.6],
      "Table 1. Records per month and mining output of each month's own run (support ≥ 1%, at most 3 items).",
      size=9)
table(["Field", "Items"],
      [["Day type", "weekday; weekend"],
       ["Time slot", "00–05; 06–09; 10–15; 16–19; 20–23 (pickup hour)"],
       ["Pickup borough", "Manhattan; Queens; Brooklyn; Bronx; Staten Island; EWR"],
       ["Drop-off borough", "same as pickup borough"],
       ["Distance", "zero; < 2 mi; 2–5 mi; 5–15 mi; ≥ 15 mi"],
       ["Total amount", "negative; < $15; $15–30; $30–75; ≥ $75"],
       ["Payment type", "credit card, cash, no charge, dispute, unknown, voided, other/missing (includes Flex Fare)"],
       ["Passengers", "missing; 0; 1; 2; 3 or more"]],
      [3.2, 12.0], "Table 2. The eight categorical fields of a trip transaction (one item per field).",
      align=["left", "left"])
para("Figure 2 shows where and when trips happen. In January, 89.3% of pickups are in Manhattan and 85.1% of trips "
     "both start and end there. The two airports account for 6.6% of pickups (JFK 4.06%, LaGuardia 2.56%). Weekday "
     "pickups peak at 18:00 with about 9,100 trips per weekday. Around midnight, weekend activity is up to 3.4 times "
     "the weekday level.")
figure_pair(FIG_POSTER / "00_pickup_map.png", FIG_POSTER / "01_daily_rhythm.png", (7.6, 7.6),
            "Figure 2. January 2025. (a) Share of pickups by taxi zone. (b) Mean trips per calendar day by pickup "
            "hour for 23 weekdays and 8 weekend days.")

h2("5.2 Experimental Setup")
para("**Mining.** Minimum support 1%, at most three items per itemset; default view confidence ≥ 0.35 and "
     "lift ≥ 1.05. The thresholds are the same in every month. Run times are from a single build on one machine and are "
     "indicative only.")
para("**Forecasting.** In each month, the first seven days only fill the 168-hour lag window. In January, training "
     "covers 8–21 January (88,368 zone-hours), validation 22–26 January (31,560) and testing 27–31 January (31,560 = "
     "263 zones × 120 hours). February (training 8–19, validation 20–23, test 24–28) and March (8–21, 22–26, 27–31) "
     "follow the same procedure. Three hyper-parameter settings are compared on validation (Appendix Table A2). The "
     "best is refit on training plus validation and evaluated once on the five test days. Evaluation is rolling one-step: "
     "the model stays fixed, while observed counts up to *h* − 1 update its lag features. Metrics are MAE, RMSE and "
     "WAPE = Σ|*y* − *ŷ*| / Σ*y* over all test zone-hours.")
para("**Forward validation.** We follow four cohorts of January directions: all 5,182 directions (support ≥ 1%); "
     "the 887 default-view directions; 6 spatio-temporal directions (a single pickup-borough, day-type or time-slot "
     "item implying a single drop-off-borough item, support ≥ 1%, lift ≥ 1.05); and the 4 poster rules, the top four "
     "of those by lift. A frozen direction is retained in a month if it passes its cohort's thresholds there. Some "
     "February results (the poster rules and the case study) were seen before the protocol was frozen. March was "
     "added before any of its results were inspected, so March is the cleaner test.")
para("**Case study.** Among January Queens pickups from 16:00 to 19:59, the most frequent pair of distinct zones is "
     "JFK Airport (zone 132) → Times Sq/Theatre District (zone 230). This route and time window are recounted in every "
     "month under two denominators: all trips in the city (city support) and all Queens pickups from 16:00 to 19:59 "
     "(stratum support).")
para("**Integrity checks.** The project has 69 automated tests covering the algorithms, pipeline and "
     "application. The offline replay compares eight frozen-rule and validation files byte for byte. "
     "Independent SQL queries on the raw TLC fields recount four poster rules and two case-study denominators "
     "per month (18 checks), plus six retrospective routes per month (18 route-months).")

h2("5.3 Results and Analysis")
para("**Mining correctness and cost.** Apriori and FP-Growth returned identical itemsets and counts in all "
     "three months (1,068, 1,090 and 1,147 itemsets). On the 14,074 weighted January baskets, one recorded run "
     "took 0.59 s for Apriori and 0.27 s for FP-Growth. These timings cover the mining step only. We did not "
     "benchmark either algorithm on uncompressed trips.")
para("**Rules.** Table 3 lists the four spatio-temporal rules highlighted on the poster and two rules that reflect "
     "how trips are recorded rather than how people travel. Figure 3 compares each poster rule's confidence with the "
     "base rate of its consequent. The strongest spatial pattern is locality: 58.8% of Brooklyn pickups end in "
     "Brooklyn, although Brooklyn receives only 4.1% of all drop-offs (lift 14.4). Queens → Queens has a lower "
     "confidence (28.6%) but a higher reverse confidence: 50.6% of Queens drop-offs start in Queens. Kulc (0.40) "
     "reflects both directions, which lift alone does not. The evening rule (20:00–23:59 → Brooklyn) passes the lift "
     "threshold (1.32) but has confidence 5.4%, Kulc 0.16 and IR 0.70. Evening trips are only slightly more likely to "
     "end in Brooklyn, and the relationship is highly imbalanced. It meets the poster thresholds but would fail the "
     "default confidence filter.")
table(["Rule A ⇒ B", "n(AB)", "Support", "Conf.", "P(B)", "Lift", "Kulc", "IR"],
      [["Pickup Brooklyn ⇒ Drop-off Brooklyn", "38,754", "1.12%", "58.8%", "4.09%", "14.38", "0.43", "0.45"],
       ["Pickup Queens ⇒ Drop-off Queens", "82,167", "2.38%", "28.6%", "4.72%", "6.07", "0.40", "0.34"],
       ["Pickup Queens ⇒ Drop-off Brooklyn", "43,892", "1.27%", "15.3%", "4.09%", "3.74", "0.23", "0.38"],
       ["Time 20:00–23:59 ⇒ Drop-off Brooklyn", "38,360", "1.11%", "5.4%", "4.09%", "1.32", "0.16", "0.70"],
       ["Amount negative ⇒ Payment dispute", "36,969", "1.07%", "59.3%", "2.19%", "27.07", "0.54", "0.13"],
       ["Pickup Brooklyn ⇒ Passengers missing", "39,396", "1.14%", "59.7%", "15.65%", "3.82", "0.34", "0.84"]],
      [6.4, 1.5, 1.5, 1.3, 1.4, 1.2, 1.1, 1.1],
      "Table 3. Selected January rules (N = 3,445,399). The first four are the poster rules; the last two describe "
      "recording practice.", size=9)
figure(FIG_POSTER / "03_rule_evidence.png", 11.0,
       "Figure 3. Poster rules: confidence P(drop-off | condition) against the drop-off borough's share of all trips, "
       "with lift on the right (January 2025).")
para("Some high-lift rules concern how fares and passengers are recorded. Negative amounts co-occur with "
     "disputed payments (lift 27.1, Kulc 0.54). In January, 39,396 Brooklyn pickups (59.7%) lack a passenger "
     "count. All 39,396 have payment code 0, which TLC defines as a Flex Fare trip [19]. Across all cleaned "
     "trips, the records with missing passenger counts exactly match the Flex Fare records in each month: "
     "539,187 in January, 806,034 in February and 915,182 in March. The fields identify the same trips here. "
     "The data do not establish why the passenger counts were omitted.")
para("**Forecasting.** Table 4 shows that in January boosting reduces test WAPE from 23.0% for the previous-week "
     "baseline to 18.2%, a 21.0% relative reduction. It also has the lowest MAE (3.39 against 4.30) and RMSE (11.28 "
     "against 14.20). The previous-day baseline is worst (29.6%) because it carries weekday–weekend differences into "
     "the next day, while the previous-week baseline already captures the weekly cycle. Repeating the same within-month "
     "protocol on February and March gives the same ordering: boosting WAPE is 16.2% and 18.3% against 22.6% and 24.0% "
     "for the previous-week baseline, a relative reduction of 28.5% and 23.9%. These are three separate within-month "
     "experiments. No model was trained on one month and tested on another, so they show that the method's advantage "
     "repeats, not that a fitted model transfers across months.")
table(["Month", "Model", "MAE", "RMSE", "WAPE"],
      [["January", "Previous day (lag 24 h)", "5.52", "22.47", "29.6%"],
       ["", "Previous week (lag 168 h)", "4.30", "14.20", "23.0%"],
       ["", "**Poisson boosting**", "**3.39**", "**11.28**", "**18.2%**"],
       ["February", "Previous day (lag 24 h)", "5.86", "22.42", "29.3%"],
       ["", "Previous week (lag 168 h)", "4.52", "13.93", "22.6%"],
       ["", "**Poisson boosting**", "**3.23**", "**9.70**", "**16.2%**"],
       ["March", "Previous day (lag 24 h)", "8.35", "29.03", "38.4%"],
       ["", "Previous week (lag 168 h)", "5.22", "15.31", "24.0%"],
       ["", "**Poisson boosting**", "**3.97**", "**11.64**", "**18.3%**"]],
      [2.4, 5.0, 2.0, 2.0, 2.0],
      "Table 4. Next-hour pickups per zone on each month's five test days (31,560 zone-hours each). Lower is better.",
      align=["left", "left", "right", "right", "right"])
para("**Forward validation.** Of the 887 January default-view directions, 827 pass in February, 829 in March "
     "and 811 (91.4%) in both (Figure 4). Each of the other 76 falls below a single type of threshold in at "
     "least one month: confidence for 31, lift for 25 and support for 20. For example, the rule linking Queens "
     "pickups to one passenger and a 5–15 mi trip retains lift above 4, but confidence falls from 36.1% to "
     "34.3% and 33.1%, below the 35% cutoff. All six spatial or time-based directions, including the four "
     "poster rules, pass in both months. Of all 5,182 directions, 96.3% and 97.8% still meet the support floor "
     "alone. Even retained rules drift: Brooklyn-to-Brooklyn confidence rises from 58.8% to 62.0%, but lift "
     "falls from 14.4 to 11.6 as Brooklyn’s share of all drop-offs grows from 4.09% to 5.33%.")
figure(FIG_REPORT / "fig_cross_month.png", 15.5,
       "Figure 4. Forward validation. (a) Share of each frozen January cohort that still passes its thresholds in "
       "February and March. (b) Lift of the four poster rules by month.")
para("**Case study.** JFK → Times Sq/Theatre District between 16:00 and 19:59 accounts for 1,735 January trips "
     "(Table 5). Its city support is 0.05%, far below the 1% floor, so it can never appear in city-wide mining; within "
     "Queens pickups from 16:00 to 19:59 its support is 2.40%. The denominator changes the answer. For the question "
     "“where do afternoon travellers leaving JFK go?” the right denominator is JFK pickups in that window "
     "(38,725 trips), which gives 4.48%. Within the stratum the lift is only 1.03 in January and 1.25 and 1.20 later, "
     "so the route's share is stable (2.4–2.6%) but its association with JFK pickups is weak. A retrospective "
     "extension selected every January route with stratum support ≥ 1% and city support < 1%, giving six routes (five "
     "from JFK, one from LaGuardia); five pass in both later months. The exception, JFK → Midtown Center, has 751, 678 "
     "and 884 trips, but its stratum share falls from 1.04% to 0.96% and 0.95%, below the threshold. This extension was "
     "designed after seeing all three months, so it is descriptive rather than a confirmatory test.")
table(["Month", "Route trips", "City N", "City support", "Stratum N", "Stratum support", "Stratum lift"],
      [["January", "1,735", "3,445,399", "0.050%", "72,259", "2.40%", "1.03"],
       ["February", "1,819", "3,547,885", "0.051%", "70,950", "2.56%", "1.25"],
       ["March", "2,345", "4,095,210", "0.057%", "93,404", "2.51%", "1.20"]],
      [2.2, 2.0, 2.4, 2.2, 2.2, 2.5, 2.2],
      "Table 5. JFK Airport → Times Sq/Theatre District, pickups 16:00–19:59, under two denominators.", size=9.5)
para("**Reproducibility.** An offline rebuild from raw TLC files reproduced all eight frozen-rule and "
     "validation files byte for byte. All 18 headline recounts, 18 route-month recounts and 69 automated tests "
     "passed. Forecast scores are compared numerically across runs.")

# ---------------------------------------------------------------- 6. Conclusion
h1("6. Conclusion and Limitations")
para("**Findings.** (1) Weighted baskets preserve exact trip counts, and comparing Apriori with FP-Growth "
     "checks both implementations. (2) Brooklyn and Queens pickups are more likely to end in their own borough "
     "than the citywide drop-off shares suggest. Other high-lift rules describe recording patterns, including "
     "negative amounts with disputes and the overlap between Flex Fare and missing passenger counts. The two "
     "directional confidences, Kulc and IR help distinguish reciprocal associations from imbalanced ones. The "
     "JFK–Times Square route accounts for only 0.05% of all January trips but 2.40% of Queens pickups from "
     "16:00 to 19:59. Its within-stratum lift is only 1.03. (3) Boosting reduces next-hour WAPE by 21–29% "
     "relative to the previous-week baseline in three separate within-month tests. (4) Of 887 frozen January "
     "directions, 811 pass in both later months. Changes in the underlying drop-off shares can still shift a "
     "retained rule’s lift.")
para("**Limitations.** The study covers three consecutive months of yellow taxis. Borough-level rules with a "
     "1% support floor omit many zone-level routes. We report retention descriptively, without significance "
     "tests or adjustment for multiple comparisons. Some February results were seen before the protocol was "
     "fixed. Forecasts predict recorded trips, use no weather or event data and were evaluated within each "
     "month. The grid uses local clock labels: it gives all 263 zones a zero at 02:00 on 9 March, when clocks "
     "skipped that hour. This artificial hour can enter the lag and rolling features.")
para("**Possible improvements.** Zone-level and time-stratified mining with lower floors; holdout significance "
     "tests for rules [8]; training forecasts on one month and testing on the next; residual-based anomaly detection "
     "on the zone × hour grid; and external covariates such as weather and events.")

# ---------------------------------------------------------------- 7. Disclosures
h1("7. Disclosures")
h2("External Collaborators")
para("None.")
h2("AIGC Use")
para("Yixuan Liu developed the report outline and drafted the poster with help from Claude (Anthropic). The "
     "group also used Claude Code to review validation scripts, check outputs, prepare figures and work on "
     "text for the report and project web page. Zizhou Huang used Codex (OpenAI) for the supplementary "
     "cross-month study and for this review of the data, code and report, including corrections to the figure "
     "exporter and the interpretation of payment codes. Zhike Tang contributed to the experiments, wrote project code, and "
     "drafted and refined the presentation script.")

# ---------------------------------------------------------------- References
h1("References")
refs = [
    "NYC Taxi & Limousine Commission. TLC Trip Record Data: Yellow Taxi Trip Records (January–March 2025), Taxi Zone "
    "Lookup Table and Taxi Zone Shapefile. https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page",
    "R. Agrawal and R. Srikant. Fast algorithms for mining association rules. In *Proc. 20th Int. Conf. on Very Large "
    "Data Bases (VLDB)*, pp. 487–499, 1994.",
    "J. Han, J. Pei and Y. Yin. Mining frequent patterns without candidate generation. In *Proc. ACM SIGMOD Int. Conf. "
    "on Management of Data*, pp. 1–12, 2000.",
    "S. Brin, R. Motwani, J. D. Ullman and S. Tsur. Dynamic itemset counting and implication rules for market basket "
    "data. In *Proc. ACM SIGMOD Int. Conf. on Management of Data*, pp. 255–264, 1997.",
    "P.-N. Tan, V. Kumar and J. Srivastava. Selecting the right interestingness measure for association patterns. In "
    "*Proc. 8th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data Mining*, pp. 32–41, 2002.",
    "T. Wu, Y. Chen and J. Han. Re-examination of interestingness measures in pattern mining: a unified framework. "
    "*Data Mining and Knowledge Discovery*, 21(3):371–397, 2010.",
    "J. Han, M. Kamber and J. Pei. *Data Mining: Concepts and Techniques*, 3rd ed. Morgan Kaufmann, 2011.",
    "G. I. Webb. Discovering significant patterns. *Machine Learning*, 68(1):1–33, 2007.",
    "J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy and A. Bouchachia. A survey on concept drift adaptation. *ACM "
    "Computing Surveys*, 46(4):44, 2014.",
    "N. Ferreira, J. Poco, H. T. Vo, J. Freire and C. T. Silva. Visual exploration of big spatio-temporal urban data: "
    "a study of New York City taxi trips. *IEEE Trans. Visualization and Computer Graphics*, 19(12):2149–2158, 2013.",
    "P. S. Castro, D. Zhang, C. Chen, S. Li and G. Pan. From taxi GPS traces to social and community dynamics: a "
    "survey. *ACM Computing Surveys*, 46(2):17, 2013.",
    "L. Moreira-Matias, J. Gama, M. Ferreira, J. Mendes-Moreira and L. Damas. Predicting taxi–passenger demand using "
    "streaming data. *IEEE Trans. Intelligent Transportation Systems*, 14(3):1393–1402, 2013.",
    "J. Ke, H. Zheng, H. Yang and X. Chen. Short-term forecasting of passenger demand under on-demand ride services: a "
    "spatio-temporal deep learning approach. *Transportation Research Part C*, 85:591–608, 2017.",
    "J. Zhang, Y. Zheng and D. Qi. Deep spatio-temporal residual networks for citywide crowd flows prediction. In "
    "*Proc. 31st AAAI Conf. on Artificial Intelligence*, pp. 1655–1661, 2017.",
    "J. H. Friedman. Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, "
    "29(5):1189–1232, 2001.",
    "F. Pedregosa et al. Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, "
    "12:2825–2830, 2011.",
    "R. J. Hyndman and A. B. Koehler. Another look at measures of forecast accuracy. *International Journal of "
    "Forecasting*, 22(4):679–688, 2006.",
    "M. Raasveldt and H. Mühleisen. DuckDB: an embeddable analytical database. In *Proc. ACM SIGMOD Int. Conf. on "
    "Management of Data*, pp. 1981–1984, 2019.",
]
for i, text in enumerate(refs, 1):
    reference(i, text)

source = reference(19, "NYC Taxi & Limousine Commission. Data Dictionary – Yellow Taxi Trip Records "
                       "(payment_type). ")
link = OxmlElement("w:hyperlink")
link.set(qn("r:id"), source.part.relate_to(
    "https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf",
    "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True))
link_run = source.add_run("TLC Yellow Taxi data dictionary (PDF)")
link_run.underline = True
link.append(link_run._r)
source._p.append(link)

# ---------------------------------------------------------------- Appendix
h1("Appendix").paragraph_format.page_break_before = True
table(["Flag", "Condition", "Records", "Share", "Excluded"],
      [["missing_time", "timestamp missing or unparsable", "0", "0.000%", "yes"],
       ["invalid_duration", "drop-off not after pickup", "2,051", "0.059%", "yes"],
       ["outside_month", "pickup outside January 2025", "22", "0.001%", "yes"],
       ["invalid_distance", "distance missing, non-finite or negative", "0", "0.000%", "yes"],
       ["missing_amount", "fare or total missing or non-finite", "0", "0.000%", "yes"],
       ["unknown_pickup", "pickup zone unknown or N/A", "9,521", "0.274%", "yes"],
       ["unknown_dropoff", "drop-off zone unknown or N/A", "24,062", "0.692%", "yes"],
       ["zero_distance", "distance = 0", "90,893", "2.615%", "no"],
       ["negative_amount", "negative fare or total", "144,439", "4.156%", "no"],
       ["high_amount", "total above $300", "558", "0.016%", "no"],
       ["long_duration", "duration above 240 min", "1,278", "0.037%", "no"],
       ["high_speed", "average speed above 100 mph", "899", "0.026%", "no"],
       ["missing_passengers", "passenger count missing", "540,149", "15.543%", "no"]],
      [3.4, 6.2, 2.0, 1.8, 1.8],
      "Table A1. Quality flags on the 3,475,226 raw January records. Only the first seven define the default clean "
      "view; a record can carry several flags.", size=9, align=["left", "left", "right", "right", "center"])
table(["Learning rate", "Max leaf nodes", "L2 regularisation", "Validation MAE", "Validation WAPE"],
      [["0.08", "15", "1.0", "3.82", "19.16%"],
       ["**0.05**", "**31**", "**1.0**", "**3.75**", "**18.83%**"],
       ["0.08", "31", "10.0", "3.79", "19.00%"]],
      [2.8, 2.8, 3.0, 3.0, 3.0],
      "Table A2. January hyper-parameter candidates on the validation days (22–26 January). The selected setting "
      "(bold) was also selected in February and March.", align=["center"] * 5)
para("**Reproduction.** The README in the submission lists the exact commands. In short: install the locked "
     "requirements with Python 3.12, run `python -m urbanpulse prepare --month YYYY-MM` for 2025-01, 2025-02 and "
     "2025-03, then `python -m poster_study freeze`, `python -m poster_study validate` and "
     "`python -m poster_study.verify`. Without downloading any data, `python -m poster_study.check` checks the "
     "packaged results.")

doc.core_properties.title = "Spatiotemporal Association Patterns in NYC Taxi Trips"
doc.core_properties.author = "Group 24"
doc.save(OUT)
print("saved", OUT)
