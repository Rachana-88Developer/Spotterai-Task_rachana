from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "Rachana_Hinge_Freight_Rate_ML_Report.pdf"
NAVY = colors.HexColor("#173B4A")
TEAL = colors.HexColor("#176B73")
ORANGE = colors.HexColor("#C76C3D")
INK = colors.HexColor("#26343A")
MUTED = colors.HexColor("#65747A")
PALE = colors.HexColor("#EEF3F3")
LINE = colors.HexColor("#D8E0E2")
WHITE = colors.white


def load_evidence() -> dict:
    training = pd.read_csv(ROOT / "train-test.csv", parse_dates=["date"])
    validation = pd.read_csv(ROOT / "validation.csv")
    predictions = pd.read_csv(ROOT / "validation_predictions.csv")
    comparison = pd.read_csv(ROOT / "phase5_results" / "october_model_comparison.csv")
    slices = pd.read_csv(ROOT / "phase5_results" / "october_error_slices.csv")
    drift = pd.read_csv(ROOT / "phase5_results" / "september_october_drift.csv")
    largest_errors = pd.read_csv(ROOT / "phase5_results" / "october_largest_errors.csv")
    pso = json.loads((ROOT / "phase4_results" / "pso_best_parameters.json").read_text(encoding="utf-8"))
    integrity = json.loads((ROOT / "submission_integrity.json").read_text(encoding="utf-8"))
    validation_features = set(zip(training["pickup"].astype(str), training["delivery"].astype(str)))
    final_lanes = list(zip(validation["pickup"].astype(str), validation["delivery"].astype(str)))
    unseen_final_lanes = sum(lane not in validation_features for lane in final_lanes)
    exact_route = training.loc[
        training["pickup"].eq("Lexington") & training["delivery"].eq("Fort Wayne")
    ].copy()
    exact_route["rate_per_mile"] = exact_route["posted_rate"] / exact_route["distance"]
    comparable = training.loc[
        training["equipment"].eq("Dry Van")
        & training["distance"].between(324, 396)
        & training["weight"].between(28_800, 35_200)
    ].copy()
    comparable["rate_per_mile"] = comparable["posted_rate"] / comparable["distance"]
    return {
        "training": training,
        "validation": validation,
        "predictions": predictions,
        "comparison": comparison,
        "slices": slices,
        "drift": drift,
        "largest_errors": largest_errors,
        "pso": pso,
        "integrity": integrity,
        "unseen_final_lanes": unseen_final_lanes,
        "exact_route": exact_route,
        "comparable": comparable,
    }


def styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "eyebrow": ParagraphStyle(
            "Eyebrow", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8,
            leading=10, textColor=TEAL, spaceAfter=8, uppercase=True,
        ),
        "title": ParagraphStyle(
            "ReportTitle", parent=base["Title"], fontName="Helvetica-Bold", fontSize=25,
            leading=29, textColor=NAVY, alignment=TA_LEFT, spaceAfter=8,
        ),
        "subtitle": ParagraphStyle(
            "Subtitle", parent=base["Normal"], fontName="Helvetica", fontSize=11,
            leading=15, textColor=MUTED, spaceAfter=14,
        ),
        "h1": ParagraphStyle(
            "Section", parent=base["Heading1"], fontName="Helvetica-Bold", fontSize=17,
            leading=21, textColor=NAVY, spaceAfter=9,
        ),
        "h2": ParagraphStyle(
            "Subsection", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=10.5,
            leading=13, textColor=TEAL, spaceBefore=5, spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body", parent=base["BodyText"], fontName="Helvetica", fontSize=9.1,
            leading=13, textColor=INK, spaceAfter=6,
        ),
        "small": ParagraphStyle(
            "Small", parent=base["BodyText"], fontName="Helvetica", fontSize=7.8,
            leading=10.2, textColor=INK, spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "Caption", parent=base["Normal"], fontName="Helvetica-Oblique", fontSize=7.5,
            leading=9.5, textColor=MUTED, alignment=TA_LEFT, spaceBefore=3, spaceAfter=6,
        ),
        "metric": ParagraphStyle(
            "Metric", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=17,
            leading=20, textColor=NAVY, alignment=TA_CENTER,
        ),
        "metric_label": ParagraphStyle(
            "MetricLabel", parent=base["Normal"], fontName="Helvetica", fontSize=7.5,
            leading=9, textColor=MUTED, alignment=TA_CENTER,
        ),
        "callout": ParagraphStyle(
            "Callout", parent=base["BodyText"], fontName="Helvetica-Bold", fontSize=9.3,
            leading=13, textColor=NAVY, spaceAfter=1,
        ),
    }


def para(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text, style)


def make_table(rows: list[list], widths: list[float], header: bool = True, font_size: float = 7.8) -> Table:
    table = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
    ]
    if header:
        commands.extend([
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ])
        if len(rows) > 1:
            commands.append(("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]))
    table.setStyle(TableStyle(commands))
    return table


def callout(text: str, width: float, st: dict[str, ParagraphStyle]) -> Table:
    table = Table([[para(text, st["callout"])]], colWidths=[width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("LINEBEFORE", (0, 0), (0, -1), 3, TEAL),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return table


def section(title: str, st: dict[str, ParagraphStyle]) -> list:
    return [para(title, st["h1"]), Table([[""]], colWidths=[7.15 * inch], rowHeights=[2], style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), TEAL)])), Spacer(1, 8)]


def page_chrome(canvas, doc) -> None:
    canvas.saveState()
    width, height = letter
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.55)
    canvas.line(doc.leftMargin, height - 34, width - doc.rightMargin, height - 34)
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(TEAL)
    canvas.drawString(doc.leftMargin, height - 26, "SPOTTER AI  |  MACHINE LEARNING ENGINEER ASSESSMENT")
    canvas.line(doc.leftMargin, 31, width - doc.rightMargin, 31)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(doc.leftMargin, 19, "Rachana Hinge  |  Freight Rate Prediction")
    canvas.drawRightString(width - doc.rightMargin, 19, f"Page {doc.page} of 6")
    canvas.restoreState()


def build_report(evidence: dict) -> None:
    st = styles()
    page_width = letter[0] - 0.9 * inch - 0.9 * inch
    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=letter, rightMargin=0.9 * inch, leftMargin=0.9 * inch,
        topMargin=0.62 * inch, bottomMargin=0.58 * inch,
        title="Freight Rate Prediction Using PSO-Optimized LightGBM",
        author="Rachana Hinge",
        subject="Spotter AI Machine Learning Engineer Assessment",
    )
    story: list = []
    comparison = evidence["comparison"].set_index("model")
    pso = evidence["pso"]
    training = evidence["training"]
    validation = evidence["validation"]
    predictions = evidence["predictions"]
    exact = evidence["exact_route"]
    comparable = evidence["comparable"]
    slices = evidence["slices"]
    drift = evidence["drift"]
    holdout_pso = slices.loc[slices["model"].eq("pso_lightgbm")]
    pso_errors = evidence["largest_errors"].loc[evidence["largest_errors"]["model"].eq("pso_lightgbm")]
    largest = pso_errors.sort_values("absolute_error", ascending=False).iloc[0]
    predicted_summary = predictions["predicted_rate"].describe(percentiles=[.01, .05, .5, .95, .99])
    target_summary = training["posted_rate"].describe(percentiles=[.01, .05, .5, .95, .99])
    validation_lane_set = set(zip(training["pickup"].astype(str), training["delivery"].astype(str)))
    unseen_fraction = evidence["unseen_final_lanes"] / len(validation)

    # Page 1: Executive summary.
    story += [
        Spacer(1, 18),
        para("FINAL ASSESSMENT REPORT", st["eyebrow"]),
        para("Freight Rate Prediction<br/>Using PSO-Optimized LightGBM", st["title"]),
        para("A concise, leakage-aware evaluation of freight-rate regression, model selection, and submission readiness.", st["subtitle"]),
        make_table([
            [para("CANDIDATE", st["metric_label"]), para("POSITION", st["metric_label"]), para("ORGANIZATION", st["metric_label"])],
            [para("Rachana Hinge", st["body"]), para("Machine Learning Engineer", st["body"]), para("Spotter AI", st["body"])],
        ], [page_width / 3] * 3, header=False),
        Spacer(1, 16),
        para("Executive summary", st["h2"]),
        para(
            "The task predicts posted freight rates from load distance, weight, lane, equipment, and pickup date. "
            "The labeled development set contains 48,000 records dated January through October 2025; a chronological "
            "October holdout was frozen before evaluation. The selected candidate is PSO-optimized LightGBM, "
            "chosen on the holdout using the predeclared MAE criterion.", st["body"]
        ),
        Spacer(1, 8),
    ]
    metric_cells = [[
        [para("$139.8714", st["metric"]), para("October MAE", st["metric_label"])],
        [para("$662.0505", st["metric"]), para("October RMSE", st["metric_label"])],
        [para("0.8124", st["metric"]), para("October R-squared", st["metric_label"])],
    ]]
    cards = Table(metric_cells, colWidths=[page_width / 3] * 3, rowHeights=[56])
    cards.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE), ("BOX", (0, 0), (-1, -1), 0.5, LINE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story += [cards, Spacer(1, 10)]
    story += [
        callout(
            "PSO-LightGBM reduced October MAE by 6.10% versus the matched original LightGBM candidate "
            "($148.9584 to $139.8714). These are October holdout results, not hidden November-December scores.",
            page_width, st,
        ),
        Spacer(1, 10),
        para(
            "The final submission contains 12,000 positive, finite predictions. The official scorer validated "
            "those rows and the 31-row December scenario; it does not calculate the employer's hidden accuracy metric.", st["body"]
        ),
        PageBreak(),
    ]

    # Page 2: Data and preprocessing.
    story += section("Data exploration and preprocessing", st)
    story += [
        para(
            "The labeled file has 48,000 loads across January-October 2025. The separate 12,000-row file covers "
            "November-December and has no target. `posted_rate` is the regression target; the final inference data "
            "is never treated as labeled evaluation data.", st["body"]
        ),
        make_table([
            ["Finding", "Observed", "Treatment"],
            ["Missing training weights", "300 of 48,000", "Impute from training-only median; preserve missing flag"],
            ["Non-positive weights", "292 negative; 0 zero", "Treat as missing; preserve invalid flag; keep rows"],
            ["Missing market index", "374 of 48,000", "Excluded from final model; not present in December"],
            ["Quote signal", "No missing values", "Excluded pending source/timing confirmation"],
        ], [1.65 * inch, 1.45 * inch, page_width - 3.1 * inch], font_size=7.5),
        Spacer(1, 8),
        para(
            "Numerical medians and categorical vocabularies are learned from labeled training rows only. "
            "Missing categories receive an explicit marker; unseen categories map to the most frequent category "
            "observed during fit. No target-derived aggregates are used. Extreme rates were retained because the "
            "available evidence did not establish them as invalid.", st["body"]
        ),
        Spacer(1, 3),
    ]
    histogram = Image(str(ROOT / "eda_outputs" / "rate_distribution.png"), width=page_width, height=page_width * 0.52)
    story += [histogram, para("Figure 1. Labeled posted-rate distribution; display is capped at the 99th percentile for readability, while reported target statistics retain all records.", st["caption"]), PageBreak()]

    # Page 3: Features and validation.
    story += section("Feature engineering and validation design", st)
    feature_rows = [
        ["Feature group", "Inputs / transformation"],
        ["Load economics", "Distance; cleaned weight; missing and invalid weight indicators"],
        ["Geography", "Pickup, delivery, and freight lane derived from the two locations"],
        ["Load type", "Equipment category"],
        ["Calendar", "Month, day of week, ISO week of year derived from pickup date"],
    ]
    story += [
        make_table(feature_rows, [1.55 * inch, page_width - 1.55 * inch], font_size=8),
        Spacer(1, 8),
        para(
            "`load_id` is an identifier, not a predictor; `posted_rate` is the target and is excluded from the feature "
            "matrix. Coordinates, `market_index`, and `quote_signal` were also excluded. This keeps the approved "
            "11-feature schema reproducible for both ordinary loads and December inputs, without fabricated values.", st["body"]
        ),
        para("Chronological split", st["h2"]),
        make_table([
            ["Period", "Rows", "Role"],
            ["January-August", "38,477", "Model fit and preprocessing fit"],
            ["September", "4,670", "Development validation and early stopping"],
            ["October", "4,853", "Frozen, one-time final holdout"],
        ], [1.65 * inch, 0.9 * inch, page_width - 2.55 * inch], font_size=8),
        Spacer(1, 8),
        para(
            "A forward-time split reflects the intended use: predict future loads from past freight observations. "
            "October was excluded from tuning and was read only after candidate artifacts, preprocessing, features, "
            "and the selection rule were frozen and hash-checked. No random split was used.", st["body"]
        ),
        callout(
            "Selection rule: minimize October MAE; use RMSE and R-squared as supporting metrics, then consider "
            "generalization and simplicity. October results were not fed back into model tuning.", page_width, st,
        ),
        PageBreak(),
    ]

    # Page 4: Model comparison and PSO.
    story += section("Model comparison and PSO optimization", st)
    labels = [
        ("historical_lane_median", "Historical Lane Median"),
        ("original_lightgbm", "Original LightGBM"),
        ("xgboost", "XGBoost"),
        ("pso_lightgbm", "PSO-LightGBM"),
    ]
    comparison_rows = [["Candidate", "October MAE", "October RMSE", "R-squared"]]
    for key, label in labels:
        row = comparison.loc[key]
        comparison_rows.append([label, f"${row.mae:,.4f}", f"${row.rmse:,.4f}", f"{row.r2:.4f}"])
    story += [
        make_table(comparison_rows, [2.4 * inch, 1.55 * inch, 1.65 * inch, page_width - 5.6 * inch], font_size=8),
        Spacer(1, 10),
        para("Optimization procedure", st["h2"]),
        para(
            "Particle Swarm Optimization searched five LightGBM parameters using a fixed seed (42), 6 particles, "
            "8 iterations, and 48 unique candidate evaluations. Fitness was July-August MAE. Each candidate fit "
            "January-May data and used June only for MAE early stopping; preprocessing was fit separately on each "
            "training fold. Total optimization time was 31.22 seconds. PSO is a hyperparameter search, not a new "
            "predictor or a novel learning algorithm.", st["body"]
        ),
        make_table([
            ["Frozen PSO setting", "Value"],
            ["learning_rate / num_leaves", "0.0482 / 16"],
            ["max_depth / min_child_samples", "4 / 36"],
            ["reg_lambda / rounds / seed", "6.684 / 143 / 42"],
        ], [3.3 * inch, page_width - 3.3 * inch], font_size=8),
        Spacer(1, 9),
        callout(
            "On the matched October comparison, PSO-LightGBM lowered MAE by $9.0870 (6.10%) versus original "
            "LightGBM, and also had lower RMSE and higher R-squared. This is measured holdout evidence, not a "
            "guarantee of future performance.", page_width, st,
        ),
        Spacer(1, 7),
        para(
            "The final production artifact was then refit on all 48,000 labeled rows using the frozen PSO settings "
            "and 143 rounds. Its performance is not independently measured because November-December targets are hidden.", st["body"]
        ),
        PageBreak(),
    ]

    # Page 5: Generalization and error analysis.
    story += section("Generalization and error analysis", st)
    lane_rows = [["Candidate", "Seen n / MAE", "Unseen n / MAE"]]
    for key, label in labels:
        seen = slices.loc[slices["model"].eq(key) & slices["group_type"].eq("lane_familiarity") & slices["group"].eq("seen")].iloc[0]
        unseen = slices.loc[slices["model"].eq(key) & slices["group_type"].eq("lane_familiarity") & slices["group"].eq("unseen")].iloc[0]
        lane_rows.append([label, f"{int(seen.rows):,} / ${seen.mae:,.2f}", f"{int(unseen.rows):,} / ${unseen.mae:,.2f}"])
    story += [
        para("October route familiarity", st["h2"]),
        make_table(lane_rows, [2.25 * inch, 2.45 * inch, page_width - 4.7 * inch], font_size=7.5),
        Spacer(1, 6),
    ]
    pso_slices = slices.loc[slices["model"].eq("pso_lightgbm")]
    equipment_rows = [["Equipment", "n", "MAE"]]
    for name in ("Dry Van", "Reefer", "Flatbed"):
        row = pso_slices.loc[pso_slices["group_type"].eq("equipment") & pso_slices["group"].eq(name)].iloc[0]
        equipment_rows.append([name, f"{int(row.rows):,}", f"${row.mae:,.2f}"])
    distance_order = ["under 500", "500-999", "1000-1499", "1500-1999", "2000+"]
    distance_map = {"<500": "under 500", "500-999": "500-999", "1000-1499": "1000-1499", "1500-1999": "1500-1999", "2000+": "2000+"}
    distance_rows = [["Distance (mi)", "n", "MAE"]]
    for original, label in distance_map.items():
        row = pso_slices.loc[pso_slices["group_type"].eq("distance") & pso_slices["group"].eq(original)].iloc[0]
        distance_rows.append([label, f"{int(row.rows):,}", f"${row.mae:,.2f}"])
    pair = Table(
        [[make_table(equipment_rows, [1.15 * inch, .55 * inch, 1.0 * inch], font_size=7.4),
          make_table(distance_rows, [1.25 * inch, .55 * inch, 1.0 * inch], font_size=7.4)]],
        colWidths=[page_width / 2] * 2,
    )
    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 8)]))
    story += [para("PSO-LightGBM October slices", st["h2"]), pair, Spacer(1, 6)]
    story += [
        para(
            f"Only 10 October tree-model rows used unseen lanes; the final unlabeled validation has "
            f"{evidence['unseen_final_lanes']:,} unseen lane rows ({unseen_fraction:.1%}) relative to labeled routes. "
            "The October unseen group is too small to estimate that future risk reliably. All pickup and delivery "
            "locations in October had been seen. The largest PSO October miss was load "
            f"{largest.load_id}: actual ${largest.actual_rate:,.2f}, prediction ${largest.predicted_rate:,.2f} "
            f"(absolute error ${largest.absolute_error:,.2f}). High-rate loads can be substantially underpredicted.", st["small"]
        ),
        para("Distribution and drift", st["h2"]),
    ]
    pred = evidence["predictions"]["predicted_rate"].describe(percentiles=[.01, .5, .99])
    dist_rows = [
        ["Distribution", "Median", "Mean", "P99", "Maximum"],
        ["Training actual rates", f"${target_summary['50%']:,.0f}", f"${target_summary['mean']:,.0f}", f"${target_summary['99%']:,.0f}", f"${target_summary['max']:,.0f}"],
        ["Final predictions", f"${pred['50%']:,.0f}", f"${pred['mean']:,.0f}", f"${pred['99%']:,.0f}", f"${pred['max']:,.0f}"],
    ]
    story += [
        make_table(dist_rows, [1.65 * inch, 1.1 * inch, 1.1 * inch, 1.1 * inch, page_width - 4.95 * inch], font_size=7.2),
        Spacer(1, 5),
        para(
            "October versus September median distance was 937.3 versus 954.4 miles; median posted rate was "
            "$2,035.90 versus $2,057.13. Median market index rose (0.95818 vs 0.88781) and quote signal fell "
            "(1.98584 vs 2.15975), but neither enters the model. The future prediction distribution has a narrower "
            "extreme tail than historical labels; this is a risk for atypically expensive freight, not proof that "
            "any specific prediction is invalid. Hidden final accuracy is unknown.", st["small"]
        ),
        PageBreak(),
    ]

    # Page 6: December scenario and conclusion.
    chart_path = ROOT / "scorer_results" / "candidate_december.png"
    chart = Image(str(chart_path), width=page_width, height=page_width / 2.25)
    story += section("December scenario and conclusion", st)
    story += [
        para(
            "Fixed scenario: Lexington to Fort Wayne; 360 miles; Dry Van; 32,000 lb; December 1-31, 2025. "
            "The scorer-generated chart below is embedded from the official output without recreation.", st["body"]
        ),
        chart,
        para("Figure 2. Official scorer output: candidate December 2025 predicted load rate.", st["caption"]),
    ]
    route_median = float(exact["posted_rate"].median())
    route_min = float(exact["posted_rate"].min())
    route_max = float(exact["posted_rate"].max())
    comparable_median = float(comparable["posted_rate"].median())
    story += [
        para("Forecast interpretation", st["h2"]),
        para(
            "The model predicts approximately $869.22 for December 1-28 and $814.28 for December 29-31. "
            "The saved model audit attributes the step to ISO week-of-year changing from 52 to 1: weekday-only "
            "counterfactuals do not change the latter prediction, while changing week-of-year does. This is a "
            "tree-rule effect, not a manually imposed curve. The exact route has 32 historical observations "
            f"(median ${route_median:,.2f}; range ${route_min:,.2f}-${route_max:,.2f}); comparable Dry Van "
            f"loads have median ${comparable_median:,.2f}. Both forecast levels fall within the exact-route range, "
            "but historical plausibility is not proof of future accuracy.", st["body"]
        ),
        para("Conclusion", st["h2"]),
        para(
            "PSO-LightGBM was selected because it achieved the lowest frozen October MAE among tested candidates "
            "and modestly improved RMSE and R-squared over the matched original LightGBM. The final model was "
            "refit on 48,000 labeled records; 12,000 validation predictions and 31 December predictions were "
            "generated. The official scorer completed successfully and 18 automated tests passed. Key limitations "
            "are sparse unseen-lane holdout coverage, underprediction of some high-rate loads, and temporal "
            "extrapolation beyond October without market-index or quote information.", st["body"]
        ),
        Spacer(1, 5),
        callout(
            "Assessment status: reproducible files and formatting checks passed. The hidden November-December "
            "accuracy score is not available locally and is not inferred in this report.", page_width, st,
        ),
    ]

    doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)


if __name__ == "__main__":
    build_report(load_evidence())
    print(f"Created {OUTPUT.name}")