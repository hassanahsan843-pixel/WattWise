// Builds reports/WattWise_AI_Presentation.pptx (6 slides, 16:9).
// Every number here comes from the final report (reports/WattWise_AI_Report.pdf) and reports/*.csv.
// Run:  node build_deck.js
const path = require("path");
const pptxgen = require("pptxgenjs");
const React = require("react");
const ReactDOMServer = require("react-dom/server");
const sharp = require("sharp");
const fa = require("react-icons/fa");
const { applyTheme } = require(path.join(
  process.env.PPTX_SKILL || "C:/Users/Computer House/AppData/Local/Claude-Data/claude_pzs8sxrjxfjjc/local-agent-mode-sessions/skills-plugin/1c0dd701-a47f-44da-ab1b-d68371b42711/7d42a0c3-6d83-4669-9850-0e94546b7020/skills/pptx",
  "scripts/apply_theme.js"));

const ROOT = path.resolve(__dirname, "..", "..");
const SHOTS = "C:/WattWise-Ad/production/footage"; // real app screenshots
const OUT = path.join(ROOT, "reports", "WattWise_AI_Presentation.pptx");
const APP_URL = "https://wattwise-eapdsvu5fyqyz3fb4oktmy.streamlit.app/";

// ---------------------------------------------------------------- theme
const THEME = {
  name: "WattWise",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1A2233", lt1: "FFFFFF", dk2: "0B1A33", lt2: "EEF2F8",
    accent1: "F2A20C", // amber: energy / brand bolt
    accent2: "14A39A", // teal: our models
    accent3: "E5484D", // coral: anomalies
    accent4: "6B7A90", // slate: baselines
    accent5: "3D7BD9", // blue
    accent6: "C9D3E3", // soft line
    hlink: "F2A20C", folHlink: "6B7A90",
  },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "WattWise AI";
pres.subject = "AI2002 semester project presentation";
pres.author = "Group 38";
const C = pres.SchemeColor;
const W = 13.333, M = 0.6;

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "WW_TITLE_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 2.05, w: 6.2, h: 1.2, fontSize: 54, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.25, w: 5.9, h: 0.95, fontSize: 22, color: C.accent6, valign: "top", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "WW_CONTENT",
  background: { color: HEX.lt1 },
  margin: [0.5, 0.6, 0.6, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.35, w: W - 2 * M, h: 0.85, fontSize: 34, bold: true, color: C.text2, align: "left", valign: "middle", margin: 0 }, text: "" } },
    { text: { text: "WattWise AI  ·  AI2002  ·  Group 38", options: { x: M, y: 7.0, w: 6, h: 0.3, fontSize: 10, color: C.accent4, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent4, align: "right" },
});
pres.defineSlideMaster({
  title: "WW_CLOSING_DARK",
  background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.45, w: W - 2 * M, h: 0.85, fontSize: 34, bold: true, color: C.background1, align: "left", valign: "middle", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - M - 0.6, y: 7.0, w: 0.6, h: 0.3, fontSize: 10, color: HEX.accent6, align: "right" },
});

// ---------------------------------------------------------------- helpers
async function icon(Comp, color = "FFFFFF", size = 256) {
  const svg = ReactDOMServer.renderToStaticMarkup(React.createElement(Comp, { color: "#" + color, size: String(size) }));
  const buf = await sharp(Buffer.from(svg)).png().toBuffer();
  return "image/png;base64," + buf.toString("base64");
}
// the deck's motif: a white icon in a coloured circle
async function badge(slide, Comp, x, y, d, fill, name) {
  slide.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color: fill }, line: { color: fill }, objectName: name + " circle" });
  const pad = d * 0.25;
  slide.addImage({ data: await icon(Comp), x: x + pad, y: y + pad, w: d - 2 * pad, h: d - 2 * pad, altText: name, objectName: name + " icon" });
}
const card = (slide, x, y, w, h, name, fill = C.background2) =>
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, {
    x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill }, objectName: name,
  });
const shot = (slide, file, x, y, w, ratio, name, alt) => {
  const h = w / ratio;
  slide.addShape(pres.shapes.RECTANGLE, {
    x: x - 0.04, y: y - 0.04, w: w + 0.08, h: h + 0.08, fill: { color: "0E1117" }, line: { color: HEX.accent6, width: 0.75 },
    shadow: { type: "outer", color: "000000", opacity: 0.35, blur: 12, offset: 4, angle: 90 }, objectName: name + " frame",
  });
  slide.addImage({ path: path.join(SHOTS, file), x, y, w, h, altText: alt, objectName: name });
  return h;
};

(async () => {
  // ============================================================ 1 · Title
  pres.addSection({ title: "Introduction" });
  let s = pres.addSlide({ masterName: "WW_TITLE_DARK", sectionTitle: "Introduction" });
  await badge(s, fa.FaBolt, M, 1.0, 0.85, HEX.accent1, "Bolt");
  s.addText("WattWise AI", { placeholder: "title" });
  s.addText("Electricity anomaly detection and bill forecasting", { placeholder: "body" });
  s.addText([
    { text: "AI2002 Artificial Intelligence  ·  Semester project  ·  Path A (software)", options: { breakLine: true } },
    { text: "Group 38  ·  Section B", options: { breakLine: true } },
    { text: "Hussain Ali (24i-3029)  ·  Ahsan Khalid (24i-3073)" },
  ], { x: M, y: 4.55, w: 6.0, h: 1.2, fontSize: 15, color: C.background1, paraSpaceAfter: 6, margin: 0, valign: "top", isTextBox: true, objectName: "Course and team" });
  s.addText([
    { text: "Live app  ", options: { color: C.accent6 } },
    { text: "wattwise-eapdsvu5fyqyz3fb4oktmy.streamlit.app", options: { color: C.accent1, hyperlink: { url: APP_URL } } },
  ], { x: M, y: 6.35, w: 6.2, h: 0.4, fontSize: 13, margin: 0, isTextBox: true, objectName: "App link" });
  shot(s, "main dashboard.png", 7.05, 2.05, 5.7, 1900 / 867, "Dashboard screenshot", "WattWise AI dashboard home screen");
  s.addText("The real WattWise AI dashboard (Streamlit)", { x: 7.05, y: 4.75, w: 5.7, h: 0.35, fontSize: 11, italic: true, color: C.accent6, margin: 0, isTextBox: true, objectName: "Screenshot caption" });
  s.addNotes("Introduce the team and the one-line idea: WattWise AI reads a household's smart meter data, flags unusual hours with a reason, forecasts the next 30 days and turns that into a bill estimate. Everything you will see comes from two trained models served in a Streamlit app.");

  // ============================================================ 2 · Problem and solution
  pres.addSection({ title: "Problem and approach" });
  s = pres.addSlide({ masterName: "WW_CONTENT", sectionTitle: "Problem and approach" });
  s.addText("Bills arrive after the money is spent", { placeholder: "title" });
  const rows = [
    [fa.FaHome, "Who", "A household bill payer with a smart meter"],
    [fa.FaFireAlt, "The problem", "A heater left on, a faulty timer or a tripped circuit can go unnoticed for weeks"],
    [fa.FaQuestion, "What they need", "Know when usage is unusual and why, what the next bill may be, and what to check"],
  ];
  for (let i = 0; i < rows.length; i++) {
    const y = 1.6 + i * 1.45;
    await badge(s, rows[i][0], M, y, 0.75, HEX.accent1, rows[i][1]);
    s.addText([
      { text: rows[i][1], options: { bold: true, fontSize: 18, color: C.text2, breakLine: true } },
      { text: rows[i][2], options: { fontSize: 15, color: C.text1 } },
    ], { x: M + 1.0, y: y - 0.08, w: 4.9, h: 1.15, valign: "top", margin: 0, isTextBox: true, objectName: rows[i][1] + " text" });
  }
  const flow = [
    ["INPUT", "Hourly kWh readings (14+ days) and the tariff", C.accent4],
    ["TWO TRAINED MODELS", "Isolation Forest flags unusual hours\nRandom Forest forecasts the next 30 days", C.accent2],
    ["OUTPUT", "Flagged hours with plain-English reasons\nBill estimate and range  ·  Suggested checks", C.accent1],
  ];
  const fx = 6.75, fw = 5.98;
  for (let i = 0; i < flow.length; i++) {
    const y = 1.5 + i * 1.5;
    card(s, fx, y, fw, 1.15, flow[i][0] + " card");
    s.addText([
      { text: flow[i][0], options: { bold: true, fontSize: 12, color: flow[i][2], charSpacing: 1.5, breakLine: true } },
      { text: flow[i][1], options: { fontSize: 15, color: C.text1 } },
    ], { x: fx + 0.3, y: y + 0.1, w: fw - 0.5, h: 0.95, valign: "middle", margin: 0, isTextBox: true, objectName: flow[i][0] + " text" });
    if (i < flow.length - 1)
      s.addShape(pres.shapes.DOWN_ARROW, { x: fx + fw / 2 - 0.15, y: y + 1.17, w: 0.3, h: 0.31, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: "Flow arrow " + (i + 1) });
  }
  s.addText([
    { text: "Data  ", options: { bold: true, color: C.text2 } },
    { text: "50 London households, all of 2013: 438,000 hourly readings plus temperature and UK holidays (Kaggle: Smart meters in London, Low Carbon London trial)", options: { color: C.text1 } },
  ], { x: M, y: 6.05, w: W - 2 * M, h: 0.6, fontSize: 13, margin: 0, valign: "middle", isTextBox: true, objectName: "Data note" });
  s.addNotes("Motivation: a household normally learns about its usage from a bill that arrives after the money is spent. Our user is a bill payer with a smart meter. Input is hourly kWh plus the tariff; two trained models produce the flags and the forecast; explanations, the bill and the suggested checks are built on top of the model output. Data: 50 complete households from the London smart meter dataset for 2013.");

  // ============================================================ 3 · Technique
  pres.addSection({ title: "Technique" });
  s = pres.addSlide({ masterName: "WW_CONTENT", sectionTitle: "Technique" });
  s.addText("Two models, each matched to its job", { placeholder: "title" });
  const steps = ["Half-hourly kWh", "Clean, fill short gaps, hourly", "Past-only features", "Two ML models", "Streamlit app, 8 tabs"];
  const sw = 2.18, sg = 0.3;
  for (let i = 0; i < steps.length; i++) {
    const x = M + i * (sw + sg);
    card(s, x, 1.45, sw, 0.62, "Pipeline step " + (i + 1), i === 3 ? C.text2 : C.background2);
    s.addText(steps[i], { x, y: 1.45, w: sw, h: 0.62, fontSize: 13, bold: i === 3, align: "center", valign: "middle", color: i === 3 ? C.background1 : C.text1, margin: 0.05, isTextBox: true, objectName: "Pipeline label " + (i + 1) });
    if (i < steps.length - 1)
      s.addShape(pres.shapes.RIGHT_ARROW, { x: x + sw + 0.05, y: 1.66, w: 0.2, h: 0.2, fill: { color: C.accent6 }, line: { color: C.accent6 }, objectName: "Pipeline arrow " + (i + 1) });
  }
  const models = [
    [fa.FaSearch, "Isolation Forest", "Anomaly detection", HEX.accent3, [
      ["Why", "Meter data has no fault labels, and a fixed threshold fails: 1 kWh is normal at 19:00 but odd at 03:00"],
      ["In → out", "6 features per hour, e.g. the reading against the home's usual level for that weekday and hour → score and flag"],
      ["Tuned", "150 trees, 4,096 samples per tree, contamination 0.01"],
      ["Then", "Rules turn each flag into a reason and a check to try"],
    ]],
    [fa.FaChartLine, "Random Forest", "30-day forecast and bill", HEX.accent2, [
      ["Why", "Use depends non-linearly on hour, weekday and recent habits; fast on a CPU, no scaling"],
      ["In → out", "15 features per future hour → kWh, for all 720 hours directly (no feedback loop)"],
      ["Tuned", "60 trees, depth 16, at least 50 samples per leaf"],
      ["Then", "Bill = kWh × unit rate + standing charge; range from the 10th–90th percentile of trees"],
    ]],
  ];
  for (let i = 0; i < 2; i++) {
    const [Ic, name, role, col, items] = models[i];
    const x = M + i * 6.2, w = 5.9, y = 2.45;
    card(s, x, y, w, 3.95, name + " card");
    await badge(s, Ic, x + 0.3, y + 0.28, 0.7, col, name);
    s.addText([
      { text: name, options: { bold: true, fontSize: 20, color: C.text2, breakLine: true } },
      { text: role, options: { fontSize: 13, color: C.accent4 } },
    ], { x: x + 1.2, y: y + 0.22, w: w - 1.4, h: 0.82, valign: "middle", margin: 0, isTextBox: true, objectName: name + " heading" });
    s.addText(items.flatMap(([label, body], k) => [
      { text: label + "  ", options: { bold: true, color: col } },
      { text: body, options: { color: C.text1, breakLine: k < items.length - 1 } },
    ]), { x: x + 0.3, y: y + 1.2, w: w - 0.55, h: 2.6, fontSize: 15, valign: "top", paraSpaceAfter: 8, margin: 0, isTextBox: true, objectName: name + " details" });
  }
  s.addNotes("Pipeline: raw half-hourly readings are cleaned, short gaps filled, summed to hours, and joined with temperature and holidays. All features use past data only, so nothing leaks from the future. Isolation Forest is unsupervised because real meter data has no fault labels; it isolates hours that are unusual for that specific home. The Random Forest predicts every hour of the next 30 days directly, without feeding its own predictions back. Hyperparameters were tuned on validation months, never the test months.");

  // ============================================================ 4 · Results
  pres.addSection({ title: "Results" });
  s = pres.addSlide({ masterName: "WW_CONTENT", sectionTitle: "Results" });
  s.addText("Both models beat their simple baselines", { placeholder: "title" });
  const axis = { catAxisLabelColor: HEX.dk1, valAxisLabelColor: HEX.accent4, catAxisLabelFontSize: 12, valAxisLabelFontSize: 10,
    catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt", titleFontFace: "+mn-lt",
    dataLabelFontSize: 11, dataLabelColor: HEX.dk1, titleFontSize: 14, titleColor: HEX.dk2,
    catGridLine: { style: "none" }, valAxisLineShow: false };
  s.addChart(pres.charts.BAR, [
    { name: "Isolation Forest (WattWise)", labels: ["Precision", "Recall", "F1"], values: [0.7833, 0.7747, 0.779] },
    { name: "Rolling z-score baseline", labels: ["Precision", "Recall", "F1"], values: [0.4221, 0.4463, 0.4339] },
  ], { x: M, y: 1.4, w: 6.0, h: 3.9, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.accent2, HEX.accent6],
    showTitle: true, title: "Anomaly detection (held-out test, injected anomalies)", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.00",
    valAxisMinVal: 0, valAxisMaxVal: 1, valAxisMajorUnit: 0.25, valAxisLabelFormatCode: "0.00", valGridLine: { color: "E3E8F0", size: 0.75 },
    showLegend: true, legendPos: "b", legendFontSize: 11, legendColor: HEX.dk1, ...axis, objectName: "Anomaly chart" });
  s.addChart(pres.charts.BAR, [
    { name: "MAE (kWh per hour)", labels: ["Random Forest", "4-week median", "Repeat last week"], values: [0.4009, 0.4189, 0.4938] },
  ], { x: 6.85, y: 1.4, w: 5.9, h: 3.9, barDir: "col", barGapWidthPct: 70, chartColors: [HEX.accent2, HEX.accent6, HEX.accent6],
    showTitle: true, title: "Forecast error, MAE in kWh (lower is better)", showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.000",
    valAxisMinVal: 0, valAxisMaxVal: 0.6, valAxisMajorUnit: 0.2, valAxisLabelFormatCode: "0.0", valGridLine: { color: "E3E8F0", size: 0.75 },
    showLegend: false, ...axis, objectName: "Forecast chart" });
  const stats = [
    ["83%", "of sudden drops caught, against 5% for the z-score baseline", C.accent2],
    ["0.62→0.78", "anomaly F1 after tuning on validation months only", C.accent2],
    ["44%", "forecast WAPE: single homes are irregular hour by hour", C.accent3],
  ];
  for (let i = 0; i < 3; i++) {
    const x = M + i * 4.1, w = 3.85;
    card(s, x, 5.55, w, 1.2, "Stat card " + (i + 1));
    s.addText(stats[i][0], { x: x + 0.2, y: 5.6, w: 1.95, h: 1.1, fontSize: 24, bold: true, color: stats[i][2], valign: "middle", margin: 0, fit: "shrink", isTextBox: true, objectName: "Stat value " + (i + 1) });
    s.addText(stats[i][1], { x: x + 2.15, y: 5.6, w: w - 2.3, h: 1.1, fontSize: 12, color: C.text1, valign: "middle", margin: 0, isTextBox: true, objectName: "Stat label " + (i + 1) });
  }
  s.addNotes("Anomaly detection: trained on the first 75% of the year, tested on the last 25% with 3% injected anomalies as ground truth. Isolation Forest F1 0.78 against 0.43 for a rolling z-score. The biggest gain is on sudden drops, 83% against 5%. Weakest type: high overnight usage, 54%. Forecasting: all 720 hours for all 50 homes, no access to test values. MAE 0.401 kWh, 19% below repeating last week and 4% below a 4-week median; mean 30-day cost error £24.30. Errors stay large (WAPE 44%) because one home's hourly use is very irregular. A learning curve shows both models level off after about 35 households.");

  // ============================================================ 5 · Implementation and testing
  pres.addSection({ title: "Implementation and testing" });
  s = pres.addSlide({ masterName: "WW_CONTENT", sectionTitle: "Implementation and testing" });
  s.addText("Working end to end, on good and bad input", { placeholder: "title" });
  const sh = shot(s, "anamoly score.png", M, 1.5, 7.0, 1917 / 902, "Anomalies tab screenshot", "Anomalies tab: consumption timeline with anomaly markers coloured by pattern");
  s.addText("Anomalies tab: a year of one real household, markers coloured by pattern", { x: M, y: 1.5 + sh + 0.12, w: 7.0, h: 0.3, fontSize: 11, italic: true, color: C.accent4, margin: 0, isTextBox: true, objectName: "Screenshot caption" });
  s.addText([
    { text: "Eight tabs  ", options: { bold: true, color: C.text2 } },
    { text: "Overview · Live monitor · Anomalies · Forecast & bill · Actions · Usage explorer · Model performance · About", options: { color: C.text1 } },
  ], { x: M, y: 5.6, w: 7.0, h: 0.75, fontSize: 14, valign: "top", margin: 0, isTextBox: true, objectName: "Tabs list" });
  const tests = [
    [fa.FaCheck, "16 / 16", "automated tests pass: cleaning, features, models, bill maths, upload checks, no future leakage", HEX.accent2],
    [fa.FaBan, "3 bad files", "rejected with a clear message: empty, missing columns, only 5 days of data", HEX.accent3],
    [fa.FaMoon, "8 of 8", "injected overnight hours flagged in the anomalous sample, plus the injected spike", HEX.accent1],
  ];
  for (let i = 0; i < 3; i++) {
    const x = 8.0, y = 1.5 + i * 1.75, w = 4.73;
    card(s, x, y, w, 1.5, "Test card " + (i + 1));
    await badge(s, tests[i][0], x + 0.25, y + 0.38, 0.72, tests[i][3], tests[i][1]);
    s.addText([
      { text: tests[i][1], options: { bold: true, fontSize: 22, color: C.text2, breakLine: true } },
      { text: tests[i][2], options: { fontSize: 12.5, color: C.text1 } },
    ], { x: x + 1.15, y: y + 0.1, w: w - 1.3, h: 1.3, valign: "middle", margin: 0, isTextBox: true, objectName: "Test text " + (i + 1) });
  }
  s.addNotes("Implementation: src/ holds preprocessing, features, the two models, bill arithmetic, explanations and recommendations; app/app.py is the Streamlit dashboard. Testing: 16 pytest tests pass. We also tested representative files from data/sample_test_files: a normal household, one with injected faults where the spike and all 8 overnight hours are flagged, and three invalid files that are rejected with a clear error. Then switch to the live demo.");

  // ============================================================ 6 · Conclusion
  pres.addSection({ title: "Conclusion" });
  s = pres.addSlide({ masterName: "WW_CLOSING_DARK", sectionTitle: "Conclusion" });
  s.addText("What we showed, and what is still hard", { placeholder: "title" });
  const cols = [
    [fa.FaCheckCircle, "Achieved", HEX.accent2, [
      "One path from real meter readings to flags, forecast, bill estimate and suggested actions, in a Streamlit app",
      "Both models beat simple baselines on held-out data",
      "Tuned on validation months only: anomaly F1 rose from 0.62 to 0.78",
    ]],
    [fa.FaExclamationTriangle, "Limitations", HEX.accent1, [
      "50 homes in one city for one year (2013)",
      "No real fault labels, so evaluation relies on injected anomalies",
      "High overnight usage is caught only 54% of the time",
      "Hourly forecasts are noisy, so the bill range is approximate",
    ]],
  ];
  for (let i = 0; i < 2; i++) {
    const [Ic, head, col, items] = cols[i];
    const x = M + i * 6.2, w = 5.9;
    card(s, x, 1.55, w, 3.75, head + " panel", "13254A");
    await badge(s, Ic, x + 0.3, 1.8, 0.62, col, head);
    s.addText(head, { x: x + 1.1, y: 1.8, w: w - 1.3, h: 0.62, fontSize: 22, bold: true, color: C.background1, valign: "middle", margin: 0, isTextBox: true, objectName: head + " heading" });
    s.addText(items.map((t, k) => ({ text: t, options: { bullet: { indent: 18 }, breakLine: k < items.length - 1 } })),
      { x: x + 0.3, y: 2.65, w: w - 0.55, h: 2.5, fontSize: 16, color: C.background1, paraSpaceAfter: 10, valign: "top", margin: 0, isTextBox: true, objectName: head + " list" });
  }
  s.addText([
    { text: "Thank you. Questions?", options: { bold: true, fontSize: 24, color: C.accent1, breakLine: true } },
    { text: "Live app: wattwise-eapdsvu5fyqyz3fb4oktmy.streamlit.app", options: { fontSize: 13, color: C.accent6, hyperlink: { url: APP_URL } } },
  ], { x: M, y: 5.65, w: 9, h: 0.95, valign: "middle", margin: 0, isTextBox: true, objectName: "Closing" });
  s.addNotes("Summary: a complete, working path from real smart meter data to useful outputs, and both models beat their baselines. Be honest about the limits: one city and one year, injected rather than real faults, overnight anomalies are the weakest type, and single-home hourly forecasts are noisy. Then take questions.");

  await pres.writeFile({ fileName: OUT });
  await applyTheme(OUT, THEME);
  console.log("written", OUT);
})().catch((e) => { console.error(e); process.exit(1); });
