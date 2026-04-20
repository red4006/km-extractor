const express = require('express');
const multer = require('multer');
const Anthropic = require('@anthropic-ai/sdk');
const fs = require('fs');
const path = require('path');
require('dotenv').config();

const app = express();
const upload = multer({ dest: 'uploads/', limits: { fileSize: 10 * 1024 * 1024 } });

app.use(express.json());
app.use(express.static('public'));

const anthropic = new Anthropic({ apiKey: process.env.ANTHROPIC_API_KEY });

// ── KM extraction endpoint ──────────────────────────────────────────────────
app.post('/api/extract', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) return res.status(400).json({ error: 'No image uploaded' });

    const imageData = fs.readFileSync(req.file.path);
    const base64Image = imageData.toString('base64');
    const mimeType = req.file.mimetype || 'image/png';

    const prompt = `You are a biomedical data extraction expert. Analyze this Kaplan-Meier survival curve image and extract the survival data.

Please extract:
1. The time points (x-axis values) where the survival curve steps down for EACH group
2. The survival probability (y-axis, 0 to 1) at each step for EACH group
3. The group/treatment labels (e.g., "Treatment A", "Control", "Drug X", etc.)
4. The x-axis label (usually "Time" with units like months, years, days)
5. The y-axis label (usually "Survival Probability" or "Overall Survival")

Return ONLY a JSON object in this exact format (no markdown, no explanation):
{
  "xAxisLabel": "Time (months)",
  "yAxisLabel": "Survival Probability",
  "groups": [
    {
      "name": "Group name exactly as shown",
      "color": "describe color (e.g., blue, red)",
      "dataPoints": [
        {"time": 0, "survival": 1.0},
        {"time": 6, "survival": 0.85},
        {"time": 12, "survival": 0.70}
      ]
    }
  ]
}

Important:
- Always start each group at time=0, survival=1.0
- Include ALL visible steps in the curve
- Survival values must be between 0 and 1
- Extract as many data points as you can see (aim for 10-20 per group)
- If you see censoring marks (+ symbols), include the time points where curves effectively end`;

    const response = await anthropic.messages.create({
      model: 'claude-opus-4-5',
      max_tokens: 2000,
      messages: [{
        role: 'user',
        content: [
          { type: 'image', source: { type: 'base64', media_type: mimeType, data: base64Image } },
          { type: 'text', text: prompt }
        ]
      }]
    });

    fs.unlinkSync(req.file.path);

    let jsonText = response.content[0].text.trim();
    jsonText = jsonText.replace(/```json\n?/g, '').replace(/```\n?/g, '').trim();
    const extractedData = JSON.parse(jsonText);

    // Compute log-rank test
    if (extractedData.groups && extractedData.groups.length >= 2) {
      extractedData.logRankResult = computeLogRank(extractedData.groups);
    }

    res.json({ success: true, data: extractedData });
  } catch (err) {
    console.error(err);
    if (req.file && fs.existsSync(req.file.path)) fs.unlinkSync(req.file.path);
    res.status(500).json({ error: err.message });
  }
});

// ── Log-rank computation ────────────────────────────────────────────────────
function computeLogRank(groups) {
  if (groups.length < 2) return null;

  // Collect all unique time points across all groups
  const allTimes = [...new Set(
    groups.flatMap(g => g.dataPoints.map(p => p.time))
  )].sort((a, b) => a - b);

  // For each group, interpolate survival at every time point
  function getSurvivalAt(group, t) {
    const pts = group.dataPoints.sort((a, b) => a.time - b.time);
    for (let i = pts.length - 1; i >= 0; i--) {
      if (pts[i].time <= t) return pts[i].survival;
    }
    return 1.0;
  }

  // Estimate number at risk from survival (approximate)
  function estimateAtRisk(group, t) {
    const survival = getSurvivalAt(group, t);
    return Math.max(1, Math.round(survival * 100));
  }

  // Estimate events (deaths) at each time step
  function estimateEvents(group, t, prevT) {
    const survPrev = getSurvivalAt(group, prevT);
    const survCurr = getSurvivalAt(group, t);
    const nPrev = estimateAtRisk(group, prevT);
    return Math.max(0, Math.round((survPrev - survCurr) * nPrev));
  }

  let O = new Array(groups.length).fill(0);
  let E = new Array(groups.length).fill(0);

  for (let ti = 1; ti < allTimes.length; ti++) {
    const t = allTimes[ti];
    const prevT = allTimes[ti - 1];

    const ni = groups.map(g => estimateAtRisk(g, prevT));
    const di = groups.map(g => estimateEvents(g, t, prevT));

    const N = ni.reduce((a, b) => a + b, 0);
    const D = di.reduce((a, b) => a + b, 0);

    if (N < 2 || D === 0) continue;

    for (let g = 0; g < groups.length; g++) {
      O[g] += di[g];
      E[g] += (ni[g] / N) * D;
    }
  }

  // Chi-square statistic (comparing first two groups primarily)
  let chiSq = 0;
  for (let g = 0; g < groups.length; g++) {
    if (E[g] > 0) {
      chiSq += Math.pow(O[g] - E[g], 2) / E[g];
    }
  }

  const df = groups.length - 1;
  const pValue = chiSquarePValue(chiSq, df);

  return {
    chiSquare: parseFloat(chiSq.toFixed(4)),
    degreesOfFreedom: df,
    pValue: parseFloat(pValue.toFixed(6)),
    pValueFormatted: pValue < 0.001 ? '< 0.001' : pValue.toFixed(4),
    significant: pValue < 0.05,
    observed: O.map(v => Math.round(v)),
    expected: E.map(v => parseFloat(v.toFixed(2)))
  };
}

// Regularized incomplete gamma function (for chi-square p-value)
function chiSquarePValue(x, df) {
  if (x <= 0) return 1.0;
  return 1 - regularizedGammaP(df / 2, x / 2);
}

function regularizedGammaP(a, x) {
  if (x < 0) return 0;
  if (x === 0) return 0;
  if (x < a + 1) {
    return gammaSeries(a, x);
  } else {
    return 1 - gammaCF(a, x);
  }
}

function gammaSeries(a, x) {
  const ITMAX = 200, EPS = 3e-7;
  let ap = a, sum = 1 / a, del = sum;
  for (let n = 1; n <= ITMAX; n++) {
    ap++; del *= x / ap; sum += del;
    if (Math.abs(del) < Math.abs(sum) * EPS) break;
  }
  return sum * Math.exp(-x + a * Math.log(x) - logGamma(a));
}

function gammaCF(a, x) {
  const ITMAX = 200, EPS = 3e-7, FPMIN = 1e-30;
  let b = x + 1 - a, c = 1 / FPMIN, d = 1 / b, h = d;
  for (let i = 1; i <= ITMAX; i++) {
    const an = -i * (i - a);
    b += 2; d = an * d + b;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = b + an / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d; const del = d * c; h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return Math.exp(-x + a * Math.log(x) - logGamma(a)) * h;
}

function logGamma(x) {
  const c = [76.18009172947146, -86.50532032941677, 24.01409824083091,
    -1.231739572450155, 0.1208650973866179e-2, -0.5395239384953e-5];
  let y = x, tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) { y++; ser += c[j] / y; }
  return -tmp + Math.log(2.5066282746310005 * ser / x);
}

// ── Indirect comparison (Bucher method) ────────────────────────────────────
app.post('/api/indirect-compare', async (req, res) => {
  try {
    const { studyAB, studyBC } = req.body;
    if (!studyAB || !studyBC) return res.status(400).json({ error: 'Missing study data' });

    const logHR_AB = Math.log(studyAB.hazardRatio);
    const logHR_BC = Math.log(studyBC.hazardRatio);
    const logHR_AC = logHR_AB + logHR_BC;

    const se_AB = (Math.log(studyAB.ciUpper) - Math.log(studyAB.ciLower)) / (2 * 1.96);
    const se_BC = (Math.log(studyBC.ciUpper) - Math.log(studyBC.ciLower)) / (2 * 1.96);
    const se_AC = Math.sqrt(se_AB ** 2 + se_BC ** 2);

    const hr_AC = Math.exp(logHR_AC);
    const ci_lower = Math.exp(logHR_AC - 1.96 * se_AC);
    const ci_upper = Math.exp(logHR_AC + 1.96 * se_AC);
    const z = logHR_AC / se_AC;
    const pValue = 2 * (1 - normalCDF(Math.abs(z)));

    res.json({
      success: true,
      result: {
        hazardRatio: parseFloat(hr_AC.toFixed(3)),
        ciLower: parseFloat(ci_lower.toFixed(3)),
        ciUpper: parseFloat(ci_upper.toFixed(3)),
        pValue: pValue < 0.001 ? '< 0.001' : pValue.toFixed(4),
        significant: pValue < 0.05,
        zScore: parseFloat(z.toFixed(3))
      }
    });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

function normalCDF(x) {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989423 * Math.exp(-x * x / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.7814779 + t * (-1.8212560 + t * 1.3302744))));
  return x > 0 ? 1 - p : p;
}

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => console.log(`KM Extractor running on port ${PORT}`));
