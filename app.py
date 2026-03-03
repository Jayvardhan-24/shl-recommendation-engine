"""
SHL Assessment Recommendation System - Flask API
Endpoints: GET /health, POST /recommend
"""

import sys
import os
import json
import re
import requests
from flask import Flask, request, jsonify, render_template_string

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.recommender import get_recommender

app = Flask(__name__)

# Initialize recommender at startup
recommender = get_recommender()

# ── HTML Frontend Template ────────────────────────────────────────────────────
FRONTEND_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>SHL Assessment Recommender</title>
<style>
  :root {
    --shl-blue: #003B71;
    --shl-teal: #00A9CE;
    --shl-light: #F0F4F8;
    --shl-border: #D1D9E6;
    --shl-text: #1A2B4A;
    --shl-success: #10B981;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--shl-light);
    color: var(--shl-text);
    min-height: 100vh;
  }
  header {
    background: var(--shl-blue);
    color: white;
    padding: 18px 32px;
    display: flex;
    align-items: center;
    gap: 16px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.15);
  }
  header .logo {
    font-size: 1.6rem;
    font-weight: 800;
    letter-spacing: -0.5px;
  }
  header .logo span { color: var(--shl-teal); }
  header .tagline {
    font-size: 0.85rem;
    opacity: 0.8;
    margin-left: auto;
  }
  .container {
    max-width: 1200px;
    margin: 0 auto;
    padding: 32px 24px;
  }
  .search-card {
    background: white;
    border-radius: 16px;
    padding: 32px;
    box-shadow: 0 4px 20px rgba(0,59,113,0.08);
    border: 1px solid var(--shl-border);
    margin-bottom: 28px;
  }
  .search-card h2 {
    font-size: 1.3rem;
    color: var(--shl-blue);
    margin-bottom: 6px;
  }
  .search-card p {
    color: #64748B;
    font-size: 0.92rem;
    margin-bottom: 20px;
  }
  .input-group {
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  textarea {
    width: 100%;
    border: 2px solid var(--shl-border);
    border-radius: 10px;
    padding: 14px 16px;
    font-size: 0.95rem;
    font-family: inherit;
    resize: vertical;
    min-height: 110px;
    transition: border-color 0.2s;
    color: var(--shl-text);
    outline: none;
  }
  textarea:focus { border-color: var(--shl-teal); }
  .btn-row {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
  }
  button.submit-btn {
    background: var(--shl-blue);
    color: white;
    border: none;
    padding: 12px 28px;
    border-radius: 8px;
    font-size: 1rem;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.2s, transform 0.1s;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  button.submit-btn:hover { background: #00285A; }
  button.submit-btn:active { transform: scale(0.98); }
  button.submit-btn:disabled { background: #94A3B8; cursor: not-allowed; }
  .example-btns {
    display: flex;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 8px;
  }
  .example-btn {
    background: var(--shl-light);
    border: 1px solid var(--shl-border);
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 0.8rem;
    cursor: pointer;
    color: var(--shl-blue);
    transition: background 0.15s;
  }
  .example-btn:hover { background: #E0ECF8; }
  .results-section { margin-top: 12px; }
  .results-header {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
  }
  .results-header h3 {
    font-size: 1.1rem;
    color: var(--shl-blue);
  }
  .badge {
    background: var(--shl-teal);
    color: white;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.8rem;
    font-weight: 600;
  }
  .results-table-wrap {
    overflow-x: auto;
    border-radius: 12px;
    border: 1px solid var(--shl-border);
    box-shadow: 0 2px 8px rgba(0,59,113,0.06);
  }
  table {
    width: 100%;
    border-collapse: collapse;
    background: white;
    font-size: 0.88rem;
  }
  thead tr {
    background: var(--shl-blue);
    color: white;
  }
  thead th {
    padding: 12px 14px;
    text-align: left;
    font-weight: 600;
    font-size: 0.82rem;
    letter-spacing: 0.3px;
    white-space: nowrap;
  }
  tbody tr {
    border-bottom: 1px solid var(--shl-border);
    transition: background 0.1s;
  }
  tbody tr:hover { background: #F8FBFF; }
  tbody tr:last-child { border-bottom: none; }
  td {
    padding: 11px 14px;
    vertical-align: top;
  }
  td.name-cell {
    font-weight: 600;
    color: var(--shl-blue);
    min-width: 180px;
  }
  td.name-cell a {
    color: var(--shl-blue);
    text-decoration: none;
    display: block;
  }
  td.name-cell a:hover { text-decoration: underline; color: var(--shl-teal); }
  td.desc-cell {
    max-width: 320px;
    color: #475569;
    line-height: 1.5;
    font-size: 0.85rem;
  }
  .type-pill {
    display: inline-block;
    background: #EEF2FF;
    color: #4338CA;
    border-radius: 4px;
    padding: 2px 7px;
    font-size: 0.75rem;
    font-weight: 500;
    margin: 2px 2px 2px 0;
  }
  .type-pill.knowledge { background: #ECFDF5; color: #065F46; }
  .type-pill.ability { background: #FFF7ED; color: #9A3412; }
  .type-pill.personality { background: #F5F3FF; color: #5B21B6; }
  .type-pill.competencies { background: #EFF6FF; color: #1D4ED8; }
  .type-pill.biodata { background: #FEF3C7; color: #92400E; }
  .type-pill.development { background: #FCE7F3; color: #9D174D; }
  .type-pill.simulations { background: #F0FDF4; color: #14532D; }
  .type-pill.exercises { background: #FDF4FF; color: #7E22CE; }
  .yes-badge {
    background: #DCFCE7;
    color: #166534;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.78rem;
    font-weight: 600;
  }
  .no-badge {
    background: #F1F5F9;
    color: #64748B;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.78rem;
  }
  .dur-badge {
    background: #EFF6FF;
    color: #1E40AF;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
  }
  .loading {
    text-align: center;
    padding: 40px;
    color: #94A3B8;
    display: none;
  }
  .loading .spinner {
    width: 40px; height: 40px;
    border: 4px solid #E2E8F0;
    border-top-color: var(--shl-teal);
    border-radius: 50%;
    animation: spin 0.8s linear infinite;
    margin: 0 auto 12px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .error-msg {
    background: #FEF2F2;
    border: 1px solid #FECACA;
    color: #991B1B;
    border-radius: 8px;
    padding: 14px 18px;
    margin-top: 12px;
    display: none;
  }
  .stats-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
  }
  .stat-card {
    background: white;
    border-radius: 12px;
    padding: 20px;
    text-align: center;
    border: 1px solid var(--shl-border);
    box-shadow: 0 2px 6px rgba(0,59,113,0.05);
  }
  .stat-card .val {
    font-size: 2rem;
    font-weight: 800;
    color: var(--shl-blue);
    line-height: 1;
  }
  .stat-card .label {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 4px;
  }
  footer {
    text-align: center;
    padding: 20px;
    font-size: 0.8rem;
    color: #94A3B8;
  }
</style>
</head>
<body>
<header>
  <div>
    <div class="logo">SHL <span>Recommend</span></div>
    <div style="font-size:0.75rem; opacity:0.7; margin-top:2px;">Assessment Recommendation Engine</div>
  </div>
  <div class="tagline">Powered by RAG + Semantic Search</div>
</header>

<div class="container">
  <div class="stats-row">
    <div class="stat-card">
      <div class="val" id="catalogCount">126+</div>
      <div class="label">Assessments Indexed</div>
    </div>
    <div class="stat-card">
      <div class="val">TF-IDF</div>
      <div class="label">Retrieval Engine</div>
    </div>
    <div class="stat-card">
      <div class="val">39%</div>
      <div class="label">Baseline Recall@10</div>
    </div>
    <div class="stat-card">
      <div class="val">43%</div>
      <div class="label">Optimized Recall@10</div>
    </div>
  </div>

  <div class="search-card">
    <h2>🎯 Find Relevant Assessments</h2>
    <p>Enter a job description, natural language query, or paste a JD text to get recommended SHL assessments.</p>
    <div class="input-group">
      <textarea id="queryInput" placeholder="Example: I am hiring for Java developers who can also collaborate effectively with business teams. Looking for an assessment that can be completed in 40 minutes."></textarea>
      <div class="btn-row">
        <button class="submit-btn" onclick="getRecommendations()" id="submitBtn">
          <span>🔍</span> Get Recommendations
        </button>
        <span style="font-size:0.82rem; color:#94A3B8;">Returns 5–10 most relevant assessments</span>
      </div>
    </div>
    <div style="margin-top:14px;">
      <div style="font-size:0.8rem; color:#64748B; margin-bottom:6px;">Quick examples:</div>
      <div class="example-btns">
        <button class="example-btn" onclick="setExample(0)">Java Developer + Collaboration</button>
        <button class="example-btn" onclick="setExample(1)">Python / SQL / JavaScript</button>
        <button class="example-btn" onclick="setExample(2)">Analyst – Cognitive + Personality</button>
        <button class="example-btn" onclick="setExample(3)">Graduate Sales Role</button>
        <button class="example-btn" onclick="setExample(4)">Senior Data Analyst</button>
      </div>
    </div>
  </div>

  <div class="loading" id="loading">
    <div class="spinner"></div>
    <div>Finding best matching assessments...</div>
  </div>
  <div class="error-msg" id="errorMsg"></div>

  <div class="results-section" id="results" style="display:none;">
    <div class="results-header">
      <h3>Recommended Assessments</h3>
      <span class="badge" id="resultCount">0</span>
    </div>
    <div class="results-table-wrap">
      <table>
        <thead>
          <tr>
            <th>#</th>
            <th>Assessment Name</th>
            <th>Description</th>
            <th>Test Type</th>
            <th>Duration</th>
            <th>Remote</th>
            <th>Adaptive</th>
          </tr>
        </thead>
        <tbody id="resultsBody"></tbody>
      </table>
    </div>
  </div>
</div>

<footer>SHL Assessment Recommendation Engine &mdash; Built for SHL GenAI Internship Assessment</footer>

<script>
const EXAMPLES = [
  "I am hiring for Java developers who can also collaborate effectively with my business teams. Looking for an assessment that can be completed in 40 minutes.",
  "Looking to hire mid-level professionals who are proficient in Python, SQL and JavaScript. Need an assessment package that can test all skills with max duration of 60 minutes.",
  "I am hiring for an analyst and wants applications to screen using Cognitive and personality tests, what options are available within 45 mins.",
  "I am looking for new graduates in my sales team, suggest a 30 min long assessment.",
  "I want to hire a Senior Data Analyst with 5 years of experience and expertise in SQL, Excel and Python."
];

function setExample(i) {
  document.getElementById('queryInput').value = EXAMPLES[i];
}

function getTypeClass(type) {
  const map = {
    'Knowledge & Skills': 'knowledge',
    'Ability & Aptitude': 'ability',
    'Personality & Behavior': 'personality',
    'Personality & Behaviour': 'personality',
    'Competencies': 'competencies',
    'Biodata & Situational Judgement': 'biodata',
    'Development & 360': 'development',
    'Simulations': 'simulations',
    'Assessment Exercises': 'exercises',
  };
  return map[type] || '';
}

async function getRecommendations() {
  const query = document.getElementById('queryInput').value.trim();
  if (!query) {
    alert('Please enter a query or job description.');
    return;
  }

  const btn = document.getElementById('submitBtn');
  const loading = document.getElementById('loading');
  const results = document.getElementById('results');
  const errDiv = document.getElementById('errorMsg');
  const tbody = document.getElementById('resultsBody');

  btn.disabled = true;
  loading.style.display = 'block';
  results.style.display = 'none';
  errDiv.style.display = 'none';
  tbody.innerHTML = '';

  try {
    const resp = await fetch('/recommend', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({query})
    });
    const data = await resp.json();

    if (!resp.ok) throw new Error(data.error || 'Request failed');

    const assessments = data.recommended_assessments || [];
    document.getElementById('resultCount').textContent = assessments.length;

    assessments.forEach((a, i) => {
      const types = (a.test_type || []).map(t =>
        `<span class="type-pill ${getTypeClass(t)}">${t}</span>`
      ).join('');

      const remote = a.remote_support === 'Yes'
        ? '<span class="yes-badge">Yes</span>'
        : '<span class="no-badge">No</span>';
      const adaptive = a.adaptive_support === 'Yes'
        ? '<span class="yes-badge">Yes</span>'
        : '<span class="no-badge">No</span>';

      tbody.innerHTML += `
        <tr>
          <td style="color:#94A3B8;font-weight:600;">${i+1}</td>
          <td class="name-cell">
            <a href="${a.url}" target="_blank">${a.name}</a>
          </td>
          <td class="desc-cell">${(a.description || '').substring(0, 150)}${(a.description||'').length > 150 ? '…' : ''}</td>
          <td>${types}</td>
          <td><span class="dur-badge">⏱ ${a.duration} min</span></td>
          <td>${remote}</td>
          <td>${adaptive}</td>
        </tr>`;
    });

    results.style.display = 'block';
  } catch (e) {
    errDiv.textContent = '⚠️ Error: ' + e.message;
    errDiv.style.display = 'block';
  } finally {
    btn.disabled = false;
    loading.style.display = 'none';
  }
}

document.getElementById('queryInput').addEventListener('keydown', (e) => {
  if (e.ctrlKey && e.key === 'Enter') getRecommendations();
});
</script>
</body>
</html>
"""


# ─────────────────────────────────────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    """Serve the web frontend."""
    return render_template_string(FRONTEND_HTML)


@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint.
    GET /health -> {"status": "healthy"}
    """
    return jsonify({"status": "healthy"}), 200


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    Assessment recommendation endpoint.
    POST /recommend
    Body: {"query": "..."}
    Response: {"recommended_assessments": [...]}
    """
    try:
        body = request.get_json(force=True)
        if not body:
            return jsonify({"error": "Request body must be JSON"}), 400

        query = body.get("query", "").strip()
        if not query:
            return jsonify({"error": "Field 'query' is required and must be non-empty"}), 400

        # Handle URL input — fetch page content
        if query.startswith("http://") or query.startswith("https://"):
            try:
                resp = requests.get(query, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
                from bs4 import BeautifulSoup
                soup = BeautifulSoup(resp.text, "html.parser")
                # Extract text from page
                for tag in soup(["script", "style", "nav", "footer"]):
                    tag.decompose()
                query = soup.get_text(separator=" ", strip=True)[:3000]
            except Exception as e:
                return jsonify({"error": f"Failed to fetch URL: {str(e)}"}), 400

        results = recommender.recommend(query, top_k=10)

        # Ensure min 1, max 10
        results = results[:10]

        # Format response exactly as specified
        formatted = []
        for a in results:
            formatted.append({
                "url": a.get("url", ""),
                "name": a.get("name", ""),
                "adaptive_support": a.get("adaptive_support", "No"),
                "description": a.get("description", ""),
                "duration": int(a.get("duration", 0)),
                "remote_support": a.get("remote_support", "No"),
                "test_type": a.get("test_type", []),
            })

        return jsonify({"recommended_assessments": formatted}), 200

    except Exception as e:
        return jsonify({"error": f"Internal server error: {str(e)}"}), 500


if __name__ == "__main__":
    print("[API] Starting SHL Assessment Recommendation API...")
    print("[API] Endpoints: GET /health, POST /recommend, GET /")
    app.run(host="0.0.0.0", port=8000, debug=False)
