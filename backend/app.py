"""
app.py — Review Guard Flask Backend

Entry point for the fake review detection API. Handles:
- Startup model loading with graceful fallback to demo mode
- CORS configuration so the Chrome extension can POST cross-origin
- Request logging for debugging and monitoring
- Two endpoints: /health and /analyze-reviews

WHY demo mode: The extension should be fully testable immediately after
cloning without waiting hours for model training. Demo mode uses heuristic
rules (capitalization, exclamation marks, phrase matching) that produce
realistic-looking results while the real model is being trained.
"""

import logging
import os
import time
from datetime import datetime

from flask import Flask, jsonify, request
from flask_cors import CORS

try:
    from .predictor import ReviewPredictor
except ImportError:
    from predictor import ReviewPredictor

# ─── Logging Setup ────────────────────────────────────────────────────────────
# Use a structured format with timestamps so each request can be traced.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─── App Init ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

# Allow all origins so the Chrome extension (which runs as a chrome-extension://
# origin) can reach the API without CORS errors.
CORS(app, resources={r"/*": {"origins": "*"}})

# ─── Model Loading ────────────────────────────────────────────────────────────
predictor = None

try:
    predictor = ReviewPredictor(model_type="auto")
    logger.info(f"Model loaded successfully — mode: {predictor.mode}")
except Exception as startup_error:
    logger.warning(f"Model load failed ({startup_error}). Starting in DEMO mode.")
    predictor = ReviewPredictor(model_type="demo")


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "name": "Review Guard API",
        "status": "ok",
        "endpoints": {
            "health": "GET /health",
            "analyze_reviews": {
                "method": "POST",
                "path": "/analyze-reviews",
                "content_type": "application/json",
                "body": {"reviews": ["Review text"], "site": "example.com"},
            },
        },
    })


@app.route("/health", methods=["GET"])
def health_check():
    """
    Returns the operational status of the backend and which model is active.
    The Chrome extension popup polls this endpoint on open to show the
    "Backend Connected / Offline" indicator.
    """
    return jsonify({
        "status": "ok",
        "model": predictor.mode if predictor else "unavailable",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat() + "Z",
    })


@app.route("/analyze-reviews", methods=["POST"])
def analyze_reviews():
    """
    Main inference endpoint.

    Expects:  { "reviews": [str, ...], "site": str }
    Returns:  { "results": [...], "summary": {...} }

    Each result dict contains label, confidence, is_fake, keywords,
    review_length, and credibility_score — matching the overlay rendering
    contract defined in overlay.js.
    """
    start_time = time.time()

    # ── Validate Input ───────────────────────────────────────────────
    if not request.is_json:
        return jsonify({"error": "Request must be JSON with Content-Type application/json"}), 400

    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Invalid JSON body"}), 400

    reviews = payload.get("reviews", [])
    site = payload.get("site", "unknown")

    if not isinstance(reviews, list):
        return jsonify({"error": "'reviews' must be a JSON array of strings"}), 400

    if len(reviews) == 0:
        return jsonify({"error": "No reviews provided"}), 400

    # Filter out empty or whitespace-only strings before running inference
    cleaned_reviews = [str(r).strip() for r in reviews if str(r).strip()]

    if len(cleaned_reviews) == 0:
        return jsonify({"error": "All provided reviews are empty"}), 400

    logger.info(
        f"[{datetime.utcnow().strftime('%H:%M:%S')}] Received {len(cleaned_reviews)} reviews "
        f"from site='{site}'"
    )

    # ── Run Inference ────────────────────────────────────────────────
    try:
        results = predictor.predict(cleaned_reviews)
    except Exception as inference_error:
        logger.error(f"Inference failed: {inference_error}", exc_info=True)
        return jsonify({"error": f"Model inference error: {str(inference_error)}"}), 500

    # ── Build Summary ────────────────────────────────────────────────
    total = len(results)
    fake_count = sum(1 for r in results if r["is_fake"])
    real_count = total - fake_count
    avg_confidence = (
        sum(r["confidence"] for r in results) / total if total > 0 else 0.0
    )

    summary = {
        "total": total,
        "fake_count": fake_count,
        "real_count": real_count,
        "fake_percentage": round((fake_count / total) * 100, 1) if total > 0 else 0.0,
        "avg_confidence": round(avg_confidence, 3),
        "processing_time_ms": round((time.time() - start_time) * 1000, 1),
    }

    logger.info(
        f"Analysis complete — {fake_count}/{total} fake "
        f"({summary['fake_percentage']}%) in {summary['processing_time_ms']}ms"
    )

    return jsonify({"results": results, "summary": summary})


# ─── Error Handlers ───────────────────────────────────────────────────────────

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found", "available": ["/health", "/analyze-reviews"]}), 404


@app.errorhandler(405)
def method_not_allowed(error):
    return jsonify({"error": "Method not allowed"}), 405


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logger.info("=" * 55)
    logger.info("  Review Guard Backend  —  http://localhost:5000")
    logger.info(f"  Active model mode: {predictor.mode.upper()}")
    logger.info("=" * 55)
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
