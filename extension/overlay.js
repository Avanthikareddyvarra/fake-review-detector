/**
 * overlay.js — Review Guard Full-Page Overlay
 *
 * Renders a slide-in panel that shows analysis results without modifying
 * the host page's own DOM. All overlay elements use a namespaced ID prefix
 * "rg-overlay-*" to avoid CSS/JS conflicts with the host page.
 *
 * WHY a separate overlay.js: Content scripts run in an isolated world,
 * but we inject overlay.js as a web-accessible resource so it loads into
 * the page context, allowing us to use CSS animations without CSP issues.
 */

(function () {
  "use strict";

  // ─── Spam Keyword Patterns ───────────────────────────────────────────────────
  // These are the patterns we highlight in red inside review text.
  // Includes exact phrases, word-boundary matches, and consecutive CAPS.
  const SPAM_PATTERNS = [
    /\bfake\b/gi,
    /\bpaid\b/gi,
    /\bsponsored\b/gi,
    /click here/gi,
    /buy now/gi,
    /\bfree\b/gi,
    /!!!+/g,
    /\b[A-Z]{4,}\b/g, // Any word in ALL CAPS longer than 3 chars
  ];

  // ─── Keyword Highlighting ────────────────────────────────────────────────────

  /**
   * Wraps matched spam keywords in a <strong> tag with red color.
   * We operate on the text content, not innerHTML, to avoid XSS
   * from review text that may contain malicious HTML.
   */
  function highlightSpamKeywords(rawText) {
    // Escape HTML entities first to prevent injection
    const escaped = rawText
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

    let highlighted = escaped;
    for (const pattern of SPAM_PATTERNS) {
      highlighted = highlighted.replace(
        pattern,
        (match) =>
          `<strong style="color:#E53935;font-weight:700;">${match}</strong>`
      );
    }
    return highlighted;
  }

  // ─── Circular Progress Ring ─────────────────────────────────────────────────

  /**
   * Creates an SVG circular progress ring for the fake percentage indicator.
   * Using SVG stroke-dashoffset is more performant than canvas for small rings.
   */
  function createCircularRing(percentage, size = 80) {
    const radius = (size - 10) / 2;
    const circumference = 2 * Math.PI * radius;
    const dashOffset = circumference - (percentage / 100) * circumference;
    const color = percentage > 60 ? "#E53935" : percentage > 30 ? "#FF9800" : "#4CAF50";

    return `
      <svg width="${size}" height="${size}" viewBox="0 0 ${size} ${size}" style="transform:rotate(-90deg)">
        <circle cx="${size / 2}" cy="${size / 2}" r="${radius}"
          fill="none" stroke="#2a2a3e" stroke-width="8"/>
        <circle cx="${size / 2}" cy="${size / 2}" r="${radius}"
          fill="none" stroke="${color}" stroke-width="8"
          stroke-dasharray="${circumference}"
          stroke-dashoffset="${dashOffset}"
          stroke-linecap="round"
          style="transition:stroke-dashoffset 1s ease"/>
      </svg>
      <div style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);
        font-size:16px;font-weight:700;color:${color};">${Math.round(percentage)}%</div>
    `;
  }

  // ─── Review Card Builders ────────────────────────────────────────────────────

  /**
   * Builds the HTML for a single review card in the "All Reviews" panel.
   * Fake cards get a red left border and a "FAKE" badge.
   */
  function buildAllReviewCard(result, index) {
    const isFake = result.is_fake;
    const highlightedText = highlightSpamKeywords(result.text);
    const confidencePct = Math.round((result.confidence || 0.5) * 100);

    const cardStyle = isFake
      ? `border-left:4px solid #E53935;background:rgba(229,57,53,0.08);`
      : `border-left:4px solid #4CAF50;background:rgba(76,175,80,0.05);`;

    const badge = isFake
      ? `<span style="position:absolute;top:10px;right:12px;background:#E53935;
           color:#fff;font-size:10px;font-weight:700;padding:3px 8px;border-radius:20px;
           letter-spacing:1px;">FAKE</span>`
      : `<span style="position:absolute;top:10px;right:12px;background:#4CAF50;
           color:#fff;font-size:10px;font-weight:700;padding:3px 8px;border-radius:20px;
           letter-spacing:1px;">REAL</span>`;

    const keywordsList =
      result.keywords && result.keywords.length > 0
        ? `<div style="margin-top:8px;display:flex;flex-wrap:wrap;gap:4px;">
            ${result.keywords
              .map(
                (kw) =>
                  `<span style="background:rgba(229,57,53,0.15);color:#E57373;
                    font-size:11px;padding:2px 7px;border-radius:12px;">${kw}</span>`
              )
              .join("")}
           </div>`
        : "";

    return `
      <div class="rg-card" style="position:relative;${cardStyle}border-radius:10px;
        padding:16px 16px 12px;margin-bottom:12px;transition:box-shadow 0.2s;">
        ${badge}
        <p style="margin:0 0 8px;font-size:14px;line-height:1.6;color:#e0e0e0;
          padding-right:56px;">${highlightedText}</p>
        <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
          <span style="font-size:12px;color:#9e9e9e;">Confidence: ${confidencePct}%</span>
          <span style="font-size:12px;color:#9e9e9e;">Length: ${result.review_length || result.text.length} chars</span>
          <span style="font-size:12px;color:#9e9e9e;">Credibility: ${result.credibility_score || "—"}/100</span>
        </div>
        ${keywordsList}
      </div>
    `;
  }

  /**
   * Builds the HTML for a genuine (real) review card in the right panel.
   * Shows a confidence progress bar for additional visual feedback.
   */
  function buildGenuineCard(result) {
    const highlightedText = highlightSpamKeywords(result.text);
    const confidencePct = Math.round((result.confidence || 0.5) * 100);

    return `
      <div class="rg-card" style="border-left:4px solid #4CAF50;
        background:rgba(76,175,80,0.08);border-radius:10px;
        padding:16px;margin-bottom:12px;">
        <p style="margin:0 0 10px;font-size:14px;line-height:1.6;color:#e0e0e0;">
          ${highlightedText}
        </p>
        <div style="font-size:11px;color:#81C784;margin-bottom:4px;">
          Authenticity: ${confidencePct}%
        </div>
        <div style="background:rgba(255,255,255,0.1);border-radius:6px;height:5px;overflow:hidden;">
          <div style="height:100%;width:${confidencePct}%;background:linear-gradient(90deg,#4CAF50,#81C784);
            border-radius:6px;transition:width 0.8s ease;"></div>
        </div>
      </div>
    `;
  }

  // ─── Main Overlay Renderer ───────────────────────────────────────────────────

  /**
   * The globally-exposed function called by content.js after the API responds.
   * Creates the entire overlay DOM tree and appends it to document.body.
   * All elements use position:fixed or position:absolute to float above
   * the host page without reflow.
   */
  window.renderReviewOverlay = function (results, summary) {
    // Remove any existing overlay before creating a new one
    const existingOverlay = document.getElementById("rg-overlay-root");
    if (existingOverlay) existingOverlay.remove();

    const fakeResults = results.filter((r) => r.is_fake);
    const realResults = results.filter((r) => !r.is_fake);
    const fakePercentage = summary ? summary.fake_percentage : 0;

    // ── Backdrop ──────────────────────────────────────────────────────
    const backdrop = document.createElement("div");
    backdrop.id = "rg-overlay-root";
    Object.assign(backdrop.style, {
      position: "fixed",
      inset: "0",
      zIndex: "2147483646",
      background: "rgba(0,0,0,0.75)",
      backdropFilter: "blur(4px)",
      display: "flex",
      justifyContent: "flex-end",
      fontFamily: "'Segoe UI', system-ui, sans-serif",
    });

    // ── Slide-in Panel ────────────────────────────────────────────────
    const panel = document.createElement("div");
    panel.id = "rg-main-panel";
    Object.assign(panel.style, {
      width: "min(92vw, 1050px)",
      height: "100vh",
      background: "#12121f",
      display: "flex",
      flexDirection: "column",
      transform: "translateX(100%)",
      transition: "transform 0.35s cubic-bezier(0.4,0,0.2,1)",
      overflow: "hidden",
    });

    // ── Header ─────────────────────────────────────────────────────────
    const header = document.createElement("div");
    header.innerHTML = `
      <div id="rg-header" style="background:linear-gradient(135deg,#1a1a2e,#16213e);
        padding:20px 24px;display:flex;align-items:center;flex-wrap:wrap;gap:16px;
        border-bottom:1px solid rgba(255,255,255,0.08);">
        <div style="display:flex;align-items:center;gap:10px;flex:1;">
          <span style="font-size:26px;">🛡️</span>
          <div>
            <div style="color:#fff;font-weight:700;font-size:18px;">Review Guard</div>
            <div style="color:#9e9e9e;font-size:12px;">Fake Review Detector</div>
          </div>
        </div>
        <div style="display:flex;align-items:center;gap:20px;flex-wrap:wrap;">
          <div style="text-align:center;">
            <div style="color:#fff;font-size:22px;font-weight:700;">${summary ? summary.total : results.length}</div>
            <div style="color:#9e9e9e;font-size:11px;">Analyzed</div>
          </div>
          <div style="text-align:center;">
            <div style="color:#E53935;font-size:22px;font-weight:700;">${fakeResults.length}</div>
            <div style="color:#9e9e9e;font-size:11px;">Fake</div>
          </div>
          <div style="position:relative;width:80px;height:80px;display:flex;
            align-items:center;justify-content:center;">
            ${createCircularRing(fakePercentage)}
          </div>
          <div style="display:flex;align-items:center;gap:8px;background:rgba(255,255,255,0.06);
            padding:8px 14px;border-radius:30px;">
            <span style="color:#9e9e9e;font-size:13px;">Show Fakes</span>
            <div id="rg-toggle" style="width:40px;height:22px;background:#E53935;border-radius:20px;
              position:relative;cursor:pointer;transition:background 0.3s;">
              <div id="rg-toggle-knob" style="position:absolute;top:3px;right:3px;
                width:16px;height:16px;background:#fff;border-radius:50%;
                transition:transform 0.3s;"></div>
            </div>
          </div>
          <button id="rg-close-btn" style="background:rgba(255,255,255,0.08);border:none;
            color:#fff;font-size:20px;width:38px;height:38px;border-radius:50%;
            cursor:pointer;display:flex;align-items:center;justify-content:center;
            transition:background 0.2s;">×</button>
        </div>
      </div>
    `;
    panel.appendChild(header);

    // ── Two-Column Body ───────────────────────────────────────────────
    const body = document.createElement("div");
    Object.assign(body.style, {
      display: "flex",
      flex: "1",
      overflow: "hidden",
    });

    // Left: All Reviews
    const leftPanel = document.createElement("div");
    leftPanel.id = "rg-left-panel";
    Object.assign(leftPanel.style, {
      flex: "1",
      overflowY: "auto",
      padding: "20px",
      borderRight: "1px solid rgba(255,255,255,0.08)",
    });
    leftPanel.innerHTML = `
      <h3 style="margin:0 0 16px;color:#fff;font-size:15px;font-weight:600;
        display:flex;align-items:center;gap:8px;">
        <span>📋</span> All Reviews
        <span style="margin-left:auto;background:rgba(255,255,255,0.1);
          color:#ccc;font-size:12px;padding:2px 10px;border-radius:12px;">
          ${results.length}
        </span>
      </h3>
      <div id="rg-all-reviews-list">
        ${results.map((r, i) => buildAllReviewCard(r, i)).join("")}
      </div>
    `;

    // Right: Genuine Reviews
    const rightPanel = document.createElement("div");
    rightPanel.id = "rg-right-panel";
    Object.assign(rightPanel.style, {
      flex: "1",
      overflowY: "auto",
      padding: "20px",
    });
    rightPanel.innerHTML = `
      <h3 style="margin:0 0 16px;color:#fff;font-size:15px;font-weight:600;
        display:flex;align-items:center;gap:8px;">
        <span>✅</span> Genuine Reviews Only
        <span style="margin-left:auto;background:rgba(76,175,80,0.2);
          color:#81C784;font-size:12px;padding:2px 10px;border-radius:12px;">
          ${realResults.length}
        </span>
      </h3>
      ${
        realResults.length === 0
          ? `<div style="color:#9e9e9e;text-align:center;padding:40px 0;">
               No genuine reviews detected
             </div>`
          : realResults.map(buildGenuineCard).join("")
      }
    `;

    body.appendChild(leftPanel);
    body.appendChild(rightPanel);
    panel.appendChild(body);
    backdrop.appendChild(panel);
    document.body.appendChild(backdrop);

    // ── Slide-in Animation ────────────────────────────────────────────
    requestAnimationFrame(() => {
      panel.style.transform = "translateX(0)";
    });

    // ── Close Handlers ────────────────────────────────────────────────
    document.getElementById("rg-close-btn").addEventListener("click", () => {
      panel.style.transform = "translateX(100%)";
      setTimeout(() => backdrop.remove(), 350);
    });

    backdrop.addEventListener("click", (e) => {
      // Close only if clicking directly on the backdrop, not the panel
      if (e.target === backdrop) {
        panel.style.transform = "translateX(100%)";
        setTimeout(() => backdrop.remove(), 350);
      }
    });

    // ── Toggle Fake/Hide ──────────────────────────────────────────────
    let showFakes = true;
    const toggleEl = document.getElementById("rg-toggle");
    const toggleKnob = document.getElementById("rg-toggle-knob");

    toggleEl.addEventListener("click", () => {
      showFakes = !showFakes;
      // Update visual toggle state
      toggleEl.style.background = showFakes ? "#E53935" : "#555";
      toggleKnob.style.transform = showFakes ? "translateX(0)" : "translateX(-18px)";

      // Show or hide fake cards in the left panel
      const allCards = document.querySelectorAll(".rg-card");
      allCards.forEach((card) => {
        const isFakeCard = card.querySelector("[style*='FAKE']") !== null ||
          card.innerHTML.includes("border-left:4px solid #E53935");
        // We rely on the card having the red border-left to identify fake cards
      });

      // Re-render left panel based on toggle state
      const reviewsList = document.getElementById("rg-all-reviews-list");
      if (reviewsList) {
        const filteredResults = showFakes ? results : realResults;
        reviewsList.innerHTML = filteredResults
          .map((r, i) => buildAllReviewCard(r, i))
          .join("");
      }
    });

    // ── Responsive: Stack on small screens ───────────────────────────
    const mediaQuery = window.matchMedia("(max-width: 768px)");
    const handleMediaChange = (e) => {
      if (e.matches) {
        body.style.flexDirection = "column";
        leftPanel.style.borderRight = "none";
        leftPanel.style.borderBottom = "1px solid rgba(255,255,255,0.08)";
      } else {
        body.style.flexDirection = "row";
        leftPanel.style.borderRight = "1px solid rgba(255,255,255,0.08)";
        leftPanel.style.borderBottom = "none";
      }
    };
    mediaQuery.addEventListener("change", handleMediaChange);
    handleMediaChange(mediaQuery);
  };
})();
