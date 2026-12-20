/**
 * popup.js — Review Guard Popup Logic
 *
 * Runs in the extension popup context (not content script context).
 * Responsibilities:
 * 1. Check backend health on popup open and display status
 * 2. Read the review count from chrome.storage set by content.js
 * 3. Trigger analysis in the active tab via message passing
 *
 * WHY chrome.storage instead of direct DOM query: content.js runs in the
 * page context; the popup cannot call its functions directly, so we use
 * storage as a shared state channel.
 */

const HEALTH_URL = "https://review-guard-api.onrender.com/health";
const HEALTH_TIMEOUT_MS = 3000; // Fast timeout so the popup doesn't hang

const statusDot  = document.getElementById("status-dot");
const statusText = document.getElementById("status-text");
const modelBadge = document.getElementById("model-badge");
const reviewCountEl = document.getElementById("review-count");
const analyzeBtn = document.getElementById("analyze-btn");
const analyzeBtnText = document.getElementById("analyze-btn-text");

// ─── Health Check ─────────────────────────────────────────────────────────────

/**
 * Pings the Flask /health endpoint. Uses AbortController so the check
 * completes quickly even if the backend is completely unreachable.
 */
async function checkBackendHealth() {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), HEALTH_TIMEOUT_MS);

  try {
    const response = await fetch(HEALTH_URL, { signal: controller.signal });
    clearTimeout(timeoutId);

    if (response.ok) {
      const data = await response.json();
      statusDot.className = "status-dot online";
      statusText.textContent = "Backend Connected";

      if (data.model) {
        modelBadge.textContent = data.model.toUpperCase();
        modelBadge.style.display = "inline";
        modelBadge.style.color =
          data.model === "demo" ? "#FF9800" : "#4CAF50";
      }
    } else {
      setOfflineStatus();
    }
  } catch (_networkError) {
    clearTimeout(timeoutId);
    setOfflineStatus();
  }
}

function setOfflineStatus() {
  statusDot.className = "status-dot offline";
  statusText.textContent = "Backend Offline";
  analyzeBtn.disabled = true;
  analyzeBtn.title = "Start the Flask server: python backend/app.py";
}

// ─── Review Count ─────────────────────────────────────────────────────────────

/**
 * Reads the review count stored by content.js. Falls back to asking the
 * active tab directly via message if storage is stale.
 */
async function loadReviewCount() {
  // First try chrome.storage which content.js updates on each scan
  const stored = await chrome.storage.local.get(["reviewCount", "currentHost"]);

  if (stored.reviewCount !== undefined) {
    reviewCountEl.textContent = stored.reviewCount;
    return;
  }

  // Fallback: ask content script directly
  try {
    const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
    const response = await chrome.tabs.sendMessage(activeTab.id, { action: "getReviewCount" });
    if (response && response.count !== undefined) {
      reviewCountEl.textContent = response.count;
    } else {
      reviewCountEl.textContent = "0";
    }
  } catch (_messageError) {
    // Content script may not be injected on special pages (chrome://, etc.)
    reviewCountEl.textContent = "0";
    reviewCountEl.style.color = "#757575";
  }
}

// ─── Analyze Button ───────────────────────────────────────────────────────────

analyzeBtn.addEventListener("click", async () => {
  analyzeBtn.disabled = true;
  analyzeBtn.innerHTML = `<div class="spinner"></div><span>Starting…</span>`;

  try {
    const [activeTab] = await chrome.tabs.query({ active: true, currentWindow: true });
    await chrome.tabs.sendMessage(activeTab.id, { action: "triggerAnalysis" });
    // Close popup so the overlay is fully visible
    window.close();
  } catch (messageError) {
    analyzeBtnText.textContent = "Could not reach page";
    analyzeBtn.disabled = false;
    setTimeout(() => {
      analyzeBtn.innerHTML = `<span>🔍</span><span id="analyze-btn-text">Analyze This Page</span>`;
    }, 2000);
  }
});

// ─── Initialize ───────────────────────────────────────────────────────────────

checkBackendHealth();
loadReviewCount();
