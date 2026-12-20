/**
 * content.js - Review Guard Content Script
 *
 * Injected after overlay.js (see manifest.json order), so renderReviewOverlay
 * is always defined in the same isolated world when this file runs.
 *
 * WHY both files are content_scripts: Chrome MV3 content scripts run in an
 * isolated world. Declaring both in manifest.json keeps them in the same
 * isolated context so overlay.js functions are directly callable from here.
 */

(function () {
  "use strict";

  const BACKEND_URL        = "https://review-guard-api.onrender.com";
  const ANALYZE_ENDPOINT   = BACKEND_URL + "/analyze-reviews";
  const REQUEST_TIMEOUT_MS = 30000;
  // Increase min length to avoid picking up nav links and short UI text
  const MIN_REVIEW_LENGTH  = 60; 
  
  var floatingButton         = null;
  var detectedReviewElements = [];
  var isAnalyzing            = false;
  var buttonInjected         = false;

  // ---------------------------------------------------------------------------
  // Universal Screen Content Analyzer
  // ---------------------------------------------------------------------------

  function extractCleanText(el) {
      return (el.innerText || el.textContent || "").trim();
  }

  function findReviewElements() {
    var results = [];
    var foundTexts = new Set();
    
    // We want to grab any significant block of text on the screen.
    // We scan all elements to find text nodes that look like reviews/articles.
    var elements = document.body.getElementsByTagName("*");

    for (var i = 0; i < elements.length; i++) {
        var el = elements[i];
        var tag = el.tagName ? el.tagName.toUpperCase() : "";

        // Completely ignore non-content elements
        if (tag === "SCRIPT" || tag === "STYLE" || tag === "NOSCRIPT" || 
            tag === "NAV" || tag === "HEADER" || tag === "FOOTER" || 
            tag === "BUTTON" || tag === "INPUT" || tag === "FORM") {
            continue;
        }

        // We only want LEAF elements (or elements where the text is directly inside them)
        // to avoid grabbing an entire page's text as a single string.
        var hasBlockChildren = false;
        for (var c = 0; c < el.children.length; c++) {
            var cTag = el.children[c].tagName ? el.children[c].tagName.toUpperCase() : "";
            // If the element contains other block elements, it's a wrapper, skip it
            if (["DIV", "P", "SECTION", "ARTICLE", "UL"].includes(cTag)) {
                hasBlockChildren = true;
                break;
            }
        }
        
        if (hasBlockChildren) continue;

        // Try extracting text
        var text = extractCleanText(el);
        var wordCount = text.split(/\s+/).length;

        // CRITERIA FOR CONTENT: At least 100 characters and 15 words.
        // This ensures we grab real paragraphs (reviews/articles) and ignore
        // UI elements, titles, dates, or tiny sidebar text.
        if (text.length >= 100 && wordCount >= 15) {
            
            // To be extra safe, ensure the text doesn't look like a giant block of code
            // or an extremely massive page wrapper (cap at 3000 chars)
            if (text.length <= 3000 && !foundTexts.has(text)) {
                
                // Exclude elements that are hidden from the screen
                var style = window.getComputedStyle(el);
                if (style.display !== "none" && style.visibility !== "hidden") {
                    foundTexts.add(text);
                    results.push(el);
                }
            }
        }
    }

    return results;
  }

  // ---------------------------------------------------------------------------
  // Floating Button
  // ---------------------------------------------------------------------------

  function injectFloatingButton() {
    if (buttonInjected || document.getElementById("rg-float-btn")) return;

    floatingButton = document.createElement("button");
    floatingButton.id = "rg-float-btn";
    floatingButton.innerHTML = "<span>🛡️</span><span id='rg-btn-label'>Check Reviews</span>";

    var s = floatingButton.style;
    s.position     = "fixed";
    s.bottom       = "24px";
    s.right        = "24px";
    s.zIndex       = "2147483647";
    s.padding      = "13px 22px";
    s.borderRadius = "50px";
    s.border       = "none";
    s.background   = "linear-gradient(135deg,#E53935,#B71C1C)";
    s.color        = "#fff";
    s.fontWeight   = "600";
    s.fontSize     = "15px";
    s.fontFamily   = "'Segoe UI',system-ui,sans-serif";
    s.cursor       = "pointer";
    s.display      = "flex";
    s.alignItems   = "center";
    s.gap          = "8px";
    s.boxShadow    = "0 4px 20px rgba(229,57,53,0.5)";
    s.transition   = "transform 0.2s ease,box-shadow 0.2s ease";
    s.outline      = "none";
    s.userSelect   = "none";

    floatingButton.addEventListener("mouseenter", function () {
      floatingButton.style.transform = "scale(1.06)";
      floatingButton.style.boxShadow = "0 6px 28px rgba(229,57,53,0.7)";
    });
    floatingButton.addEventListener("mouseleave", function () {
      floatingButton.style.transform = "scale(1)";
      floatingButton.style.boxShadow = "0 4px 20px rgba(229,57,53,0.5)";
    });

    floatingButton.addEventListener("click", handleAnalyzeClick);
    document.body.appendChild(floatingButton);
    buttonInjected = true;
  }

  function activatePulse() {
    if (!floatingButton) return;
    if (!document.getElementById("rg-pulse-style")) {
      var styleEl = document.createElement("style");
      styleEl.id = "rg-pulse-style";
      styleEl.textContent =
        "@keyframes rg-pulse{0%{box-shadow:0 0 0 0 rgba(229,57,53,0.7)}" +
        "70%{box-shadow:0 0 0 14px rgba(229,57,53,0)}100%{box-shadow:0 0 0 0 rgba(229,57,53,0)}}";
      document.head.appendChild(styleEl);
    }
    floatingButton.style.animation = "rg-pulse 2s infinite";
  }

  // ---------------------------------------------------------------------------
  // Toast
  // ---------------------------------------------------------------------------

  function showToast(message, isError) {
    if (isError === undefined) isError = true;
    var old = document.getElementById("rg-toast");
    if (old) old.remove();

    var toast = document.createElement("div");
    toast.id = "rg-toast";
    toast.textContent = message;
    var ts = toast.style;
    ts.position     = "fixed";
    ts.bottom       = "88px";
    ts.right        = "24px";
    ts.zIndex       = "2147483647";
    ts.padding      = "12px 18px";
    ts.borderRadius = "10px";
    ts.background   = isError ? "#B71C1C" : "#1B5E20";
    ts.color        = "#fff";
    ts.fontFamily   = "'Segoe UI',system-ui,sans-serif";
    ts.fontSize     = "13px";
    ts.maxWidth     = "320px";
    ts.boxShadow    = "0 4px 16px rgba(0,0,0,0.35)";
    ts.opacity      = "1";
    ts.transition   = "opacity 0.4s ease";
    document.body.appendChild(toast);
    setTimeout(function () {
      toast.style.opacity = "0";
      setTimeout(function () { toast.remove(); }, 400);
    }, 5000);
  }

  // ---------------------------------------------------------------------------
  // Button Loading State
  // ---------------------------------------------------------------------------

  function setButtonLoading(loading) {
    if (!floatingButton) return;
    var label = document.getElementById("rg-btn-label");
    if (loading) {
      if (label) label.textContent = "Analyzing...";
      floatingButton.disabled = true;
      floatingButton.style.opacity = "0.8";
      floatingButton.style.animation = "none";
    } else {
      if (label) label.textContent = "Check Reviews";
      floatingButton.disabled = false;
      floatingButton.style.opacity = "1";
    }
  }

  // ---------------------------------------------------------------------------
  // Main Click Handler
  // ---------------------------------------------------------------------------

  function handleAnalyzeClick() {
    if (isAnalyzing) return;
    isAnalyzing = true;
    setButtonLoading(true);

    detectedReviewElements = findReviewElements();

    if (detectedReviewElements.length === 0) {
      showToast("No reviews found on this page. Scroll down to load reviews first.", false);
      setButtonLoading(false);
      isAnalyzing = false;
      return;
    }

    // Extract only the clean body text of each review
    var reviewTexts = detectedReviewElements.map(function (el) {
      return extractCleanText(el).substring(0, 1000);
    });

    // Filter out blank/near-blank entries that slipped through
    reviewTexts = reviewTexts.filter(function (t) {
      return t.trim().length > MIN_REVIEW_LENGTH;
    });

    if (reviewTexts.length === 0) {
      showToast("Could not extract review text. Try a different page.", false);
      setButtonLoading(false);
      isAnalyzing = false;
      return;
    }

    var controller = new AbortController();
    var timeoutId  = setTimeout(function () { controller.abort(); }, REQUEST_TIMEOUT_MS);

    fetch(ANALYZE_ENDPOINT, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ reviews: reviewTexts, site: window.location.hostname }),
      signal:  controller.signal,
    })
    .then(function (response) {
      clearTimeout(timeoutId);
      if (!response.ok) {
        return response.json().catch(function () { return {}; }).then(function (errData) {
          throw new Error(errData.error || "HTTP " + response.status);
        });
      }
      return response.json();
    })
    .then(function (data) {
      // renderReviewOverlay is defined in overlay.js loaded before this script
      if (typeof renderReviewOverlay === "function") {
        renderReviewOverlay(data.results, data.summary);
      } else {
        showToast("Overlay not ready. Reload the page and try again.");
      }
    })
    .catch(function (fetchError) {
      clearTimeout(timeoutId);
      if (fetchError.name === "AbortError") {
        showToast("Request timed out after 30s. The model may be slow.");
      } else if (
        fetchError.message.indexOf("Failed to fetch") !== -1 ||
        fetchError.message.indexOf("Load failed") !== -1 ||
        fetchError.message.indexOf("NetworkError") !== -1
      ) {
        showToast("Backend not running. Start it: python backend/app.py");
      } else {
        showToast("Error: " + fetchError.message);
      }
    })
    .finally(function () {
      setButtonLoading(false);
      isAnalyzing = false;
    });
  }

  // ---------------------------------------------------------------------------
  // MutationObserver -- watches for dynamically loaded reviews
  // ---------------------------------------------------------------------------

  function startObserver() {
    var debounceTimer = null;
    var observer = new MutationObserver(function () {
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(function () {
        var found = findReviewElements();
        if (found.length > 0) {
          detectedReviewElements = found;
          try {
            chrome.storage.local.set({
              reviewCount: found.length,
              currentHost: window.location.hostname,
            });
          } catch (e) {}
          activatePulse();
        }
      }, 600);
    });
    observer.observe(document.body, { childList: true, subtree: true });
  }

  // ---------------------------------------------------------------------------
  // Initialization
  // ---------------------------------------------------------------------------

  function init() {
    injectFloatingButton();

    detectedReviewElements = findReviewElements();
    if (detectedReviewElements.length > 0) {
      activatePulse();
      try {
        chrome.storage.local.set({
          reviewCount: detectedReviewElements.length,
          currentHost: window.location.hostname,
        });
      } catch (e) {}
    }

    startObserver();
  }

  if (document.body) {
    init();
  } else {
    document.addEventListener("DOMContentLoaded", init);
  }

  // Message bridge for popup.js
  chrome.runtime.onMessage.addListener(function (message, _sender, sendResponse) {
    if (message.action === "triggerAnalysis") {
      handleAnalyzeClick();
      sendResponse({ triggered: true });
    } else if (message.action === "getReviewCount") {
      sendResponse({ count: detectedReviewElements.length });
    }
    return true;
  });

})();
