function isValidURL(url) {
  try {
    if (!url.includes("://")) url = "http://" + url;
    const parsed = new URL(url);
    const domainRegex = /^[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$/;
    return domainRegex.test(parsed.hostname);
  } catch (e) {
    return false;
  }
}

function vtMatchText(vtResult, threshold = 3) {
  if (!vtResult || !vtResult.vt_checked) {
    return "No Match";
  }

  const malicious = vtResult.malicious || 0;
  const suspicious = vtResult.suspicious || 0;
  const totalDetections = malicious + suspicious;

  return totalDetections >= threshold
    ? "MATCH FOUND"
    : "No Match";
}

document.getElementById("checkBtn").addEventListener("click", () => {
  const urlInput = document.getElementById("urlInput").value.trim();
  const resultDiv = document.getElementById("result");

  if (!urlInput) {
    resultDiv.innerText = "Please enter a URL";
    resultDiv.style.background = "rgba(255,255,255,0.1)";
    resultDiv.style.color = "#99c0ff";
    resultDiv.style.fontSize = "13px";
    return;
  }

  if (!isValidURL(urlInput)) {
    resultDiv.innerText = "Please enter a valid URL";
    resultDiv.style.background = "rgba(255,255,255,0.1)";
    resultDiv.style.color = "#ffcc88";
    resultDiv.style.fontSize = "13px";
    return;
  }

  const dummyFeatures = Array(79).fill(0);
  if (!dummyFeatures || dummyFeatures.length === 0) {
    resultDiv.innerText = "No features to send";
    resultDiv.style.background = "rgba(255,255,255,0.1)";
    resultDiv.style.color = "#99c0ff";
    resultDiv.style.fontSize = "13px";
    return;
  }

  resultDiv.innerText = "Checking...";
  resultDiv.style.background = "rgba(255,255,255,0.1)";
  resultDiv.style.color = "#fff";
  resultDiv.style.fontSize = "14px";

  chrome.runtime.sendMessage(
    { type: "check_url", url: urlInput },
    (response) => {
      if (!response) {
        resultDiv.innerText = "Error: No response from server";
        resultDiv.style.background = "rgba(255,0,80,0.1)";
        resultDiv.style.color = "#ff7f8d";
        resultDiv.style.fontSize = "13px";
        return;
      }

      if (response.ok) {
        const verdict = response.result.verdict || "Unknown";
        const phishingProb = response.result.phishing_probability;
        const safeProb = response.result.safe_probability;
        const confidence = response.result.confidence;
        const riskLevel = response.result.risk_level || "Unknown";
        const expandedUrl = response.result.expanded_url || urlInput;

        const vtOriginal = response.result.virustotal?.original;
        const vtExpanded = response.result.virustotal?.expanded;
        
        const originalVTText = vtMatchText(vtOriginal);
        const expandedVTText = vtMatchText(vtExpanded);
        const vtOverride = response.result.vt_override || false;

        // Build display text
        let displayText = vtOverride ? "Phishing (Blacklist)" : verdict;
        let statusIcon = vtOverride ? "🛡️" : (verdict.toLowerCase() === "phishing" ? "⚠️" : "✓");
        
        // Determine colors based on verdict
        let bgColor, textColor, barColor;
        if (vtOverride || verdict.toLowerCase() === "phishing") {
          bgColor = "rgba(255,0,80,0.2)";
          textColor = "#ff4f6d";
          barColor = "#ff4f6d";
        } else {
          bgColor = "rgba(0,255,150,0.2)";
          textColor = "#00ffaa";
          barColor = "#00ffaa";
        }

        // Create visual bars
        const phishingBar = "█".repeat(Math.round(phishingProb / 5));
        const safeBar = "█".repeat(Math.round(safeProb / 5));
        const confidenceBar = "█".repeat(Math.round(confidence / 5));
        
        resultDiv.innerHTML =
          `<div style="font-size: 16px; font-weight: 700; margin-bottom: 12px; color: ${textColor};">` +
          `${statusIcon} ${displayText}` +
          `</div>` +
          `<div style="margin-bottom: 8px; color: ${textColor}; font-weight: 600;">Risk Level: ${riskLevel}</div>` +
          `<div style="margin-bottom: 14px;">` +
          `<div style="margin-bottom: 6px; color: ${textColor}; font-weight: 500;">Phishing: ${phishingProb}%</div>` +
          `<div style="background: rgba(255,255,255,0.1); height: 8px; border-radius: 4px; overflow: hidden; margin-bottom: 10px;">` +
          `<div style="background: ${barColor}; height: 100%; width: ${phishingProb}%; transition: width 0.3s ease;"></div>` +
          `</div>` +
          `<div style="margin-bottom: 6px; color: ${textColor}; font-weight: 500;">Safe: ${safeProb}%</div>` +
          `<div style="background: rgba(255,255,255,0.1); height: 8px; border-radius: 4px; overflow: hidden; margin-bottom: 10px;">` +
          `<div style="background: ${barColor}; height: 100%; width: ${safeProb}%; transition: width 0.3s ease;"></div>` +
          `</div>` +
          `<div style="margin-bottom: 6px; color: ${textColor}; font-weight: 500;">Confidence: ${confidence}%</div>` +
          `<div style="background: rgba(255,255,255,0.1); height: 8px; border-radius: 4px; overflow: hidden; margin-bottom: 12px;">` +
          `<div style="background: ${barColor}; height: 100%; width: ${confidence}%; transition: width 0.3s ease;"></div>` +
          `</div>` +
          `</div>` +
          `<div style="font-size: 13px; border-top: 1px solid rgba(255,255,255,0.2); padding-top: 10px; margin-top: 10px;">` +
          `<div style="color: ${textColor}; font-weight: 600; margin-bottom: 6px;">VirusTotal:</div>` +
          `<div style="margin-left: 12px; color: ${textColor}; font-size: 12px;">Original: ${originalVTText}</div>` +
          `<div style="margin-left: 12px; color: ${textColor}; font-size: 12px; margin-bottom: 10px;">Expanded: ${expandedVTText}</div>` +
          `<div style="color: ${textColor}; font-size: 11px; word-break: break-all; opacity: 0.8; margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,0.1);">${expandedUrl}</div>` +
          `</div>`;

        resultDiv.style.background = bgColor;
        resultDiv.style.color = textColor;
      } else {
        resultDiv.innerText = `Error: ${response.error}`;
        resultDiv.style.background = "rgba(255,0,80,0.1)";
        resultDiv.style.color = "#ff7f8d";
        resultDiv.style.fontSize = "13px";
      }
    }
  );
});

const toggleBtn = document.getElementById("toggleTooltipBtn");

chrome.storage.sync.get(["tooltipEnabled"], (data) => {
  let enabled;
  if (data.tooltipEnabled === undefined) {
    enabled = true;
    chrome.storage.sync.set({ tooltipEnabled: enabled });
  } else {
    enabled = data.tooltipEnabled;
  }
  updateToggleButton(enabled);
});

toggleBtn.addEventListener("click", () => {
  chrome.storage.sync.get(["tooltipEnabled"], (data) => {
    const newState = !data.tooltipEnabled;
    chrome.storage.sync.set({ tooltipEnabled: newState }, () => {
      updateToggleButton(newState);
    });
  });
});

function updateToggleButton(state) {
  if (state) {
    toggleBtn.textContent = "Tooltip: ON";
    toggleBtn.classList.add("on");
  } else {
    toggleBtn.textContent = "Tooltip: OFF";
    toggleBtn.classList.remove("on");
  }
}