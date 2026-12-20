/* Client-side interactivity for tabs, district search, and Fair vs Raw ranking toggle (no external APIs) */
document.addEventListener("DOMContentLoaded", function () {
  var buttons = document.querySelectorAll(".tab-btn");
  var panels = document.querySelectorAll(".tab-panel");
  var initialTab = document.body.getAttribute("data-active-tab") || "overview";

  function activateTab(tabName) {
    buttons.forEach(function (btn) {
      btn.classList.toggle("active", btn.getAttribute("data-target") === tabName);
    });
    panels.forEach(function (panel) {
      panel.classList.toggle("active", panel.id === "tab-" + tabName);
    });
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activateTab(btn.getAttribute("data-target"));
    });
  });

  activateTab(initialTab);

  // Live district search filter
  var searchInput = document.getElementById("districtSearch");
  var tableBody = document.querySelector("#rankingTable tbody");
  if (searchInput && tableBody) {
    searchInput.addEventListener("input", function () {
      var q = searchInput.value.trim().toLowerCase();
      Array.from(tableBody.querySelectorAll("tr")).forEach(function (row) {
        var name = row.getAttribute("data-district") || "";
        row.style.display = name.indexOf(q) !== -1 ? "" : "none";
      });
    });
  }

  // Toggle between Fair Wilson Score Ranking and Naive Raw % Ranking
  var toggleBtn = document.getElementById("toggleRankMode");
  if (toggleBtn && tableBody) {
    toggleBtn.addEventListener("click", function () {
      var currentMode = toggleBtn.getAttribute("data-mode");
      var nextMode = currentMode === "fair" ? "raw" : "fair";
      toggleBtn.setAttribute("data-mode", nextMode);
      toggleBtn.textContent =
        nextMode === "fair" ? "Mode: Fair Wilson Ranking" : "Mode: Naive Raw % Ranking";

      var rows = Array.from(tableBody.querySelectorAll("tr"));
      rows.sort(function (a, b) {
        var key = nextMode === "fair" ? "data-fair" : "data-raw";
        return parseInt(a.getAttribute(key), 10) - parseInt(b.getAttribute(key), 10);
      });
      rows.forEach(function (r) {
        tableBody.appendChild(r);
      });
    });
  }
});
