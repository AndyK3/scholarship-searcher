const form = document.getElementById("search-form");
const queryInput = document.getElementById("q");
const gpaInput = document.getElementById("gpa");
const levelSelect = document.getElementById("level");
const majorInput = document.getElementById("major");
const minAmountSelect = document.getElementById("min-amount");
const hideExpiredBox = document.getElementById("hide-expired");
const sortSelect = document.getElementById("sort");
const resultsTitle = document.getElementById("results-title");
const resultsCount = document.getElementById("results-count");
const resultsList = document.getElementById("results-list");

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text == null ? "" : String(text);
  return div.innerHTML;
}

function formatAmount(s) {
  if (s.amount_max) {
    return "$" + Math.round(s.amount_max).toLocaleString("en-US");
  }
  return "Amount varies";
}

function formatDeadline(iso) {
  if (!iso) {
    return "Deadline: Not listed";
  }
  const [y, m, d] = iso.split("-").map(Number);
  const date = new Date(y, m - 1, d);
  return "Due " + date.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function renderCard(s) {
  const meta = [formatDeadline(s.deadline)];
  if (s.min_gpa != null) {
    meta.push("GPA " + s.min_gpa + "+");
  }
  if (s.education_level.length) {
    meta.push(s.education_level.join(" / "));
  }
  if (s.fields_of_study.length) {
    meta.push(s.fields_of_study.slice(0, 3).join(" · "));
  }
  const metaHtml = meta.map(escapeHtml).join('<span class="dot">·</span>');
  const url = s.url ? escapeHtml(s.url) : "#";

  return `
    <article class="card">
      <div class="card-top">
        <a class="card-title" href="${url}" target="_blank" rel="noopener">${escapeHtml(s.name)}</a>
        <span class="card-amount">${escapeHtml(formatAmount(s))}</span>
      </div>
      <div class="card-provider">${escapeHtml(s.provider || "Scholarship provider")}</div>
      <p class="card-description">${escapeHtml(s.description)}</p>
      <div class="card-meta">
        <span>${metaHtml}</span>
        ${s.url ? `<a href="${url}" target="_blank" rel="noopener">Scholarship website</a>` : ""}
      </div>
    </article>`;
}

async function runSearch() {
  const query = queryInput.value.trim();
  const params = new URLSearchParams();
  params.set("q", query);
  params.set("sort", sortSelect.value);
  params.set("hide_expired", hideExpiredBox.checked);
  if (gpaInput.value) params.set("gpa", gpaInput.value);
  if (levelSelect.value) params.set("level", levelSelect.value);
  if (majorInput.value.trim()) params.set("major", majorInput.value.trim());
  if (minAmountSelect.value) params.set("min_amount", minAmountSelect.value);

  resultsTitle.textContent = query ? `Results for "${query}"` : "Browse available scholarships.";
  resultsCount.textContent = "Searching...";

  try {
    const response = await fetch("/api/search?" + params.toString());
    if (!response.ok) {
      throw new Error("Request failed");
    }
    const data = await response.json();
    resultsCount.textContent = `Showing ${data.count} scholarship${data.count === 1 ? "" : "s"}`;
    resultsList.innerHTML = data.count
      ? data.results.map(renderCard).join("")
      : '<p class="empty">No scholarships match your search. Try a different term or fewer filters.</p>';
  } catch (err) {
    resultsCount.textContent = "";
    resultsList.innerHTML = '<p class="empty">Something went wrong while searching. Please try again.</p>';
  }
}

form.addEventListener("submit", (e) => {
  e.preventDefault();
  runSearch();
});

document.getElementById("apply-filters").addEventListener("click", runSearch);
sortSelect.addEventListener("change", runSearch);

document.getElementById("clear-filters").addEventListener("click", (e) => {
  e.preventDefault();
  gpaInput.value = "";
  levelSelect.value = "";
  majorInput.value = "";
  minAmountSelect.value = "";
  hideExpiredBox.checked = true;
  runSearch();
});

runSearch();
