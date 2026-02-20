/**
 * dashboard.js
 * ────────────
 * SentimentIQ Analytics Dashboard
 * Handles: API fetching, Chart.js rendering (pie/bar/line),
 *          animated counters, word cloud, reviews table
 */

'use strict';

// ─── Chart Color Palette ─────────────────────────────────────────────────────
const COLORS = {
    positive: { fill: 'rgba(52, 211, 153, 0.85)', border: '#34d399', light: 'rgba(52,211,153,0.1)' },
    negative: { fill: 'rgba(248, 113, 113, 0.85)', border: '#f87171', light: 'rgba(248,113,113,0.1)' },
    neutral: { fill: 'rgba(251, 191, 36, 0.85)', border: '#fbbf24', light: 'rgba(251,191,36,0.1)' },
    blue: { fill: 'rgba(79, 142, 247, 0.8)', border: '#4f8ef7' },
    purple: { fill: 'rgba(156, 111, 222, 0.8)', border: '#9c6fde' },
    teal: { fill: 'rgba(45, 212, 191, 0.8)', border: '#2dd4bf' },
};

const CATEGORY_COLORS = [
    'rgba(79,142,247,0.8)', 'rgba(156,111,222,0.8)', 'rgba(52,211,153,0.8)',
    'rgba(248,113,113,0.8)', 'rgba(251,191,36,0.8)', 'rgba(45,212,191,0.8)',
];

// ─── Chart instances (kept for update/destroy) ────────────────────────────────
let pieChartInst = null;
let barChartInst = null;
let lineChartInst = null;

// ─── Utility: Get CSS variable (for Chart.js theming) ────────────────────────
function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

// ─── Animated Counter ────────────────────────────────────────────────────────
/**
 * Animates a numeric value from `from` to `to` over `duration` ms.
 * @param {HTMLElement} el
 * @param {number} from
 * @param {number} to
 * @param {number} duration
 * @param {string} suffix - Optional suffix like '%'
 */
function animateCounter(el, from, to, duration = 900, suffix = '') {
    const startTime = performance.now();
    const range = to - from;

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);
        // Ease-out cubic
        const eased = 1 - Math.pow(1 - progress, 3);
        el.textContent = Math.round(from + range * eased) + suffix;
        if (progress < 1) requestAnimationFrame(update);
    }
    requestAnimationFrame(update);
}

// ─── Build Chart.js global defaults ──────────────────────────────────────────
function getChartDefaults() {
    const textColor = cssVar('--text-secondary') || '#9ba3c4';
    const gridColor = cssVar('--border') || 'rgba(255,255,255,0.08)';
    return { textColor, gridColor };
}

// ─── Pie Chart: Sentiment Distribution ───────────────────────────────────────
function renderPieChart(data) {
    const ctx = document.getElementById('pieChart');
    if (!ctx) return;
    const { textColor } = getChartDefaults();

    if (pieChartInst) pieChartInst.destroy();

    pieChartInst = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: data.labels,
            datasets: [{
                data: data.data,
                backgroundColor: [COLORS.positive.fill, COLORS.negative.fill, COLORS.neutral.fill],
                borderColor: [COLORS.positive.border, COLORS.negative.border, COLORS.neutral.border],
                borderWidth: 2,
                hoverOffset: 12,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            cutout: '70%',
            animation: { animateRotate: true, duration: 1000 },
            plugins: {
                legend: { display: false },  // Custom legend rendered below
                tooltip: {
                    callbacks: {
                        label: (ctx) => ` ${ctx.label}: ${ctx.parsed} reviews (${((ctx.parsed / ctx.dataset.data.reduce((a, b) => a + b, 0)) * 100).toFixed(1)
                            }%)`,
                    },
                },
            },
        },
    });

    // Custom legend
    const legendEl = document.getElementById('pieLegend');
    if (legendEl) {
        const colors = [COLORS.positive.border, COLORS.negative.border, COLORS.neutral.border];
        legendEl.innerHTML = data.labels.map((label, i) => `
      <div class="legend-item">
        <div class="legend-dot" style="background:${colors[i]}"></div>
        <span>${label}</span>
      </div>`).join('');
    }
}

// ─── Bar Chart: Category-wise Feedback ────────────────────────────────────────
function renderBarChart(data) {
    const ctx = document.getElementById('barChart');
    if (!ctx) return;
    const { textColor, gridColor } = getChartDefaults();

    if (barChartInst) barChartInst.destroy();

    barChartInst = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.labels,
            datasets: [{
                label: 'Reviews',
                data: data.data,
                backgroundColor: CATEGORY_COLORS.slice(0, data.labels.length),
                borderRadius: 8,
                borderSkipped: false,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 900, easing: 'easeOutQuart' },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: { label: (ctx) => ` ${ctx.parsed.y} reviews` },
                },
            },
            scales: {
                x: {
                    ticks: { color: textColor, font: { size: 11 } },
                    grid: { color: 'transparent' },
                },
                y: {
                    ticks: { color: textColor, stepSize: 1 },
                    grid: { color: gridColor },
                    beginAtZero: true,
                },
            },
        },
    });
}

// ─── Line Chart: Sentiment Trend ─────────────────────────────────────────────
function renderLineChart(trend) {
    const ctx = document.getElementById('lineChart');
    if (!ctx) return;
    const { textColor, gridColor } = getChartDefaults();

    if (lineChartInst) lineChartInst.destroy();

    const makeDataset = (label, key, color) => ({
        label,
        data: trend[key],
        borderColor: color.border,
        backgroundColor: color.light,
        borderWidth: 2.5,
        pointRadius: 4,
        pointHoverRadius: 7,
        pointBackgroundColor: color.border,
        tension: 0.4,
        fill: true,
    });

    lineChartInst = new Chart(ctx, {
        type: 'line',
        data: {
            labels: trend.labels,
            datasets: [
                makeDataset('Positive %', 'positive', COLORS.positive),
                makeDataset('Negative %', 'negative', COLORS.negative),
                makeDataset('Neutral %', 'neutral', COLORS.neutral),
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            interaction: { intersect: false, mode: 'index' },
            animation: { duration: 1000, easing: 'easeOutQuart' },
            plugins: {
                legend: { display: false },
                tooltip: {
                    callbacks: {
                        label: (ctx) => ` ${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}%`,
                    },
                },
            },
            scales: {
                x: {
                    ticks: { color: textColor, maxRotation: 0, maxTicksLimit: 10 },
                    grid: { color: 'transparent' },
                },
                y: {
                    min: 0, max: 100,
                    ticks: { color: textColor, callback: (v) => v + '%' },
                    grid: { color: gridColor },
                },
            },
        },
    });
}

// ─── Keywords Table ───────────────────────────────────────────────────────────
function renderKeywords(data) {
    const posEl = document.getElementById('positiveKeywords');
    const negEl = document.getElementById('negativeKeywords');

    function buildList(el, keywords) {
        if (!el || !keywords || keywords.length === 0) {
            if (el) el.innerHTML = '<p class="empty-kw">No data yet</p>';
            return;
        }
        const maxCount = Math.max(...keywords.map(k => k.count), 1);
        el.innerHTML = keywords.slice(0, 10).map((k, idx) => `
      <div class="keyword-item" style="animation-delay:${idx * 40}ms">
        <span class="kw-word">${escapeHtml(k.word)}</span>
        <span class="kw-count">${k.count}</span>
      </div>`).join('');
    }

    buildList(posEl, data.positive_keywords);
    buildList(negEl, data.negative_keywords);
}

// ─── Word Cloud ───────────────────────────────────────────────────────────────
/**
 * Simple canvas word cloud.
 * Draws words scaled by frequency, randomly positioned with collision avoidance.
 */
function renderWordCloud(words) {
    const canvas = document.getElementById('wordCloudCanvas');
    if (!canvas || !words || words.length === 0) return;

    const wrapper = document.getElementById('wordCloudWrapper');
    const W = wrapper.offsetWidth || 800;
    const H = 280;

    canvas.width = W;
    canvas.height = H;

    const ctx = canvas.getContext('2d');
    const isDark = document.documentElement.getAttribute('data-theme') === 'dark';

    ctx.clearRect(0, 0, W, H);

    if (words.length === 0) {
        ctx.fillStyle = isDark ? '#5c6285' : '#8893b8';
        ctx.font = '16px Inter';
        ctx.textAlign = 'center';
        ctx.fillText('Add reviews to see word cloud', W / 2, H / 2);
        return;
    }

    const maxCount = Math.max(...words.map(w => w.count), 1);
    const minFont = 14;
    const maxFont = 48;

    const palette = [
        '#4f8ef7', '#9c6fde', '#34d399', '#f87171',
        '#fbbf24', '#2dd4bf', '#e056a4', '#60a5fa',
    ];

    const placed = [];

    function overlaps(x, y, w, h) {
        const padding = 6;
        return placed.some(p =>
            !(x + w + padding < p.x - padding ||
                x - padding > p.x + p.w + padding ||
                y + h + padding < p.y - padding ||
                y - padding > p.y + p.h + padding)
        );
    }

    // Sort by count descending (biggest words first)
    const sorted = [...words].sort((a, b) => b.count - a.count);

    sorted.forEach((item, idx) => {
        const ratio = item.count / maxCount;
        const fontSize = Math.round(minFont + ratio * (maxFont - minFont));
        const color = palette[idx % palette.length];

        ctx.font = `${Math.random() > 0.3 ? 700 : 600} ${fontSize}px Inter, sans-serif`;
        ctx.fillStyle = color;

        const textWidth = ctx.measureText(item.word).width;

        // Try to place word
        let placed_flag = false;
        for (let attempt = 0; attempt < 80; attempt++) {
            const x = Math.random() * (W - textWidth - 10) + 5;
            const y = Math.random() * (H - fontSize - 10) + fontSize;

            if (!overlaps(x, y - fontSize, textWidth, fontSize)) {
                ctx.fillText(item.word, x, y);
                placed.push({ x, y: y - fontSize, w: textWidth, h: fontSize });
                placed_flag = true;
                break;
            }
        }
        // Last resort: non-overlapping check ignored for very small words
        if (!placed_flag && fontSize < 20) {
            const x = Math.random() * (W - textWidth - 10) + 5;
            const y = Math.random() * (H - fontSize - 10) + fontSize;
            ctx.fillText(item.word, x, y);
        }
    });
}

// ─── Reviews Table ───────────────────────────────────────────────────────────
function renderReviewsTable(reviews) {
    const tbody = document.getElementById('reviewsTableBody');
    if (!tbody) return;

    if (!reviews || reviews.length === 0) {
        tbody.innerHTML = '<tr><td colspan="6" class="empty-row">No reviews yet</td></tr>';
        return;
    }

    const sentimentEmoji = { positive: '😊', negative: '😠', neutral: '😐' };

    tbody.innerHTML = reviews.map((r, idx) => `
    <tr>
      <td>${r.id || idx + 1}</td>
      <td title="${escapeHtml(r.review_text)}">${escapeHtml(truncate(r.review_text, 60))}</td>
      <td>
        <span class="sentiment-chip ${r.sentiment}">
          ${sentimentEmoji[r.sentiment] || ''} ${capitalize(r.sentiment)}
        </span>
      </td>
      <td>${escapeHtml(r.category || '—')}</td>
      <td><span class="confidence-pill">${r.confidence || '—'}%</span></td>
      <td>${escapeHtml(formatTime(r.timestamp))}</td>
    </tr>`).join('');
}

// ─── KPI Counters ─────────────────────────────────────────────────────────────
function updateKPIs(data) {
    const mapping = {
        kpiTotal: { value: data.total, suffix: '' },
        kpiPos: { value: data.positive_pct, suffix: '' },
        kpiNeg: { value: data.negative_pct, suffix: '' },
        kpiNeu: { value: data.neutral_pct, suffix: '' },
        kpiConf: { value: data.avg_confidence, suffix: '' },
    };

    Object.entries(mapping).forEach(([id, { value, suffix }]) => {
        const el = document.getElementById(id);
        if (el) animateCounter(el, 0, Math.round(value), 900, suffix);
    });
}

// ─── Main: Fetch & Render ─────────────────────────────────────────────────────
async function loadDashboard() {
    const emptyState = document.getElementById('emptyState');
    const refreshIcon = document.getElementById('refreshIcon');
    const lastUpdated = document.getElementById('lastUpdated');

    if (refreshIcon) {
        refreshIcon.classList.add('fa-spin');
    }

    try {
        const res = await fetch('/api/analytics');
        const data = await res.json();

        if (refreshIcon) refreshIcon.classList.remove('fa-spin');
        if (lastUpdated) {
            lastUpdated.textContent = 'Updated ' + new Date().toLocaleTimeString();
        }

        const hasData = data.total > 0;

        // Toggle empty state
        if (emptyState) {
            emptyState.classList.toggle('hidden', hasData);
        }

        if (!hasData) return;

        // Render all UI components
        updateKPIs(data);
        renderPieChart(data.sentiment_distribution);
        renderBarChart(data.category_distribution);
        renderLineChart(data.trend);
        renderKeywords(data);
        renderWordCloud(data.word_cloud);
        renderReviewsTable(data.recent_reviews);

    } catch (err) {
        console.error('Dashboard load error:', err);
        if (refreshIcon) refreshIcon.classList.remove('fa-spin');
        if (lastUpdated) lastUpdated.textContent = 'Failed to load data';
    }
}

// ─── Helper Functions ─────────────────────────────────────────────────────────
function escapeHtml(str) {
    if (!str) return '';
    return String(str)
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;');
}

function truncate(str, maxLen) {
    if (!str) return '';
    return str.length > maxLen ? str.slice(0, maxLen) + '…' : str;
}

function capitalize(str) {
    return str ? str.charAt(0).toUpperCase() + str.slice(1) : '';
}

function formatTime(ts) {
    if (!ts) return '—';
    try {
        const d = new Date(ts);
        if (isNaN(d.getTime())) return ts;
        return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
    } catch { return ts; }
}

// ─── Theme change: re-render charts ──────────────────────────────────────────
const observer = new MutationObserver((mutations) => {
    mutations.forEach(m => {
        if (m.attributeName === 'data-theme') {
            setTimeout(loadDashboard, 100); // Slight delay for CSS vars to update
        }
    });
});
observer.observe(document.documentElement, { attributes: true });

// ─── Auto-refresh every 60 seconds ───────────────────────────────────────────
setInterval(loadDashboard, 60000);

// ─── Initial load ─────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', loadDashboard);
