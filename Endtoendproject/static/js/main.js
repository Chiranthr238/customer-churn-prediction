/* ============================================================
   main.js — Theme toggle, Toast, Loading, Plotly helpers
   ============================================================ */

// ── Theme Management ───────────────────────────────────────
const ThemeManager = (() => {
  const KEY = 'churn-theme';

  function apply(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(KEY, theme);
    // Refresh Plotly charts for theme
    document.querySelectorAll('.js-plotly-plot').forEach(el => {
      if (window.Plotly && el._fullLayout) {
        Plotly.relayout(el, {
          paper_bgcolor: 'rgba(0,0,0,0)',
          plot_bgcolor:  'rgba(0,0,0,0)',
          font: { color: theme === 'dark' ? '#94a3b8' : '#64748b' }
        });
      }
    });
  }

  function toggle() {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    apply(current === 'dark' ? 'light' : 'dark');
  }

  function init() {
    const saved = localStorage.getItem(KEY) || 'light';
    apply(saved);
  }

  return { init, toggle, apply };
})();

// ── Toast Notifications ────────────────────────────────────
const Toast = (() => {
  let container;

  function getContainer() {
    if (!container) {
      container = document.createElement('div');
      container.className = 'toast-container-custom';
      document.body.appendChild(container);
    }
    return container;
  }

  const ICONS = {
    success: '✅',
    danger:  '❌',
    warning: '⚠️',
    info:    'ℹ️',
  };

  function show(message, type = 'info', duration = 4000) {
    const c = getContainer();
    const toast = document.createElement('div');
    toast.className = 'toast-custom';
    toast.innerHTML = `
      <span style="font-size:1.2rem">${ICONS[type] || 'ℹ️'}</span>
      <span style="flex:1">${message}</span>
      <button onclick="this.parentElement.remove()" style="background:none;border:none;cursor:pointer;color:var(--text-muted);font-size:1.1rem;line-height:1">×</button>
    `;
    const colors = { success:'#10b981', danger:'#ef4444', warning:'#f59e0b', info:'#6366f1' };
    toast.style.borderLeft = `4px solid ${colors[type] || '#6366f1'}`;
    c.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateX(20px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, duration);
  }

  return { show };
})();

// ── Loading Overlay ────────────────────────────────────────
const Loader = (() => {
  let overlay;

  function getOverlay() {
    if (!overlay) {
      overlay = document.createElement('div');
      overlay.className = 'loading-overlay';
      overlay.innerHTML = `
        <div class="loading-card">
          <div class="spinner-custom" style="width:40px;height:40px;border-width:4px"></div>
          <div style="font-weight:600;color:var(--text-primary)">Processing…</div>
          <div style="font-size:0.8rem;color:var(--text-muted)" id="loader-msg">Please wait</div>
        </div>
      `;
      document.body.appendChild(overlay);
    }
    return overlay;
  }

  function show(msg = 'Please wait') {
    const o = getOverlay();
    const m = o.querySelector('#loader-msg');
    if (m) m.textContent = msg;
    o.classList.add('active');
  }

  function hide() {
    const o = getOverlay();
    o.classList.remove('active');
  }

  return { show, hide };
})();

// ── Plotly Chart Renderer ──────────────────────────────────
function renderChart(containerId, dataJson) {
  const el = document.getElementById(containerId);
  if (!el || !dataJson) return;
  try {
    const parsed = typeof dataJson === 'string' ? JSON.parse(dataJson) : dataJson;
    const theme = document.documentElement.getAttribute('data-theme') || 'light';
    const fontColor = theme === 'dark' ? '#94a3b8' : '#64748b';
    const layout = Object.assign({}, parsed.layout || {}, {
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor:  'rgba(0,0,0,0)',
      font: { family: 'Inter, sans-serif', size: 11, color: fontColor },
      margin: { l: 40, r: 20, t: 50, b: 40 },
      legend: { bgcolor: 'rgba(0,0,0,0)' },
    });
    Plotly.newPlot(el, parsed.data, layout, {
      responsive: true,
      displayModeBar: true,
      modeBarButtonsToRemove: ['select2d','lasso2d','autoScale2d'],
      displaylogo: false,
    });
  } catch(e) {
    console.warn('Chart render error:', containerId, e);
    el.innerHTML = `<div class="text-center text-muted py-5">Chart unavailable</div>`;
  }
}

// ── Number counter animation ───────────────────────────────
function animateCounter(el, target, duration = 1200) {
  const start = 0;
  const startTime = performance.now();
  const isFloat = String(target).includes('.');
  const decimals = isFloat ? String(target).split('.')[1].length : 0;

  function step(currentTime) {
    const elapsed = currentTime - startTime;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3);
    const current = start + (target - start) * eased;
    el.textContent = isFloat ? current.toFixed(decimals) : Math.floor(current).toLocaleString();
    if (progress < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);
}

function initCounters() {
  document.querySelectorAll('[data-counter]').forEach(el => {
    const val = parseFloat(el.getAttribute('data-counter'));
    if (!isNaN(val)) animateCounter(el, val);
  });
}

// ── Prediction gauge (SVG ring) ────────────────────────────
function drawGauge(containerId, percentage, color) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const r = 50, cx = 60, cy = 60;
  const circ = 2 * Math.PI * r;
  const dash = (percentage / 100) * circ;
  el.innerHTML = `
    <svg viewBox="0 0 120 120" width="120" height="120">
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="rgba(148,163,184,0.15)" stroke-width="12"/>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="${color}" stroke-width="12"
        stroke-dasharray="${dash} ${circ}" stroke-dashoffset="${circ/4}"
        stroke-linecap="round"
        style="transition: stroke-dasharray 1.2s cubic-bezier(0.4,0,0.2,1)"/>
      <text x="${cx}" y="${cy+6}" text-anchor="middle" font-size="18" font-weight="800"
        font-family="Plus Jakarta Sans, sans-serif" fill="${color}">${percentage}%</text>
    </svg>
  `;
}

// ── Form validation ────────────────────────────────────────
function validateForm(formId) {
  const form = document.getElementById(formId);
  if (!form) return true;
  let valid = true;
  form.querySelectorAll('[required]').forEach(input => {
    if (!input.value.trim()) {
      input.classList.add('border-danger');
      valid = false;
    } else {
      input.classList.remove('border-danger');
    }
  });
  if (!valid) Toast.show('Please fill in all required fields.', 'warning');
  return valid;
}

// ── Search debounce ────────────────────────────────────────
function debounce(fn, delay) {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), delay); };
}

// ── Copy to clipboard ──────────────────────────────────────
function copyToClipboard(text) {
  navigator.clipboard.writeText(text).then(() => {
    Toast.show('Copied to clipboard!', 'success', 2000);
  });
}

// ── Flash auto-dismiss ─────────────────────────────────────
function initFlashDismiss() {
  document.querySelectorAll('.alert-dismissible').forEach(alert => {
    setTimeout(() => {
      alert.style.opacity = '0';
      alert.style.transition = 'opacity 0.4s ease';
      setTimeout(() => alert.remove(), 400);
    }, 5000);
  });
}

// ── Sidebar active link ────────────────────────────────────
function initSidebarActive() {
  const path = window.location.pathname;
  document.querySelectorAll('.sidebar-link').forEach(link => {
    if (link.getAttribute('href') === path) {
      link.classList.add('active');
    }
  });
}

// ── Navbar scroll effect ───────────────────────────────────
function initNavbarScroll() {
  const nav = document.querySelector('.navbar-custom');
  if (!nav) return;
  window.addEventListener('scroll', () => {
    if (window.scrollY > 20) {
      nav.style.boxShadow = '0 4px 20px rgba(0,0,0,0.15)';
    } else {
      nav.style.boxShadow = '';
    }
  }, { passive: true });
}

// ── DOMContentLoaded ───────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  ThemeManager.init();
  initCounters();
  initFlashDismiss();
  initSidebarActive();
  initNavbarScroll();

  // Theme toggle button
  const themeBtn = document.getElementById('themeToggle');
  if (themeBtn) {
    themeBtn.addEventListener('click', () => {
      ThemeManager.toggle();
    });
  }

  // Prediction form submit — show loader
  const predForm = document.getElementById('predictionForm');
  if (predForm) {
    predForm.addEventListener('submit', (e) => {
      if (validateForm('predictionForm')) {
        Loader.show('Running prediction model…');
      }
    });
  }
});

// Expose globals
window.Toast = Toast;
window.Loader = Loader;
window.renderChart = renderChart;
window.drawGauge = drawGauge;
window.ThemeManager = ThemeManager;
