/**
 * Cross-Weather Object Detection Studio — client-side logic.
 * Tabs: Inference Studio, A/B Model Comparison, Sequence Player,
 * Weather Simulator, Benchmark Analytics, Dataset & Specs.
 */

// ── Master State ───────────────────────────────────────────────────────────
const state = {
  activeTab: 'detect',
  
  // Driving Stream Cockpit
  activeClipId: 'snow_snow_storm',
  clipFrames: [],
  currentFrameIdx: 0,
  isPlayingStream: false,
  streamTimer: null,
  streamRate: 1.0,
  isLoopingStream: true,
  streamPreloadCache: new Map(),

  // Diagnostic Studio State
  allSamples: {},
  selectedSample: null,
  uploadedFile: null,
  activeWeatherFilter: 'all',
  model: 'baseline_mixed',
  confThreshold: 0.25,
  iouThreshold: 0.45,
  availableClasses: ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck'],
  selectedClasses: new Set(['person', 'bicycle', 'car', 'motorcycle', 'bus', 'train', 'truck']),
  classColors: {},
  currentResult: null,
  viewMode: 'annotated',
  
  // A/B Comparator State
  compPreset: 'snow',
  compModelA: 'lowo_snow',
  compModelB: 'lowo_snow_aug',
  compSample: 'snow_snow_storm-001.jpg',
  compResult: null,
  sliderPos: 50,
  isDraggingSlider: false,
  
  // Weather Sim State
  simType: 'fog',
  simIntensity: 0.65,
  
  // Analytics
  experimentsData: null,
  charts: {}
};

// ── Initialisation ─────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  initNavigation();
  initCockpitStreamControls();
  initDiagnosticStudio();
  initSplitSliderEvents();
  initWeatherSimControls();
  initArtifactsViewer();
  initBibtexCopy();
  initCsvDownload();
  initKeyboardShortcuts();

  fetchSystemStatus();
  fetchDrivingClips();
  fetchSampleImages();
  fetchExperimentsData();
  runABComparison();
});

// ── Navigation ─────────────────────────────────────────────────────────────
function initNavigation() {
  const navButtons = document.querySelectorAll('.nav-btn');
  const panes = document.querySelectorAll('.tab-pane');

  navButtons.forEach(btn => {
    btn.addEventListener('click', () => {
      const targetTab = btn.getAttribute('data-tab');
      state.activeTab = targetTab;

      navButtons.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');

      panes.forEach(p => p.classList.remove('active'));
      const activePane = document.getElementById(`pane-${targetTab}`);
      if (activePane) activePane.classList.add('active');

      const meta = {
        detect: ['Inference Studio', 'Run YOLO11 detection on DAWN weather frames or your own image'],
        compare: ['Model Comparison', 'Zero-shot vs weather-augmented model on the same frame'],
        cockpit: ['Sequence Player', 'Frame-by-frame detection across a driving clip'],
        weather: ['Weather Simulator', 'Synthetic degradation vs clean detection counts'],
        analytics: ['Benchmark Results', 'Experiment metrics, charts and training artifacts'],
        paper: ['Dataset & Specs', 'DAWN dataset, methodology and model details']
      }[targetTab];
      if (meta) {
        const tt = document.getElementById('topbar-title');
        const ts = document.getElementById('topbar-sub');
        if (tt) tt.textContent = meta[0];
        if (ts) ts.textContent = meta[1];
      }

      if (targetTab === 'analytics' && state.experimentsData) {
        setTimeout(renderAnalyticsCharts, 120);
      } else if (targetTab === 'paper') {
        setTimeout(renderDatasetDonutChart, 120);
      } else if (targetTab === 'compare' && !state.compResult) {
        runABComparison();
      }
    });
  });
}

// ── System Status & Capabilities ───────────────────────────────────────────
async function fetchSystemStatus() {
  try {
    const res = await fetch('/api/status');
    const data = await res.json();
    
    const chipText = document.getElementById('status-chip-text');
    if (chipText) chipText.textContent = `YOLO11 • ${data.device.includes('CUDA') ? 'GPU' : 'CPU'}`;

    if (data.class_colors) {
      state.classColors = data.class_colors;
      renderClassFilterChips(data.classes || state.availableClasses);
    }
  } catch (err) {
    console.warn('[Status] Backend connection error:', err);
  }
}

// ── Driving Video Clips Discovery ──────────────────────────────────────────
async function fetchDrivingClips() {
  try {
    const res = await fetch('/api/clips');
    const data = await res.json();
    const sequences = data.sequences || {};

    const select = document.getElementById('clip-select');
    if (select && Object.keys(sequences).length > 0) {
      select.innerHTML = '';
      for (const [seqId, meta] of Object.entries(sequences)) {
        const opt = document.createElement('option');
        opt.value = seqId;
        opt.textContent = `${meta.label} (${meta.frame_count} frames)`;
        select.appendChild(opt);
      }
      select.value = state.activeClipId;
      loadSequenceClip(state.activeClipId);
    }
  } catch (err) {
    console.warn('[Clips] Error loading sequences:', err);
  }
}

function initCockpitStreamControls() {
  const clipSelect = document.getElementById('clip-select');
  if (clipSelect) {
    clipSelect.addEventListener('change', e => {
      state.activeClipId = e.target.value;
      loadSequenceClip(state.activeClipId);
    });
  }

  const btnPlay = document.getElementById('btn-stream-play');
  if (btnPlay) {
    btnPlay.addEventListener('click', toggleStreamPlayback);
  }

  const btnPrev = document.getElementById('btn-stream-prev');
  if (btnPrev) {
    btnPrev.addEventListener('click', () => stepStreamFrame(-1));
  }

  const btnNext = document.getElementById('btn-stream-next');
  if (btnNext) {
    btnNext.addEventListener('click', () => stepStreamFrame(1));
  }

  const btnLoop = document.getElementById('btn-stream-loop');
  if (btnLoop) {
    btnLoop.addEventListener('click', () => {
      state.isLoopingStream = !state.isLoopingStream;
      btnLoop.classList.toggle('active', state.isLoopingStream);
    });
  }

  const scrubber = document.getElementById('stream-scrubber');
  if (scrubber) {
    scrubber.addEventListener('input', e => {
      state.currentFrameIdx = parseInt(e.target.value, 10);
      renderCurrentStreamFrame();
    });
  }

  document.querySelectorAll('.rate-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.rate-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.streamRate = parseFloat(btn.getAttribute('data-rate'));
      if (state.isPlayingStream) {
        clearInterval(state.streamTimer);
        startStreamPlaybackLoop();
      }
    });
  });

  const cockpitModelSelect = document.getElementById('cockpit-model-select');
  if (cockpitModelSelect) {
    cockpitModelSelect.addEventListener('change', () => {
      state.streamPreloadCache.clear();
      renderCurrentStreamFrame();
    });
  }
}

async function loadSequenceClip(seqId) {
  try {
    const res = await fetch(`/api/clip-frames/${seqId}`);
    const data = await res.json();
    state.clipFrames = data.frames || [];
    state.currentFrameIdx = 0;

    const scrubber = document.getElementById('stream-scrubber');
    if (scrubber) {
      scrubber.min = 0;
      scrubber.max = Math.max(0, state.clipFrames.length - 1);
      scrubber.value = 0;
    }

    const oddVal = document.getElementById('hud-odd-val');
    if (oddVal) {
      const weatherName = seqId.split('_')[0];
      oddVal.textContent = weatherName.charAt(0).toUpperCase() + weatherName.slice(1);
    }

    renderCurrentStreamFrame();
  } catch (err) {
    console.error('[Clip Loader] Error:', err);
  }
}

function toggleStreamPlayback() {
  state.isPlayingStream = !state.isPlayingStream;
  const playBtn = document.getElementById('btn-stream-play');
  const playIcon = document.getElementById('play-icon');

  if (state.isPlayingStream) {
    if (playBtn) playBtn.classList.add('playing');
    if (playIcon) playIcon.textContent = '⏸';
    startStreamPlaybackLoop();
  } else {
    if (playBtn) playBtn.classList.remove('playing');
    if (playIcon) playIcon.textContent = '▶';
    clearInterval(state.streamTimer);
  }
}

function startStreamPlaybackLoop() {
  const baseIntervalMs = 60; // ~16 FPS target
  const actualInterval = baseIntervalMs / state.streamRate;

  state.streamTimer = setInterval(() => {
    if (state.currentFrameIdx < state.clipFrames.length - 1) {
      state.currentFrameIdx++;
    } else if (state.isLoopingStream) {
      state.currentFrameIdx = 0;
    } else {
      toggleStreamPlayback();
      return;
    }

    const scrubber = document.getElementById('stream-scrubber');
    if (scrubber) scrubber.value = state.currentFrameIdx;

    renderCurrentStreamFrame();
  }, actualInterval);
}

function stepStreamFrame(delta) {
  const newIdx = state.currentFrameIdx + delta;
  if (newIdx >= 0 && newIdx < state.clipFrames.length) {
    state.currentFrameIdx = newIdx;
    const scrubber = document.getElementById('stream-scrubber');
    if (scrubber) scrubber.value = newIdx;
    renderCurrentStreamFrame();
  }
}

async function renderCurrentStreamFrame() {
  if (!state.clipFrames || state.clipFrames.length === 0) return;
  const filename = state.clipFrames[state.currentFrameIdx];
  if (!filename) return;

  const frameInd = document.getElementById('stream-frame-indicator');
  if (frameInd) {
    const padIdx = String(state.currentFrameIdx + 1).padStart(3, '0');
    frameInd.textContent = `FRAME ${padIdx} / ${state.clipFrames.length}`;
  }

  const modelKey = document.getElementById('cockpit-model-select')?.value || 'baseline_mixed';
  const cacheKey = `${filename}_${modelKey}`;

  let result = state.streamPreloadCache.get(cacheKey);
  if (!result) {
    try {
      const formData = new FormData();
      formData.append('sample_name', filename);
      formData.append('model', modelKey);
      formData.append('conf', '0.22');
      formData.append('iou', '0.45');

      const res = await fetch('/api/detect', { method: 'POST', body: formData });
      if (res.ok) {
        result = await res.json();
        state.streamPreloadCache.set(cacheKey, result);
      }
    } catch (e) {
      console.warn('[Stream Detect] Frame inference failed:', e);
    }
  }

  if (result) {
    updateCockpitHUD(result);
  } else {
    const streamImg = document.getElementById('cockpit-stream-img');
    if (streamImg) streamImg.src = `/api/sample-image/${filename}`;
  }
}

function updateCockpitHUD(data) {
  const streamImg = document.getElementById('cockpit-stream-img');
  if (streamImg && data.annotated_image) {
    streamImg.src = data.annotated_image;
  }

  const latVal = document.getElementById('hud-latency-val');
  if (latVal) {
    latVal.textContent = data.cached
      ? `${data.inference_time_ms} ms (cached)`
      : `${data.inference_time_ms} ms`;
  }

  const targetsCount = document.getElementById('hud-targets-count');
  if (targetsCount) targetsCount.textContent = `${data.total_detections}`;

  const chipsContainer = document.getElementById('cockpit-targets-stream');
  if (chipsContainer) {
    chipsContainer.innerHTML = '';
    const detections = data.detections || [];
    if (detections.length === 0) {
      chipsContainer.innerHTML = '<div class="empty-text">No detections in this frame.</div>';
    } else {
      detections.slice(0, 8).forEach(d => {
        const chip = document.createElement('span');
        chip.className = 'summary-pill';
        chip.innerHTML = `<span class="chip-color-dot" style="background-color: ${d.color || '#3b82f6'};"></span>` +
          `<span>${d.class_name}: <strong>${Math.round(d.confidence * 100)}%</strong></span>`;
        chipsContainer.appendChild(chip);
      });
    }
  }
}

// ── Diagnostic Studio ──────────────────────────────────────────────────────
function initDiagnosticStudio() {
  let sliderTimer = null;
  function debounceInference() {
    clearTimeout(sliderTimer);
    sliderTimer = setTimeout(runStudioInference, 180);
  }

  const confSlider = document.getElementById('conf-slider');
  const confLabel = document.getElementById('conf-val-label');
  if (confSlider && confLabel) {
    confSlider.addEventListener('input', e => {
      state.confThreshold = parseFloat(e.target.value);
      confLabel.textContent = state.confThreshold.toFixed(2);
      debounceInference();
    });
  }

  const iouSlider = document.getElementById('iou-slider');
  const iouLabel = document.getElementById('iou-val-label');
  if (iouSlider && iouLabel) {
    iouSlider.addEventListener('input', e => {
      state.iouThreshold = parseFloat(e.target.value);
      iouLabel.textContent = state.iouThreshold.toFixed(2);
      debounceInference();
    });
  }

  // Sensitivity Presets
  document.querySelectorAll('.sens-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.sens-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const conf = parseFloat(btn.getAttribute('data-conf'));
      state.confThreshold = conf;
      if (confSlider) confSlider.value = conf;
      if (confLabel) confLabel.textContent = conf.toFixed(2);
      runStudioInference();
    });
  });

  const modelSelect = document.getElementById('model-select');
  if (modelSelect) {
    modelSelect.addEventListener('change', e => {
      state.model = e.target.value;
      runStudioInference();
    });
  }

  const btnRun = document.getElementById('btn-run-inference');
  if (btnRun) {
    btnRun.addEventListener('click', runStudioInference);
  }

  // Weather Pills in Studio
  document.querySelectorAll('.filter-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-pill').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.activeWeatherFilter = btn.getAttribute('data-weather');
      renderThumbnailGallery();
      const pool = getActiveSampleList();
      if (pool.length > 0) {
        selectStudioSample(pool[0].name);
      }
    });
  });

  // Random Button
  const btnRandom = document.getElementById('btn-random-sample');
  if (btnRandom) {
    btnRandom.addEventListener('click', () => {
      const pool = getActiveSampleList();
      if (pool.length > 0) {
        selectStudioSample(pool[Math.floor(Math.random() * pool.length)].name);
      }
    });
  }

  // Prev / Next Sample Buttons
  const btnPrev = document.getElementById('btn-prev-sample');
  if (btnPrev) {
    btnPrev.addEventListener('click', () => {
      const pool = getActiveSampleList();
      if (pool.length === 0) return;
      let idx = pool.findIndex(s => s.name === state.selectedSample);
      idx = (idx - 1 + pool.length) % pool.length;
      selectStudioSample(pool[idx].name);
    });
  }
  const btnNext = document.getElementById('btn-next-sample');
  if (btnNext) {
    btnNext.addEventListener('click', () => {
      const pool = getActiveSampleList();
      if (pool.length === 0) return;
      let idx = pool.findIndex(s => s.name === state.selectedSample);
      idx = (idx + 1) % pool.length;
      selectStudioSample(pool[idx].name);
    });
  }

  // Upload Dropzone
  const dropzone = document.getElementById('upload-dropzone');
  const fileInput = document.getElementById('file-input');
  if (dropzone && fileInput) {
    dropzone.addEventListener('click', () => fileInput.click());
    dropzone.addEventListener('dragover', e => { e.preventDefault(); dropzone.classList.add('dragover'); });
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    dropzone.addEventListener('drop', e => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      if (e.dataTransfer.files.length > 0) {
        handleStudioUpload(e.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener('change', e => {
      if (e.target.files.length > 0) {
        handleStudioUpload(e.target.files[0]);
      }
    });
  }

  // View Mode Switcher
  const btnAnnotated = document.getElementById('btn-mode-annotated');
  const btnRaw = document.getElementById('btn-mode-raw');
  if (btnAnnotated && btnRaw) {
    btnAnnotated.addEventListener('click', () => {
      state.viewMode = 'annotated';
      btnAnnotated.classList.add('active');
      btnRaw.classList.remove('active');
      const img = document.getElementById('main-display-img');
      if (img && state.currentResult?.annotated_image) {
        img.src = state.currentResult.annotated_image;
      }
    });
    btnRaw.addEventListener('click', () => {
      state.viewMode = 'raw';
      btnRaw.classList.add('active');
      btnAnnotated.classList.remove('active');
      const img = document.getElementById('main-display-img');
      if (img && state.currentResult?.raw_image) {
        img.src = state.currentResult.raw_image;
      }
    });
  }

  // Save Frame Button
  const btnExport = document.getElementById('btn-export-frame');
  if (btnExport) {
    btnExport.addEventListener('click', () => {
      const img = document.getElementById('main-display-img');
      if (!img || !img.src) return;
      const a = document.createElement('a');
      a.href = img.src;
      a.download = `detection_${state.selectedSample || 'frame'}.jpg`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    });
  }

  // Send to Comparator Button
  const btnSendComp = document.getElementById('btn-send-to-comparator');
  if (btnSendComp) {
    btnSendComp.addEventListener('click', () => {
      if (state.selectedSample) {
        state.compSample = state.selectedSample;
        const weather = state.selectedSample.split('_')[0];
        if (['snow', 'fog', 'rain', 'sand'].includes(weather)) {
          applyComparatorPreset(weather);
        }
      }
      document.getElementById('tab-btn-compare')?.click();
    });
  }
}

function getActiveSampleList() {
  let pool = [];
  if (state.activeWeatherFilter === 'all') {
    Object.values(state.allSamples).forEach(list => { pool = pool.concat(list); });
  } else if (state.allSamples[state.activeWeatherFilter]) {
    pool = state.allSamples[state.activeWeatherFilter];
  }
  return pool;
}

function handleStudioUpload(file) {
  state.uploadedFile = file;
  state.selectedSample = null;
  document.querySelectorAll('.thumb-item').forEach(el => el.classList.remove('active'));
  
  const activeBadge = document.getElementById('active-filename-badge');
  if (activeBadge) activeBadge.textContent = file.name;
  const indicator = document.getElementById('sample-index-indicator');
  if (indicator) indicator.textContent = 'Custom Upload';

  const reader = new FileReader();
  reader.onload = e => {
    const mainImg = document.getElementById('main-display-img');
    if (mainImg) mainImg.src = e.target.result;
    runStudioInference();
  };
  reader.readAsDataURL(file);
}

async function fetchSampleImages() {
  try {
    const res = await fetch('/api/samples');
    const data = await res.json();
    state.allSamples = data.categories || {};
    renderThumbnailGallery();
    if (state.allSamples.snow && state.allSamples.snow.length > 0) {
      selectStudioSample(state.allSamples.snow[0].name);
    }
  } catch (err) {
    console.error('[Gallery] Error:', err);
  }
}

function renderThumbnailGallery() {
  const grid = document.getElementById('thumbnail-grid');
  if (!grid) return;
  grid.innerHTML = '';
  
  let displayItems = [];
  if (state.activeWeatherFilter === 'all') {
    ['snow', 'fog', 'rain', 'sand'].forEach(w => {
      if (state.allSamples[w]) displayItems = displayItems.concat(state.allSamples[w].slice(0, 3));
    });
  } else if (state.allSamples[state.activeWeatherFilter]) {
    displayItems = state.allSamples[state.activeWeatherFilter].slice(0, 12);
  }

  displayItems.forEach(img => {
    const div = document.createElement('div');
    div.className = `thumb-item ${state.selectedSample === img.name ? 'active' : ''}`;
    div.innerHTML = `<img src="${img.url}" alt="${img.name}" loading="lazy">`;
    div.addEventListener('click', () => selectStudioSample(img.name));
    grid.appendChild(div);
  });
}

function selectStudioSample(filename) {
  state.selectedSample = filename;
  state.uploadedFile = null;
  document.querySelectorAll('.thumb-item').forEach(el => el.classList.toggle('active', el.querySelector('img')?.alt === filename));

  const activeBadge = document.getElementById('active-filename-badge');
  if (activeBadge) activeBadge.textContent = filename;

  const pool = getActiveSampleList();
  const idx = pool.findIndex(s => s.name === filename);
  const indicator = document.getElementById('sample-index-indicator');
  if (indicator) {
    indicator.textContent = idx >= 0 ? `Sample ${idx + 1} of ${pool.length}` : 'Benchmark Frame';
  }

  const mainImg = document.getElementById('main-display-img');
  if (mainImg) mainImg.src = `/api/sample-image/${filename}`;

  runStudioInference();
}

function renderClassFilterChips(classes) {
  const container = document.getElementById('class-chips-grid');
  if (!container) return;
  container.innerHTML = '';
  classes.forEach(cls => {
    const chip = document.createElement('div');
    chip.className = `class-chip ${state.selectedClasses.has(cls) ? 'active' : ''}`;
    chip.innerHTML = `<span class="chip-color-dot" style="background-color: ${state.classColors[cls] || '#3b82f6'};"></span><span>${cls}</span>`;
    chip.addEventListener('click', () => {
      if (state.selectedClasses.has(cls)) {
        if (state.selectedClasses.size > 1) state.selectedClasses.delete(cls);
      } else {
        state.selectedClasses.add(cls);
      }
      chip.classList.toggle('active', state.selectedClasses.has(cls));
      runStudioInference();
    });
    container.appendChild(chip);
  });
}

async function runStudioInference() {
  const loader = document.getElementById('scanline-loader');
  const spinner = document.getElementById('btn-inference-spinner');
  if (loader) loader.classList.remove('hidden');
  if (spinner) spinner.classList.remove('hidden');

  try {
    const formData = new FormData();
    if (state.uploadedFile) {
      formData.append('file', state.uploadedFile);
    } else if (state.selectedSample) {
      formData.append('sample_name', state.selectedSample);
    } else {
      return;
    }

    formData.append('model', state.model);
    formData.append('conf', state.confThreshold);
    formData.append('iou', state.iouThreshold);
    state.selectedClasses.forEach(c => formData.append('classes', c));

    const res = await fetch('/api/detect', { method: 'POST', body: formData });
    if (!res.ok) throw new Error('Inference error');
    const data = await res.json();
    state.currentResult = data;

    const latBadge = document.getElementById('active-latency-badge');
    const totalLabel = document.getElementById('total-count-label');
    const mainImg = document.getElementById('main-display-img');
    const resBadge = document.getElementById('active-res-badge');

    if (latBadge) {
      latBadge.textContent = data.cached
        ? `${data.inference_time_ms} ms (cached)`
        : `${data.inference_time_ms} ms (${data.fps_estimate} FPS)`;
    }
    if (totalLabel) totalLabel.textContent = data.total_detections;
    if (resBadge && data.width && data.height) resBadge.textContent = `${data.width} × ${data.height}`;
    if (mainImg) {
      mainImg.src = state.viewMode === 'raw' ? data.raw_image : data.annotated_image;
    }

    // Results panel KPI updates
    const distTotal = document.getElementById('class-dist-total');
    if (distTotal) distTotal.textContent = `${data.total_detections} Targets`;

    // Mean Confidence
    const meanConfLabel = document.getElementById('kpi-mean-conf');
    if (meanConfLabel) {
      if (data.detections && data.detections.length > 0) {
        const avg = data.detections.reduce((acc, d) => acc + d.confidence, 0) / data.detections.length;
        meanConfLabel.textContent = `${Math.round(avg * 100)}%`;
      } else {
        meanConfLabel.textContent = '--%';
      }
    }

    // Weather label (from the frame's dataset prefix, or custom upload)
    const weatherVal = document.getElementById('kpi-weather-val');
    const weatherSub = document.getElementById('kpi-weather-sub');
    if (weatherVal) weatherVal.textContent = data.weather_condition || '--';
    if (weatherSub) weatherSub.textContent = state.uploadedFile ? 'Custom upload' : 'DAWN frame';

    // Class Summary Pills
    const pills = document.getElementById('class-summary-pills');
    if (pills) {
      pills.innerHTML = '';
      let hasPills = false;
      for (const [cls, count] of Object.entries(data.class_counts || {})) {
        if (count > 0) {
          hasPills = true;
          const p = document.createElement('div');
          p.className = 'summary-pill';
          p.innerHTML = `<span class="chip-color-dot" style="background-color: ${state.classColors[cls] || '#3b82f6'};"></span><span>${cls}: <strong>${count}</strong></span>`;
          pills.appendChild(p);
        }
      }
      if (!hasPills) {
        pills.innerHTML = '<span class="empty-chips-msg">No classes detected</span>';
      }
    }

    // Active Target Track Table
    const tbody = document.getElementById('studio-detections-tbody');
    if (tbody) {
      tbody.innerHTML = '';
      if (!data.detections || data.detections.length === 0) {
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center; color:var(--text-muted); padding:16px;">No targets detected above current threshold</td></tr>';
      } else {
        data.detections.forEach((d, idx) => {
          const tr = document.createElement('tr');
          const bgr = state.classColors[d.class_name] || '#3b82f6';
          tr.innerHTML = `
            <td class="mono" style="color:var(--text-muted);">${idx + 1}</td>
            <td><span class="chip-color-dot" style="display:inline-block; vertical-align:middle; margin-right:4px; background-color:${bgr};"></span><strong>${d.class_name.toUpperCase()}</strong></td>
            <td class="mono" style="color:var(--primary); font-weight:700;">${Math.round(d.confidence * 100)}%</td>
            <td class="mono" style="color:var(--text-muted);">[${d.box.join(', ')}]</td>
          `;
          tbody.appendChild(tr);
        });
      }
    }

    // Domain Gap Scientific Insight Card
    updateDomainInsightCard();

  } catch (err) {
    console.error('[Studio] Inference failed:', err);
  } finally {
    if (loader) loader.classList.add('hidden');
    if (spinner) spinner.classList.add('hidden');
  }
}

function updateDomainInsightCard() {
  const weather = (state.selectedSample || '').split('_')[0].toLowerCase();
  const badge = document.getElementById('insight-weather-badge');
  const score = document.getElementById('insight-gap-score');
  const text = document.getElementById('domain-insight-text');
  const card = document.getElementById('domain-insight-card');
  if (!badge || !score || !text || !card) return;

  const comp = state.experimentsData && state.experimentsData.comparison;
  if (state.uploadedFile || ['snow', 'fog', 'rain', 'sand'].indexOf(weather) === -1 || !comp || !comp[weather]) {
    card.classList.add('hidden');
    return;
  }
  card.classList.remove('hidden');

  const c = comp[weather];
  const pct = v => (v * 100).toFixed(1);
  badge.textContent = `${weather.charAt(0).toUpperCase() + weather.slice(1)} domain shift`;
  score.textContent = `${c.domain_gap_pct}% vs baseline`;
  if (c.recovery_gain_pct > 0) {
    text.textContent = `The zero-shot model (trained without ${weather}) scores ${pct(c.lowo_mAP50)}% test mAP@50 vs the ${pct(c.baseline_mAP50)}% baseline. Adding synthetic ${weather} augmentation during training recovers ${c.recovery_gain_pct}% relative mAP (${pct(c.lowo_aug_mAP50)}% augmented).`;
  } else {
    text.textContent = `The zero-shot model (trained without ${weather}) scores ${pct(c.lowo_mAP50)}% test mAP@50 vs the ${pct(c.baseline_mAP50)}% baseline. Synthetic ${weather} augmentation did not recover this gap (${pct(c.lowo_aug_mAP50)}% augmented).`;
  }
}

// ── TAB 2: A/B SPLIT COMPARATOR ────────────────────────────────────────────
function initSplitSliderEvents() {
  const container = document.getElementById('split-slider-wrapper');
  const handle = document.getElementById('slider-handle');
  const layerA = document.getElementById('slider-layer-a');

  if (!container || !handle || !layerA) return;

  function updateSlider(clientX) {
    const rect = container.getBoundingClientRect();
    let x = clientX - rect.left;
    x = Math.max(0, Math.min(x, rect.width));
    const pct = (x / rect.width) * 100;
    handle.style.left = `${pct}%`;
    layerA.style.clipPath = `polygon(0 0, ${pct}% 0, ${pct}% 100%, 0 100%)`;
  }

  handle.addEventListener('mousedown', () => { state.isDraggingSlider = true; });
  window.addEventListener('mousemove', e => { if (state.isDraggingSlider) updateSlider(e.clientX); });
  window.addEventListener('mouseup', () => { state.isDraggingSlider = false; });
  container.addEventListener('click', e => updateSlider(e.clientX));

  // View Switcher (Slider vs Dual)
  const btnSlider = document.getElementById('btn-comp-view-slider');
  const btnDual = document.getElementById('btn-comp-view-dual');
  const dualWrap = document.getElementById('dual-view-wrapper');
  if (btnSlider && btnDual && dualWrap) {
    btnSlider.addEventListener('click', () => {
      btnSlider.classList.add('active');
      btnDual.classList.remove('active');
      container.classList.remove('hidden');
      dualWrap.classList.add('hidden');
    });
    btnDual.addEventListener('click', () => {
      btnDual.classList.add('active');
      btnSlider.classList.remove('active');
      container.classList.add('hidden');
      dualWrap.classList.remove('hidden');
    });
  }

  // Presets
  document.querySelectorAll('[data-preset]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('[data-preset]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const p = btn.getAttribute('data-preset');
      applyComparatorPreset(p);
      runABComparison();
    });
  });

  const btnComp = document.getElementById('btn-run-ab-comparison');
  if (btnComp) btnComp.addEventListener('click', runABComparison);
}

function applyComparatorPreset(preset) {
  const presets = {
    snow: { modelA: 'lowo_snow', modelB: 'lowo_snow_aug', sample: 'snow_snow_storm-001.jpg', mapA: '35.4%', mapB: '45.2% (+27.8%)', titleA: 'LOWO Snow (Zero-Shot)', titleB: 'LOWO Snow + Augmentation',
      descA: 'Trained on Fog, Rain & Sand only. Never saw snow during training (-39.5% relative drop).',
      descB: 'Trained with synthetic snow augmentation. Recovers +27.8% relative mAP over zero-shot.' },
    fog: { modelA: 'lowo_fog', modelB: 'lowo_fog_aug', sample: 'fog_foggy-001.jpg', mapA: '51.4%', mapB: '48.3%', titleA: 'LOWO Fog (Zero-Shot)', titleB: 'LOWO Fog + Augmentation',
      descA: 'Trained on Rain, Sand & Snow only. Never saw fog during training (-12.3% relative drop).',
      descB: 'Trained with synthetic fog augmentation. Augmentation did not recover this gap (48.3% vs 51.4%).' },
    rain: { modelA: 'lowo_rain', modelB: 'lowo_rain_aug', sample: 'rain_rain_storm-006.jpg', mapA: '57.1%', mapB: '51.6%', titleA: 'LOWO Rain (Zero-Shot)', titleB: 'LOWO Rain + Augmentation',
      descA: 'Trained on Fog, Sand & Snow only. Never saw rain during training (-2.5% relative drop).',
      descB: 'Trained with synthetic rain augmentation. Augmentation did not recover this gap (51.6% vs 57.1%).' },
    sand: { modelA: 'lowo_sand', modelB: 'lowo_sand_aug', sample: 'sand_sand_storm-140.jpg', mapA: '40.7%', mapB: '41.3%', titleA: 'LOWO Sand (Zero-Shot)', titleB: 'LOWO Sand + Augmentation',
      descA: 'Trained on Fog, Rain & Snow only. Never saw sand during training (-30.4% relative drop).',
      descB: 'Trained with synthetic sand augmentation. Small gain: +1.3% relative mAP over zero-shot.' }
  };
  const p = presets[preset] || presets.snow;
  state.compModelA = p.modelA;
  state.compModelB = p.modelB;
  state.compSample = p.sample;

  const mapA = document.getElementById('comp-map-a');
  const mapB = document.getElementById('comp-map-b');
  const titleA = document.getElementById('comp-title-a');
  const titleB = document.getElementById('comp-title-b');
  const descA = document.getElementById('comp-desc-a');
  const descB = document.getElementById('comp-desc-b');
  const nameBadge = document.getElementById('comp-image-name-badge');

  if (mapA) mapA.textContent = p.mapA;
  if (mapB) mapB.textContent = p.mapB;
  if (titleA) titleA.textContent = p.titleA;
  if (titleB) titleB.textContent = p.titleB;
  if (descA) descA.textContent = p.descA;
  if (descB) descB.textContent = p.descB;
  if (nameBadge) nameBadge.textContent = p.sample;
}

async function runABComparison() {
  const spinner = document.getElementById('btn-compare-spinner');
  const slider = document.getElementById('split-slider-wrapper');
  if (spinner) spinner.classList.remove('hidden');

  let loader = document.getElementById('comp-slider-loader');
  if (!loader && slider) {
    loader = document.createElement('div');
    loader.id = 'comp-slider-loader';
    loader.className = 'scanline-loading';
    loader.innerHTML = '<div class="loading-label"><span class="spinner-ring"></span><span>Running A/B inference...</span></div>';
    slider.appendChild(loader);
  } else if (loader) {
    loader.classList.remove('hidden');
  }

  try {
    const res = await fetch('/api/compare', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model_a: state.compModelA,
        model_b: state.compModelB,
        sample_name: state.compSample,
        conf: 0.22,
        iou: 0.45
      })
    });
    if (!res.ok) throw new Error('A/B failed');
    const data = await res.json();
    state.compResult = data;

    const imgA = document.getElementById('img-comp-a');
    const imgB = document.getElementById('img-comp-b');
    const dualA = document.getElementById('dual-img-a');
    const dualB = document.getElementById('dual-img-b');

    if (imgA) imgA.src = data.model_a.annotated_image;
    if (imgB) imgB.src = data.model_b.annotated_image;
    if (dualA) dualA.src = data.model_a.annotated_image;
    if (dualB) dualB.src = data.model_b.annotated_image;

    const countA = document.getElementById('comp-count-a');
    const countB = document.getElementById('comp-count-b');
    const deltaVal = document.getElementById('comp-delta-val');
    const deltaSub = document.getElementById('comp-delta-sub');
    const latA = document.getElementById('comp-latency-a');
    const latB = document.getElementById('comp-latency-b');

    if (countA) countA.textContent = data.model_a.total_detections;
    if (countB) countB.textContent = data.model_b.total_detections;
    if (latA) latA.textContent = `${data.model_a.inference_time_ms || data.model_a.latency_ms || 32} ms`;
    if (latB) latB.textContent = `${data.model_b.inference_time_ms || data.model_b.latency_ms || 34} ms`;

    if (deltaVal) {
      const d = data.delta_detections;
      deltaVal.textContent = `${d >= 0 ? '+' : ''}${d}`;
      deltaVal.style.color = d >= 0 ? 'var(--success)' : 'var(--danger)';
      if (deltaSub) deltaSub.textContent = `${data.recovery_percentage}% relative change`;
    }
  } catch (err) {
    console.error('[Comparator] Error:', err);
  } finally {
    if (spinner) spinner.classList.add('hidden');
    if (loader) loader.classList.add('hidden');
  }
}

// ── TAB 4: WEATHER SIMULATION & STRESS-TEST ────────────────────────────────
function initWeatherSimControls() {
  document.querySelectorAll('.sim-type-card').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.sim-type-card').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.simType = btn.getAttribute('data-type');
      updateSimBadge();
    });
  });

  const simSlider = document.getElementById('sim-intensity-slider');
  const simLabel = document.getElementById('sim-intensity-label');
  if (simSlider && simLabel) {
    simSlider.addEventListener('input', e => {
      state.simIntensity = parseFloat(e.target.value);
      simLabel.textContent = `${Math.round(state.simIntensity * 100)}%`;
      updateSimBadge();
    });
  }

  const btnSim = document.getElementById('btn-apply-weather-sim');
  if (btnSim) {
    btnSim.addEventListener('click', runWeatherSimulation);
  }
}

function updateSimBadge() {
  const badge = document.getElementById('sim-current-badge');
  if (badge) {
    const icons = { fog: 'Fog', rain: 'Rain', snow: 'Snow', sand: 'Sand' };
    badge.textContent = `${icons[state.simType] || state.simType} simulation (${Math.round(state.simIntensity * 100)}% intensity)`;
  }
}

async function runWeatherSimulation() {
  const spinner = document.getElementById('sim-spinner');
  if (spinner) spinner.classList.remove('hidden');

  try {
    const sample = state.selectedSample || 'snow_snow_storm-001.jpg';
    const model = document.getElementById('sim-eval-model')?.value || 'baseline_mixed';

    const res = await fetch('/api/simulate-weather', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sample_name: sample,
        weather_type: state.simType,
        severity: state.simIntensity,
        model: model
      })
    });
    if (!res.ok) throw new Error('Simulation failed');
    const data = await res.json();

    const simImg = document.getElementById('sim-display-img');
    if (simImg && data.annotated_image) simImg.src = data.annotated_image;

    const cleanLabel = document.getElementById('sim-clean-count');
    const degLabel = document.getElementById('sim-degraded-count');
    const retLabel = document.getElementById('sim-retention-rate');

    if (cleanLabel) cleanLabel.textContent = data.clean_detections;
    if (degLabel) degLabel.textContent = data.degraded_detections;
    if (retLabel) retLabel.textContent = `${data.retention_rate_pct}%`;
  } catch (e) {
    console.error('[Sim] Error:', e);
  } finally {
    if (spinner) spinner.classList.add('hidden');
  }
}

// ── TAB 5: BENCHMARK ANALYTICS & CHARTS ────────────────────────────────────
async function fetchExperimentsData() {
  try {
    const res = await fetch('/api/experiments');
    const data = await res.json();
    state.experimentsData = data;
    renderExperimentsTable(data.experiments);
  } catch (err) {
    console.error('[Analytics] Error:', err);
  }
}

function renderExperimentsTable(experiments) {
  const tbody = document.getElementById('experiments-table-body');
  if (!tbody || !experiments) return;
  tbody.innerHTML = '';
  experiments.forEach(r => {
    const tr = document.createElement('tr');
    const isBaseline = r.experiment === 'baseline_mixed';
    const isAug = r.experiment.endsWith('_aug');
    const gap = isBaseline ? 0 : (r.test_mAP50 - 0.5852);
    const dotColor = { baseline_mixed: '#2563eb', fog: '#8b5cf6', rain: '#14b8a6', sand: '#f59e0b', snow: '#f43f5e' }[r.experiment.replace('lowo_', '').replace('_aug', '')] || '#2563eb';

    tr.innerHTML = `
      <td><span class="table-dot" style="background-color: ${dotColor};"></span><strong class="mono">${r.experiment}</strong></td>
      <td>${isBaseline ? 'Pooled (all weathers)' : r.experiment.replace('lowo_', '').replace('_aug', '').toUpperCase()}</td>
      <td>${isAug ? 'Yes' : 'No'}</td>
      <td class="mono">${(r.val_mAP50 * 100).toFixed(1)}%</td>
      <td class="mono" style="color: var(--accent-cyan); font-weight: 700;">${(r.test_mAP50 * 100).toFixed(1)}%</td>
      <td class="mono">${(r.test_mAP50_95 * 100).toFixed(1)}%</td>
      <td class="mono" style="color: ${gap < 0 ? '#ef4444' : '#22c55e'}; font-weight: 700;">${isBaseline ? '--' : `${(gap * 100).toFixed(1)}%`}</td>
      <td><span class="table-badge ${isBaseline ? 'badge-baseline' : (isAug ? 'badge-aug' : 'badge-gap')}">${isBaseline ? 'Baseline' : (isAug ? 'Augmented' : 'Zero-shot')}</span></td>
    `;
    tbody.appendChild(tr);
  });
}

function renderAnalyticsCharts() {
  if (!state.experimentsData) return;
  const comp = state.experimentsData.comparison;
  if (!comp) return;

  const ctxMap = document.getElementById('mAPComparisonChart');
  if (ctxMap) {
    if (state.charts.mapChart) state.charts.mapChart.destroy();
    const labels = ['Fog', 'Rain', 'Sand', 'Snow'];
    const baselinePct = Number((state.experimentsData.baseline_mAP50 * 100).toFixed(1));
    state.charts.mapChart = new Chart(ctxMap, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          { label: `Baseline (${baselinePct}%)`, data: [baselinePct, baselinePct, baselinePct, baselinePct], backgroundColor: 'rgba(59, 130, 246, 0.35)', borderColor: '#3b82f6', borderWidth: 1.5, borderRadius: 4 },
          { label: 'Zero-shot (unseen weather)', data: labels.map(w => (comp[w.toLowerCase()].lowo_mAP50 * 100).toFixed(1)), backgroundColor: 'rgba(239, 68, 68, 0.65)', borderColor: '#ef4444', borderWidth: 1.5, borderRadius: 4 },
          { label: 'Weather-augmented', data: labels.map(w => (comp[w.toLowerCase()].lowo_aug_mAP50 * 100).toFixed(1)), backgroundColor: 'rgba(34, 197, 94, 0.75)', borderColor: '#22c55e', borderWidth: 1.5, borderRadius: 4 }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { labels: { color: '#64748b', font: { family: 'Inter', size: 10 } } } },
        scales: {
          x: { ticks: { color: '#64748b', font: { weight: '600' } }, grid: { color: 'rgba(15, 23, 42, 0.08)' } },
          y: { min: 0, max: 70, ticks: { color: '#64748b', callback: v => `${v}%` }, grid: { color: 'rgba(15, 23, 42, 0.08)' } }
        }
      }
    });
  }

  const ctxGap = document.getElementById('domainGapChart');
  if (ctxGap) {
    if (state.charts.gapChart) state.charts.gapChart.destroy();
    state.charts.gapChart = new Chart(ctxGap, {
      type: 'bar',
      data: {
        labels: ['Snow', 'Sand', 'Fog', 'Rain'],
        datasets: [{
          data: [comp.snow.domain_gap_pct, comp.sand.domain_gap_pct, comp.fog.domain_gap_pct, comp.rain.domain_gap_pct],
          backgroundColor: ['rgba(239, 68, 68, 0.85)', 'rgba(239, 68, 68, 0.6)', 'rgba(234, 179, 8, 0.7)', 'rgba(59, 130, 246, 0.65)'],
          borderRadius: 4
        }]
      },
      options: {
        indexAxis: 'y', responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { min: -45, max: 0, ticks: { color: '#64748b', callback: v => `${v}%` }, grid: { color: 'rgba(15, 23, 42, 0.08)' } },
          y: { ticks: { color: '#0f172a', font: { weight: '600' } }, grid: { color: 'rgba(15, 23, 42, 0.08)' } }
        }
      }
    });
  }
}

function renderDatasetDonutChart() {
  const ctx = document.getElementById('datasetDistributionChart');
  if (!ctx) return;
  if (state.charts.donutChart) state.charts.donutChart.destroy();

  state.charts.donutChart = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Car (82.3%)', 'Person (6.1%)', 'Bus (2.1%)', 'Truck (8.2%)', 'Motorcycle (1.0%)', 'Bicycle (0.3%)', 'Train (0.01%)'],
      datasets: [{
        data: [6454, 477, 161, 646, 81, 26, 1],
        backgroundColor: ['#2563eb', '#10b981', '#d97706', '#7c3aed', '#e11d48', '#0d9488', '#4f46e5'],
        borderWidth: 2, borderColor: '#ffffff'
      }]
    },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { position: 'right', labels: { color: '#64748b', font: { size: 9 } } } },
      cutout: '68%'
    }
  });
}

function initArtifactsViewer() {
  const picker = document.getElementById('artifact-exp-picker');
  const img = document.getElementById('active-plot-img');
  const modal = document.getElementById('image-zoom-modal');
  const modalImg = document.getElementById('modal-img-src');
  const modalCaption = document.getElementById('modal-img-caption');
  const modalClose = document.getElementById('modal-close-btn');
  let currentPlot = 'confusion_matrix_normalized.png';

  function update() {
    if (picker && img) img.src = `/api/artifacts/${picker.value}/${currentPlot}`;
  }
  if (picker) picker.addEventListener('change', update);

  document.querySelectorAll('.plot-tab-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.plot-tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentPlot = btn.getAttribute('data-plot');
      update();
    });
  });

  if (img && modal && modalImg) {
    img.addEventListener('click', () => {
      modalImg.src = img.src;
      if (modalCaption) modalCaption.textContent = `${picker?.value} — ${currentPlot}`;
      modal.classList.remove('hidden');
    });
  }
  if (modalClose && modal) {
    modalClose.addEventListener('click', () => modal.classList.add('hidden'));
    modal.addEventListener('click', e => { if (e.target === modal) modal.classList.add('hidden'); });
  }
}

function initBibtexCopy() {
  const btn = document.getElementById('btn-copy-bibtex');
  const code = document.getElementById('bibtex-code');
  if (btn && code) {
    btn.addEventListener('click', () => {
      navigator.clipboard.writeText(code.innerText).then(() => {
        btn.textContent = '✓ Copied!';
        setTimeout(() => { btn.textContent = 'Copy'; }, 2000);
      });
    });
  }
}

function initCsvDownload() {
  const btn = document.getElementById('btn-download-csv');
  if (!btn) return;
  btn.addEventListener('click', () => {
    if (!state.experimentsData || !state.experimentsData.experiments) return;
    const rows = [['experiment', 'val_mAP50', 'test_mAP50', 'test_mAP50_95']];
    state.experimentsData.experiments.forEach(r => {
      rows.push([r.experiment, r.val_mAP50, r.test_mAP50, r.test_mAP50_95]);
    });
    const csv = rows.map(r => r.join(',')).join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    a.download = 'experiment_results.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(a.href);
  });
}

// ── Keyboard Shortcuts (Space, Arrows, Numbers) ────────────────────────────
function initKeyboardShortcuts() {
  window.addEventListener('keydown', e => {
    if (['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;

    if (e.code === 'Space') {
      e.preventDefault();
      if (state.activeTab === 'cockpit') toggleStreamPlayback();
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      if (state.activeTab === 'cockpit') stepStreamFrame(1);
      else if (state.activeTab === 'detect') document.getElementById('btn-next-sample')?.click();
    } else if (e.code === 'ArrowLeft') {
      e.preventDefault();
      if (state.activeTab === 'cockpit') stepStreamFrame(-1);
      else if (state.activeTab === 'detect') document.getElementById('btn-prev-sample')?.click();
    } else if (e.key === '1') {
      document.getElementById('tab-btn-detect')?.click();
    } else if (e.key === '2') {
      document.getElementById('tab-btn-compare')?.click();
    } else if (e.key === '3') {
      document.getElementById('tab-btn-cockpit')?.click();
    } else if (e.key === '4') {
      document.getElementById('tab-btn-weather')?.click();
    } else if (e.key === '5') {
      document.getElementById('tab-btn-analytics')?.click();
    } else if (e.key === '6') {
      document.getElementById('tab-btn-paper')?.click();
    }
  });
}
