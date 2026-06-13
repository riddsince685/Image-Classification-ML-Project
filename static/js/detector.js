/* ═══════════════════════════════════════════════════════════════
   AI Vision Studio — Object Detection Module
   ═══════════════════════════════════════════════════════════════ */

'use strict';

const Detector = (() => {
    // Vibrant color palette for detection classes
    const CLASS_COLORS = [
        '#7c3aed', '#06b6d4', '#ec4899', '#f97316', '#10b981',
        '#3b82f6', '#eab308', '#ef4444', '#8b5cf6', '#14b8a6',
        '#f43f5e', '#84cc16', '#6366f1', '#22d3ee', '#fb923c',
        '#a78bfa', '#2dd4bf', '#fbbf24', '#f87171', '#34d399'
    ];

    const classColorMap = new Map();
    let colorIndex = 0;

    function getClassColor(className) {
        if (!classColorMap.has(className)) {
            classColorMap.set(className, CLASS_COLORS[colorIndex % CLASS_COLORS.length]);
            colorIndex++;
        }
        return classColorMap.get(className);
    }

    // ─── Detect Objects ───
    async function detectObjects(file) {
        const skeleton = document.getElementById('detect-skeleton');
        const emptyState = document.getElementById('detect-empty-state');
        const results = document.getElementById('detect-results');
        const stats = document.getElementById('detect-stats');
        const submitBtn = document.getElementById('detect-submit-btn');

        // Show loading
        skeleton.classList.remove('hidden');
        emptyState.classList.add('hidden');
        results.classList.add('hidden');
        stats.classList.add('hidden');
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<div class="spinner spinner-sm"></div> Detecting…';

        try {
            const formData = new FormData();
            formData.append('image', file);

            const response = await App.apiFetch('/api/detect', {
                method: 'POST',
                body: formData
            });

            const { detections, count, inference_time } = response.data;

            // Draw bounding boxes
            drawDetections(detections);

            // Render stats
            renderStats(detections, count, inference_time);

            // Render table
            renderTable(detections);

            stats.classList.remove('hidden');
            results.classList.remove('hidden');

            // Update dashboard charts
            if (typeof Charts !== 'undefined') {
                Charts.updateDetectionCharts({
                    detections,
                    count,
                    inference_time
                });
            }

            App.showToast(`Detected ${count} object${count !== 1 ? 's' : ''} in ${App.formatTime(inference_time * 1000)}`, 'success');

        } catch (err) {
            App.showToast(`Detection failed: ${err.message}`, 'error');
            emptyState.classList.remove('hidden');
        } finally {
            skeleton.classList.add('hidden');
            submitBtn.disabled = false;
            submitBtn.innerHTML = `
                <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16"><path d="M9 9a2 2 0 114 0 2 2 0 01-4 0z"/><path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm1-13a4 4 0 00-3.446 6.032l-2.261 2.261a1 1 0 101.414 1.414l2.261-2.261A4 4 0 1011 5z" clip-rule="evenodd"/></svg>
                Detect Objects
            `;
        }
    }

    // ─── Draw Bounding Boxes on Canvas ───
    function drawDetections(detections) {
        const canvas = document.getElementById('detect-canvas');
        const ctx = canvas.getContext('2d');
        const originalImg = canvas._originalImage;
        const scale = canvas._scale || 1;

        if (!originalImg) return;

        // Redraw original image
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(originalImg, 0, 0, canvas.width, canvas.height);

        const imgW = originalImg.naturalWidth;
        const imgH = originalImg.naturalHeight;

        detections.forEach((det, i) => {
            const color = getClassColor(det.class);
            const [y1, x1, y2, x2] = det.bbox;

            // Scale from normalized coords to canvas size
            const bx = x1 * canvas.width;
            const by = y1 * canvas.height;
            const bw = (x2 - x1) * canvas.width;
            const bh = (y2 - y1) * canvas.height;

            // Semi-transparent fill
            ctx.fillStyle = color + '18';
            ctx.fillRect(bx, by, bw, bh);

            // Border
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            ctx.setLineDash([]);
            ctx.strokeRect(bx, by, bw, bh);

            // Corner accents
            const cornerLen = Math.min(12, bw / 4, bh / 4);
            ctx.lineWidth = 3;
            ctx.beginPath();
            // Top-left
            ctx.moveTo(bx, by + cornerLen); ctx.lineTo(bx, by); ctx.lineTo(bx + cornerLen, by);
            // Top-right
            ctx.moveTo(bx + bw - cornerLen, by); ctx.lineTo(bx + bw, by); ctx.lineTo(bx + bw, by + cornerLen);
            // Bottom-right
            ctx.moveTo(bx + bw, by + bh - cornerLen); ctx.lineTo(bx + bw, by + bh); ctx.lineTo(bx + bw - cornerLen, by + bh);
            // Bottom-left
            ctx.moveTo(bx + cornerLen, by + bh); ctx.lineTo(bx, by + bh); ctx.lineTo(bx, by + bh - cornerLen);
            ctx.stroke();

            // Label background
            const confidence = (det.confidence * 100).toFixed(0);
            const label = `${det.class} ${confidence}%`;
            ctx.font = 'bold 11px Inter, sans-serif';
            const textMetrics = ctx.measureText(label);
            const labelW = textMetrics.width + 12;
            const labelH = 20;
            const labelY = by > labelH + 4 ? by - labelH - 2 : by + 2;

            // Rounded label bg
            const r = 4;
            ctx.fillStyle = color + 'E6';
            ctx.beginPath();
            ctx.moveTo(bx + r, labelY);
            ctx.lineTo(bx + labelW - r, labelY);
            ctx.quadraticCurveTo(bx + labelW, labelY, bx + labelW, labelY + r);
            ctx.lineTo(bx + labelW, labelY + labelH - r);
            ctx.quadraticCurveTo(bx + labelW, labelY + labelH, bx + labelW - r, labelY + labelH);
            ctx.lineTo(bx + r, labelY + labelH);
            ctx.quadraticCurveTo(bx, labelY + labelH, bx, labelY + labelH - r);
            ctx.lineTo(bx, labelY + r);
            ctx.quadraticCurveTo(bx, labelY, bx + r, labelY);
            ctx.closePath();
            ctx.fill();

            // Label text
            ctx.fillStyle = '#ffffff';
            ctx.textBaseline = 'middle';
            ctx.fillText(label, bx + 6, labelY + labelH / 2);
        });
    }

    // ─── Render Stats ───
    function renderStats(detections, count, inferenceTime) {
        const classes = new Set(detections.map(d => d.class));
        const avgConf = detections.length > 0
            ? detections.reduce((sum, d) => sum + d.confidence, 0) / detections.length
            : 0;

        document.getElementById('detect-total-count').textContent = count;
        document.getElementById('detect-unique-classes').textContent = classes.size;
        document.getElementById('detect-avg-confidence').textContent = (avgConf * 100).toFixed(0) + '%';
        document.getElementById('detect-inference-time').textContent = App.formatTime(inferenceTime * 1000);
    }

    // ─── Render Detection Table ───
    function renderTable(detections) {
        const tbody = document.getElementById('detect-table-body');
        tbody.innerHTML = '';

        detections.forEach((det, i) => {
            const color = getClassColor(det.class);
            const confidence = (det.confidence * 100).toFixed(1);
            const [y1, x1, y2, x2] = det.bbox;
            const boxW = ((x2 - x1) * 100).toFixed(0);
            const boxH = ((y2 - y1) * 100).toFixed(0);

            // Confidence color
            let confBg, confColor;
            if (det.confidence > 0.8) {
                confBg = 'rgba(16, 185, 129, 0.15)';
                confColor = '#10b981';
            } else if (det.confidence > 0.5) {
                confBg = 'rgba(234, 179, 8, 0.15)';
                confColor = '#eab308';
            } else {
                confBg = 'rgba(239, 68, 68, 0.15)';
                confColor = '#ef4444';
            }

            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td><span class="detect-color-dot" style="background:${color}"></span></td>
                <td><span class="detect-class-name">${det.class}</span></td>
                <td>
                    <span class="detect-confidence-badge" style="background:${confBg};color:${confColor}">
                        ${confidence}%
                    </span>
                </td>
                <td style="color:var(--text-muted);font-size:0.8rem;font-variant-numeric:tabular-nums">${boxW}% × ${boxH}%</td>
            `;
            tbody.appendChild(tr);
        });
    }

    // ─── Public API ───
    return {
        detectObjects
    };
})();
