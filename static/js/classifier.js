/* ═══════════════════════════════════════════════════════════════
   AI Vision Studio — Classification Module
   ═══════════════════════════════════════════════════════════════ */

'use strict';

const Classifier = (() => {
    let lastPredictions = null;
    let lastFile = null;

    // ─── Classify Image ───
    async function classifyImage(file) {
        lastFile = file;
        const skeleton = document.getElementById('classify-skeleton');
        const emptyState = document.getElementById('classify-empty-state');
        const results = document.getElementById('classify-results');
        const gradcamBtn = document.getElementById('classify-gradcam-btn');
        const submitBtn = document.getElementById('classify-submit-btn');

        // Show loading
        skeleton.classList.remove('hidden');
        emptyState.classList.add('hidden');
        results.classList.add('hidden');
        gradcamBtn.classList.add('hidden');
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<div class="spinner spinner-sm"></div> Classifying…';

        try {
            const formData = new FormData();
            formData.append('image', file);

            const response = await App.apiFetch('/api/classify', {
                method: 'POST',
                body: formData
            });

            const { predictions, inference_time } = response.data;
            lastPredictions = predictions;

            renderPredictions(predictions, inference_time);
            gradcamBtn.classList.remove('hidden');

            // Update dashboard charts
            if (typeof Charts !== 'undefined') {
                Charts.updateClassificationCharts({
                    predictions,
                    inference_time
                });
            }

            App.showToast(`Classified as "${predictions[0]?.class || 'Unknown'}" with ${(predictions[0]?.confidence * 100).toFixed(1)}% confidence`, 'success');

        } catch (err) {
            App.showToast(`Classification failed: ${err.message}`, 'error');
            emptyState.classList.remove('hidden');
        } finally {
            skeleton.classList.add('hidden');
            submitBtn.disabled = false;
            submitBtn.innerHTML = `
                <svg viewBox="0 0 20 20" fill="currentColor" width="16" height="16"><path d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-8.707l-3-3a1 1 0 00-1.414 0l-3 3a1 1 0 001.414 1.414L9 9.414V13a1 1 0 102 0V9.414l1.293 1.293a1 1 0 001.414-1.414z"/></svg>
                Classify
            `;
        }
    }

    // ─── Render Predictions ───
    function renderPredictions(predictions, inferenceTime) {
        const container = document.getElementById('classify-predictions-list');
        const results = document.getElementById('classify-results');
        const inferenceInfo = document.getElementById('classify-inference-info');

        container.innerHTML = '';

        const top5 = predictions.slice(0, 5);

        top5.forEach((pred, index) => {
            const confidence = (pred.confidence * 100).toFixed(1);
            const isTop = index === 0;
            const delay = index * 100;

            const card = document.createElement('div');
            card.className = `prediction-card ${isTop ? 'top-prediction' : ''}`;
            card.style.animationDelay = `${delay}ms`;

            card.innerHTML = `
                <div class="prediction-rank">${index + 1}</div>
                <div class="prediction-info">
                    <div class="prediction-class" title="${pred.class}">${formatClassName(pred.class)}</div>
                    <div class="confidence-bar-wrapper">
                        <div class="confidence-bar" data-value="${confidence}" style="width: 0%"></div>
                    </div>
                </div>
                <div class="prediction-confidence">${confidence}%</div>
            `;

            container.appendChild(card);
        });

        // Animate confidence bars after DOM paint
        requestAnimationFrame(() => {
            setTimeout(() => {
                container.querySelectorAll('.confidence-bar').forEach((bar) => {
                    bar.style.width = bar.dataset.value + '%';
                });
            }, 50);
        });

        // Inference time
        inferenceInfo.innerHTML = `
            <svg viewBox="0 0 16 16" fill="currentColor" width="14" height="14" style="opacity:0.5">
                <path d="M8 3.5a.5.5 0 00-1 0V8a.5.5 0 00.252.434l3.5 2a.5.5 0 00.496-.868L8 7.71V3.5z"/>
                <path d="M8 16A8 8 0 108 0a8 8 0 000 16zm7-8A7 7 0 111 8a7 7 0 0114 0z"/>
            </svg>
            Inference: ${App.formatTime(inferenceTime * 1000)} &middot; Top-${top5.length} predictions shown
        `;

        results.classList.remove('hidden');
    }

    // ─── Format Class Name ───
    function formatClassName(name) {
        if (!name) return 'Unknown';
        return name
            .replace(/_/g, ' ')
            .replace(/\b\w/g, c => c.toUpperCase());
    }

    // ─── Load Grad-CAM ───
    async function loadGradCAM(file, classIndex = null) {
        const canvas = document.getElementById('classify-gradcam-canvas');
        const previewImg = document.getElementById('classify-preview-img');
        const gradcamBtn = document.getElementById('classify-gradcam-btn');

        // Toggle off
        if (!canvas.classList.contains('hidden')) {
            canvas.classList.add('hidden');
            gradcamBtn.innerHTML = `
                <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14"><path d="M10 12a2 2 0 100-4 2 2 0 000 4z"/><path fill-rule="evenodd" d="M.458 10C1.732 5.943 5.522 3 10 3s8.268 2.943 9.542 7c-1.274 4.057-5.064 7-9.542 7S1.732 14.057.458 10zM14 10a4 4 0 11-8 0 4 4 0 018 0z" clip-rule="evenodd"/></svg>
                Grad-CAM
            `;
            return;
        }

        gradcamBtn.disabled = true;
        gradcamBtn.innerHTML = '<div class="spinner spinner-sm"></div> Loading…';

        try {
            const formData = new FormData();
            formData.append('image', file);
            if (classIndex !== null) {
                formData.append('class_index', classIndex);
            }

            const response = await App.apiFetch('/api/gradcam', {
                method: 'POST',
                body: formData
            });

            const { heatmap, predicted_class } = response.data;

            // Draw heatmap overlay
            const ctx = canvas.getContext('2d');
            const wrapper = canvas.parentElement;
            canvas.width = wrapper.clientWidth;
            canvas.height = wrapper.clientHeight;

            const heatmapImg = new Image();
            heatmapImg.onload = () => {
                ctx.clearRect(0, 0, canvas.width, canvas.height);
                ctx.globalAlpha = 0.55;
                ctx.drawImage(heatmapImg, 0, 0, canvas.width, canvas.height);
                ctx.globalAlpha = 1.0;
                canvas.classList.remove('hidden');
            };
            heatmapImg.src = 'data:image/png;base64,' + heatmap;

            gradcamBtn.innerHTML = `
                <svg viewBox="0 0 20 20" fill="currentColor" width="14" height="14"><path fill-rule="evenodd" d="M3.707 2.293a1 1 0 00-1.414 1.414l14 14a1 1 0 001.414-1.414l-1.473-1.473A10.014 10.014 0 0019.542 10C18.268 5.943 14.478 3 10 3a9.958 9.958 0 00-4.512 1.074l-1.78-1.781zm4.261 4.26l1.514 1.515a2.003 2.003 0 012.45 2.45l1.514 1.514a4 4 0 00-5.478-5.478z" clip-rule="evenodd"/><path d="M12.454 16.697L9.75 13.992a4 4 0 01-3.742-3.741L2.335 6.578A9.98 9.98 0 00.458 10c1.274 4.057 5.065 7 9.542 7 .847 0 1.669-.105 2.454-.303z"/></svg>
                Hide Grad-CAM
            `;

            App.showToast(`Grad-CAM heatmap for "${predicted_class || 'top prediction'}" rendered`, 'info');

        } catch (err) {
            App.showToast(`Grad-CAM failed: ${err.message}`, 'error');
        } finally {
            gradcamBtn.disabled = false;
        }
    }

    // ─── Public API ───
    return {
        classifyImage,
        loadGradCAM,
        get lastPredictions() { return lastPredictions; }
    };
})();
