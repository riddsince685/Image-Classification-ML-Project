/* ═══════════════════════════════════════════════════════════════
   AI Vision Studio — Main Application Controller
   ═══════════════════════════════════════════════════════════════ */

'use strict';

const App = (() => {
    // ─── State ───
    const state = {
        activeTab: 'classify',
        serverOnline: false,
        currentFile: {
            classify: null,
            detect: null
        },
        lastResults: {
            classify: null,
            detect: null
        }
    };

    // ─── DOM Cache ───
    const dom = {};

    // ─── Utility Functions ───
    function formatBytes(bytes) {
        if (bytes === 0) return '0 B';
        const k = 1024;
        const sizes = ['B', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
    }

    function formatTime(ms) {
        if (ms < 1) return `${(ms * 1000).toFixed(0)}μs`;
        if (ms < 1000) return `${ms.toFixed(1)}ms`;
        return `${(ms / 1000).toFixed(2)}s`;
    }

    function formatParams(num) {
        if (num >= 1e6) return (num / 1e6).toFixed(1) + 'M';
        if (num >= 1e3) return (num / 1e3).toFixed(1) + 'K';
        return num.toString();
    }

    function debounce(fn, ms = 300) {
        let timer;
        return (...args) => {
            clearTimeout(timer);
            timer = setTimeout(() => fn.apply(this, args), ms);
        };
    }

    function generateId() {
        return 'toast_' + Math.random().toString(36).substr(2, 9);
    }

    // ─── API Fetch Wrapper ───
    async function apiFetch(url, options = {}) {
        try {
            const res = await fetch(url, {
                ...options,
                headers: {
                    ...options.headers
                }
            });

            if (!res.ok) {
                throw new Error(`HTTP ${res.status}: ${res.statusText}`);
            }

            const data = await res.json();

            if (!data.success) {
                throw new Error(data.error || 'API returned an error');
            }

            return data;
        } catch (err) {
            if (err.name === 'TypeError' && err.message.includes('fetch')) {
                throw new Error('Server is unreachable. Please check if the backend is running.');
            }
            throw err;
        }
    }

    // ─── Toast Notification System ───
    function showToast(message, type = 'info', duration = 4000) {
        const container = dom.toastContainer;
        const id = generateId();

        const icons = {
            success: '✅',
            error: '❌',
            info: 'ℹ️',
            warning: '⚠️'
        };

        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;
        toast.id = id;
        toast.innerHTML = `
            <span class="toast-icon">${icons[type] || icons.info}</span>
            <span class="toast-message">${message}</span>
            <button class="toast-close" aria-label="Dismiss">&times;</button>
        `;

        toast.querySelector('.toast-close').addEventListener('click', () => removeToast(id));
        container.appendChild(toast);

        if (duration > 0) {
            setTimeout(() => removeToast(id), duration);
        }

        return id;
    }

    function removeToast(id) {
        const toast = document.getElementById(id);
        if (!toast) return;
        toast.classList.add('removing');
        setTimeout(() => toast.remove(), 300);
    }

    // ─── Health Check ───
    async function checkHealth() {
        const statusEl = dom.serverStatus;
        try {
            const data = await apiFetch('/api/health');
            state.serverOnline = true;
            statusEl.className = 'status-indicator status-online';
            statusEl.querySelector('.status-label').textContent = 'Server Online';
            statusEl.title = 'Backend server is connected';
        } catch (err) {
            state.serverOnline = false;
            statusEl.className = 'status-indicator status-offline';
            statusEl.querySelector('.status-label').textContent = 'Offline';
            statusEl.title = 'Backend server is unreachable';
        }
    }

    // ─── Tab Navigation ───
    function initTabs() {
        const tabBtns = document.querySelectorAll('.tab-btn');
        const indicator = dom.tabIndicator;

        function activateTab(tabName, pushState = true) {
            state.activeTab = tabName;

            // Update buttons
            tabBtns.forEach(btn => {
                const isActive = btn.dataset.tab === tabName;
                btn.classList.toggle('active', isActive);
                btn.setAttribute('aria-selected', isActive);
            });

            // Update panels
            document.querySelectorAll('.tab-panel').forEach(panel => {
                panel.classList.toggle('active', panel.id === `panel-${tabName}`);
            });

            // Move indicator
            updateIndicator();

            // Push hash
            if (pushState) {
                history.replaceState(null, '', `#${tabName}`);
            }

            // Trigger tab-specific initializations
            if (tabName === 'dashboard') {
                if (typeof Charts !== 'undefined') Charts.init();
            }
            if (tabName === 'explorer') {
                if (typeof Explorer !== 'undefined') Explorer.init();
            }
        }

        function updateIndicator() {
            const activeBtn = document.querySelector('.tab-btn.active');
            if (!activeBtn || !indicator) return;
            const rect = activeBtn.getBoundingClientRect();
            const navRect = activeBtn.parentElement.getBoundingClientRect();
            indicator.style.left = (rect.left - navRect.left) + 'px';
            indicator.style.width = rect.width + 'px';
        }

        tabBtns.forEach(btn => {
            btn.addEventListener('click', () => activateTab(btn.dataset.tab));
        });

        // Hash routing
        const hash = location.hash.replace('#', '');
        const validTabs = ['classify', 'detect', 'explorer', 'dashboard'];
        activateTab(validTabs.includes(hash) ? hash : 'classify', false);

        // Resize handler for indicator
        window.addEventListener('resize', debounce(updateIndicator, 100));

        return { activateTab, updateIndicator };
    }

    // ─── Drag & Drop Handler ───
    function initDropzone(dropzoneId, fileInputId, previewCallback, module) {
        const dropzone = document.getElementById(dropzoneId);
        const fileInput = document.getElementById(fileInputId);

        if (!dropzone || !fileInput) return;

        function handleFiles(files) {
            if (!files || files.length === 0) return;
            const file = files[0];

            if (!file.type.startsWith('image/')) {
                showToast('Please upload an image file (PNG, JPG, WEBP)', 'error');
                return;
            }

            if (file.size > 20 * 1024 * 1024) {
                showToast('Image is too large. Please use an image under 20MB.', 'error');
                return;
            }

            previewCallback(file, module);
        }

        // Drag events
        ['dragenter', 'dragover'].forEach(event => {
            dropzone.addEventListener(event, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.add('drag-over');
            });
        });

        ['dragleave', 'drop'].forEach(event => {
            dropzone.addEventListener(event, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.remove('drag-over');
            });
        });

        dropzone.addEventListener('drop', (e) => {
            handleFiles(e.dataTransfer.files);
        });

        // File input
        fileInput.addEventListener('change', (e) => {
            handleFiles(e.target.files);
            e.target.value = '';
        });

        // Click on dropzone
        dropzone.addEventListener('click', (e) => {
            if (e.target === fileInput) return;
            fileInput.click();
        });

        // Keyboard
        dropzone.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInput.click();
            }
        });
    }

    // ─── Image Preview ───
    function showClassifyPreview(file) {
        state.currentFile.classify = file;
        const container = document.getElementById('classify-preview-container');
        const dropzone = document.getElementById('classify-dropzone');
        const img = document.getElementById('classify-preview-img');
        const canvas = document.getElementById('classify-gradcam-canvas');

        const reader = new FileReader();
        reader.onload = (e) => {
            img.src = e.target.result;
            container.classList.remove('hidden');
            dropzone.classList.add('hidden');
            canvas.classList.add('hidden');
        };
        reader.readAsDataURL(file);
    }

    function showDetectPreview(file) {
        state.currentFile.detect = file;
        const container = document.getElementById('detect-preview-container');
        const dropzone = document.getElementById('detect-dropzone');

        container.classList.remove('hidden');
        dropzone.classList.add('hidden');

        // Draw image on canvas
        const canvas = document.getElementById('detect-canvas');
        const ctx = canvas.getContext('2d');
        const imgEl = new Image();

        const reader = new FileReader();
        reader.onload = (e) => {
            imgEl.onload = () => {
                const maxW = canvas.parentElement.clientWidth || 600;
                const scale = Math.min(maxW / imgEl.width, 400 / imgEl.height, 1);
                canvas.width = imgEl.width * scale;
                canvas.height = imgEl.height * scale;
                ctx.drawImage(imgEl, 0, 0, canvas.width, canvas.height);
                canvas._originalImage = imgEl;
                canvas._scale = scale;
            };
            imgEl.src = e.target.result;
        };
        reader.readAsDataURL(file);
    }

    // ─── Clear Handlers ───
    function clearClassify() {
        state.currentFile.classify = null;
        document.getElementById('classify-preview-container').classList.add('hidden');
        document.getElementById('classify-dropzone').classList.remove('hidden');
        document.getElementById('classify-results').classList.add('hidden');
        document.getElementById('classify-empty-state').classList.remove('hidden');
        document.getElementById('classify-skeleton').classList.add('hidden');
        document.getElementById('classify-gradcam-btn').classList.add('hidden');
        document.getElementById('classify-gradcam-canvas').classList.add('hidden');
    }

    function clearDetect() {
        state.currentFile.detect = null;
        document.getElementById('detect-preview-container').classList.add('hidden');
        document.getElementById('detect-dropzone').classList.remove('hidden');
        document.getElementById('detect-results').classList.add('hidden');
        document.getElementById('detect-stats').classList.add('hidden');
        document.getElementById('detect-empty-state').classList.remove('hidden');
        document.getElementById('detect-skeleton').classList.add('hidden');
    }

    // ─── Init ───
    function init() {
        // Cache DOM
        dom.toastContainer = document.getElementById('toast-container');
        dom.serverStatus = document.getElementById('server-status');
        dom.tabIndicator = document.getElementById('tab-indicator');

        // Init tabs
        const tabs = initTabs();

        // Init dropzones
        initDropzone('classify-dropzone', 'classify-file-input', showClassifyPreview, 'classify');
        initDropzone('detect-dropzone', 'detect-file-input', showDetectPreview, 'detect');

        // Clear buttons
        document.getElementById('classify-clear-btn')?.addEventListener('click', clearClassify);
        document.getElementById('detect-clear-btn')?.addEventListener('click', clearDetect);

        // Submit buttons
        document.getElementById('classify-submit-btn')?.addEventListener('click', () => {
            if (state.currentFile.classify && typeof Classifier !== 'undefined') {
                Classifier.classifyImage(state.currentFile.classify);
            }
        });

        document.getElementById('detect-submit-btn')?.addEventListener('click', () => {
            if (state.currentFile.detect && typeof Detector !== 'undefined') {
                Detector.detectObjects(state.currentFile.detect);
            }
        });

        // Grad-CAM button
        document.getElementById('classify-gradcam-btn')?.addEventListener('click', () => {
            if (state.currentFile.classify && typeof Classifier !== 'undefined') {
                Classifier.loadGradCAM(state.currentFile.classify);
            }
        });

        // Sample images  
        document.querySelectorAll('.sample-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const sampleName = btn.dataset.sample;
                showToast(`Loading sample "${sampleName}" image…`, 'info', 2000);
                loadSampleImage(sampleName);
            });
        });

        // Health check
        checkHealth();
        setInterval(checkHealth, 30000);

        // Welcome toast
        setTimeout(() => {
            showToast('Welcome to AI Vision Studio! Upload an image to get started.', 'info', 5000);
        }, 800);
    }

    // ─── Sample Image Loader ───
    async function loadSampleImage(name) {
        // Map of samples that have real images on the server
        const realImages = {
            dog: '/static/assets/sample_images/dog.png',
            car: '/static/assets/sample_images/street.png',
        };

        if (realImages[name]) {
            try {
                const res = await fetch(realImages[name]);
                const blob = await res.blob();
                const file = new File([blob], `sample_${name}.png`, { type: 'image/png' });
                if (state.activeTab === 'classify') {
                    showClassifyPreview(file);
                } else if (state.activeTab === 'detect') {
                    showDetectPreview(file);
                }
                return;
            } catch (err) {
                // Fall through to canvas fallback
            }
        }

        // Canvas fallback for samples without real images
        const canvas = document.createElement('canvas');
        canvas.width = 224;
        canvas.height = 224;
        const ctx = canvas.getContext('2d');

        const colors = {
            cat: ['#7c3aed', '🐱'],
            dog: ['#06b6d4', '🐕'],
            car: ['#ec4899', '🚗'],
            flower: ['#10b981', '🌸']
        };

        const [color, emoji] = colors[name] || ['#7c3aed', '📷'];

        ctx.fillStyle = '#1a1a2e';
        ctx.fillRect(0, 0, 224, 224);
        ctx.fillStyle = color;
        ctx.globalAlpha = 0.2;
        ctx.fillRect(0, 0, 224, 224);
        ctx.globalAlpha = 1;
        ctx.font = '80px serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(emoji, 112, 100);
        ctx.font = '16px Inter, sans-serif';
        ctx.fillStyle = '#94a3b8';
        ctx.fillText(`Sample: ${name}`, 112, 180);

        canvas.toBlob((blob) => {
            const file = new File([blob], `sample_${name}.png`, { type: 'image/png' });
            if (state.activeTab === 'classify') {
                showClassifyPreview(file);
            } else if (state.activeTab === 'detect') {
                showDetectPreview(file);
            }
        }, 'image/png');
    }

    // ─── Public API ───
    return {
        init,
        state,
        apiFetch,
        showToast,
        formatBytes,
        formatTime,
        formatParams,
        debounce,
        clearClassify,
        clearDetect
    };
})();

// ─── Bootstrap ───
document.addEventListener('DOMContentLoaded', App.init);
