/* ═══════════════════════════════════════════════════════════════
   AI Vision Studio — Dashboard Charts Module (Chart.js)
   ═══════════════════════════════════════════════════════════════ */

'use strict';

const Charts = (() => {
    let initialized = false;
    let charts = {};

    // Inference time history
    const inferenceHistory = {
        classify: [],
        detect: []
    };

    // ─── Chart.js Dark Theme Defaults ───
    function setDefaults() {
        Chart.defaults.color = '#94a3b8';
        Chart.defaults.borderColor = 'rgba(255, 255, 255, 0.06)';
        Chart.defaults.font.family = "'Inter', sans-serif";
        Chart.defaults.font.size = 12;
        Chart.defaults.plugins.legend.labels.usePointStyle = true;
        Chart.defaults.plugins.legend.labels.pointStyleWidth = 10;
        Chart.defaults.plugins.legend.labels.padding = 16;
        Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(20, 20, 30, 0.95)';
        Chart.defaults.plugins.tooltip.borderColor = 'rgba(255, 255, 255, 0.1)';
        Chart.defaults.plugins.tooltip.borderWidth = 1;
        Chart.defaults.plugins.tooltip.cornerRadius = 8;
        Chart.defaults.plugins.tooltip.padding = 12;
        Chart.defaults.plugins.tooltip.titleFont = { weight: '600' };
        Chart.defaults.animation.duration = 800;
        Chart.defaults.animation.easing = 'easeOutQuart';
    }

    // ─── Create Gradient ───
    function createGradient(ctx, colors) {
        const gradient = ctx.createLinearGradient(0, 0, 0, 250);
        gradient.addColorStop(0, colors[0]);
        gradient.addColorStop(1, colors[1]);
        return gradient;
    }

    // ─── Init All Charts ───
    function init() {
        if (initialized) return;
        setDefaults();

        initInferenceTimeChart();
        initConfidenceDistChart();
        initDetectionClassChart();
        initModelRadarChart();

        initialized = true;
    }

    // ─── 1. Inference Time Comparison (Bar) ───
    function initInferenceTimeChart() {
        const ctx = document.getElementById('chart-inference-time')?.getContext('2d');
        if (!ctx) return;

        charts.inferenceTime = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Classification',
                        data: [],
                        backgroundColor: createGradient(ctx, ['rgba(124, 58, 237, 0.7)', 'rgba(124, 58, 237, 0.2)']),
                        borderColor: '#7c3aed',
                        borderWidth: 1,
                        borderRadius: 6,
                        barThickness: 28,
                    },
                    {
                        label: 'Detection',
                        data: [],
                        backgroundColor: createGradient(ctx, ['rgba(6, 182, 212, 0.7)', 'rgba(6, 182, 212, 0.2)']),
                        borderColor: '#06b6d4',
                        borderWidth: 1,
                        borderRadius: 6,
                        barThickness: 28,
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'top' },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => `${ctx.dataset.label}: ${ctx.parsed.y.toFixed(1)}ms`
                        }
                    }
                },
                scales: {
                    x: {
                        grid: { display: false },
                        ticks: { color: '#64748b' }
                    },
                    y: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255,255,255,0.04)' },
                        ticks: {
                            color: '#64748b',
                            callback: v => v + 'ms'
                        },
                        title: {
                            display: true,
                            text: 'Time (ms)',
                            color: '#64748b'
                        }
                    }
                }
            }
        });
    }

    // ─── 2. Confidence Distribution (Doughnut) ───
    function initConfidenceDistChart() {
        const ctx = document.getElementById('chart-confidence-dist')?.getContext('2d');
        if (!ctx) return;

        charts.confidenceDist = new Chart(ctx, {
            type: 'doughnut',
            data: {
                labels: ['90-100%', '70-90%', '50-70%', '30-50%', '0-30%'],
                datasets: [{
                    data: [0, 0, 0, 0, 0],
                    backgroundColor: [
                        'rgba(16, 185, 129, 0.8)',
                        'rgba(6, 182, 212, 0.8)',
                        'rgba(124, 58, 237, 0.8)',
                        'rgba(234, 179, 8, 0.8)',
                        'rgba(239, 68, 68, 0.8)',
                    ],
                    borderColor: 'rgba(10, 10, 15, 0.8)',
                    borderWidth: 2,
                    hoverOffset: 8,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '65%',
                plugins: {
                    legend: {
                        position: 'right',
                        labels: { font: { size: 11 } }
                    },
                    tooltip: {
                        callbacks: {
                            label: (ctx) => `${ctx.label}: ${ctx.parsed} predictions`
                        }
                    }
                }
            }
        });
    }

    // ─── 3. Detection Class Distribution (Horizontal Bar) ───
    function initDetectionClassChart() {
        const ctx = document.getElementById('chart-detection-classes')?.getContext('2d');
        if (!ctx) return;

        charts.detectionClasses = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: [],
                datasets: [{
                    label: 'Count',
                    data: [],
                    backgroundColor: [
                        'rgba(124, 58, 237, 0.7)',
                        'rgba(6, 182, 212, 0.7)',
                        'rgba(236, 72, 153, 0.7)',
                        'rgba(249, 115, 22, 0.7)',
                        'rgba(16, 185, 129, 0.7)',
                        'rgba(59, 130, 246, 0.7)',
                        'rgba(234, 179, 8, 0.7)',
                        'rgba(239, 68, 68, 0.7)',
                    ],
                    borderRadius: 6,
                    borderWidth: 0,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                indexAxis: 'y',
                plugins: {
                    legend: { display: false }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        grid: { color: 'rgba(255,255,255,0.04)' },
                        ticks: {
                            color: '#64748b',
                            stepSize: 1
                        }
                    },
                    y: {
                        grid: { display: false },
                        ticks: {
                            color: '#94a3b8',
                            font: { weight: '600' }
                        }
                    }
                }
            }
        });
    }

    // ─── 4. Model Characteristics (Radar) ───
    function initModelRadarChart() {
        const ctx = document.getElementById('chart-model-radar')?.getContext('2d');
        if (!ctx) return;

        charts.modelRadar = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: ['Speed', 'Accuracy', 'Model Size', 'Parameters', 'Versatility', 'Efficiency'],
                datasets: [{
                    label: 'MobileNetV2',
                    data: [88, 71, 90, 85, 80, 92],
                    backgroundColor: 'rgba(124, 58, 237, 0.15)',
                    borderColor: '#7c3aed',
                    borderWidth: 2,
                    pointBackgroundColor: '#7c3aed',
                    pointBorderColor: '#fff',
                    pointBorderWidth: 1,
                    pointRadius: 4,
                    pointHoverRadius: 6,
                }, {
                    label: 'ResNet50',
                    data: [55, 92, 40, 35, 85, 50],
                    backgroundColor: 'rgba(6, 182, 212, 0.1)',
                    borderColor: '#06b6d4',
                    borderWidth: 2,
                    pointBackgroundColor: '#06b6d4',
                    pointBorderColor: '#fff',
                    pointBorderWidth: 1,
                    pointRadius: 4,
                    pointHoverRadius: 6,
                    borderDash: [5, 5],
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'top' }
                },
                scales: {
                    r: {
                        angleLines: { color: 'rgba(255,255,255,0.06)' },
                        grid: { color: 'rgba(255,255,255,0.06)' },
                        pointLabels: {
                            color: '#94a3b8',
                            font: { size: 11, weight: '500' }
                        },
                        ticks: {
                            display: false,
                            stepSize: 20
                        },
                        suggestedMin: 0,
                        suggestedMax: 100,
                    }
                }
            }
        });
    }

    // ─── Update Classification Charts ───
    function updateClassificationCharts(data) {
        const { predictions, inference_time } = data;
        const timeMs = inference_time * 1000;

        // Update inference time
        inferenceHistory.classify.push(timeMs);
        if (inferenceHistory.classify.length > 10) inferenceHistory.classify.shift();

        if (charts.inferenceTime) {
            const labels = [];
            const classData = [];
            const detectData = [];
            const maxLen = Math.max(inferenceHistory.classify.length, inferenceHistory.detect.length);

            for (let i = 0; i < maxLen; i++) {
                labels.push(`Run ${i + 1}`);
                classData.push(inferenceHistory.classify[i] || null);
                detectData.push(inferenceHistory.detect[i] || null);
            }

            charts.inferenceTime.data.labels = labels;
            charts.inferenceTime.data.datasets[0].data = classData;
            charts.inferenceTime.data.datasets[1].data = detectData;
            charts.inferenceTime.update();

            document.getElementById('chart-inference-caption').textContent =
                `Last classification: ${timeMs.toFixed(1)}ms`;
        }

        // Update confidence distribution
        if (charts.confidenceDist && predictions) {
            const buckets = [0, 0, 0, 0, 0]; // 90-100, 70-90, 50-70, 30-50, 0-30
            predictions.forEach(p => {
                const c = p.confidence * 100;
                if (c >= 90) buckets[0]++;
                else if (c >= 70) buckets[1]++;
                else if (c >= 50) buckets[2]++;
                else if (c >= 30) buckets[3]++;
                else buckets[4]++;
            });

            charts.confidenceDist.data.datasets[0].data = buckets;
            charts.confidenceDist.update();

            document.getElementById('chart-confidence-caption').textContent =
                `Top prediction: ${(predictions[0]?.confidence * 100).toFixed(1)}% confidence`;
        }
    }

    // ─── Update Detection Charts ───
    function updateDetectionCharts(data) {
        const { detections, count, inference_time } = data;
        const timeMs = inference_time * 1000;

        // Update inference time
        inferenceHistory.detect.push(timeMs);
        if (inferenceHistory.detect.length > 10) inferenceHistory.detect.shift();

        if (charts.inferenceTime) {
            const labels = [];
            const classData = [];
            const detectData = [];
            const maxLen = Math.max(inferenceHistory.classify.length, inferenceHistory.detect.length);

            for (let i = 0; i < maxLen; i++) {
                labels.push(`Run ${i + 1}`);
                classData.push(inferenceHistory.classify[i] || null);
                detectData.push(inferenceHistory.detect[i] || null);
            }

            charts.inferenceTime.data.labels = labels;
            charts.inferenceTime.data.datasets[0].data = classData;
            charts.inferenceTime.data.datasets[1].data = detectData;
            charts.inferenceTime.update();
        }

        // Update detection class distribution
        if (charts.detectionClasses && detections) {
            const classCounts = {};
            detections.forEach(d => {
                classCounts[d.class] = (classCounts[d.class] || 0) + 1;
            });

            const sortedClasses = Object.entries(classCounts)
                .sort((a, b) => b[1] - a[1])
                .slice(0, 10);

            charts.detectionClasses.data.labels = sortedClasses.map(([cls]) => cls);
            charts.detectionClasses.data.datasets[0].data = sortedClasses.map(([, cnt]) => cnt);
            charts.detectionClasses.update();

            document.getElementById('chart-detection-caption').textContent =
                `${count} objects detected across ${Object.keys(classCounts).length} classes`;
        }
    }

    // ─── Public API ───
    return {
        init,
        updateClassificationCharts,
        updateDetectionCharts
    };
})();
