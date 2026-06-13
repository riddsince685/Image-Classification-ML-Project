/* ═══════════════════════════════════════════════════════════════
   AI Vision Studio — Architecture Explorer Module
   ═══════════════════════════════════════════════════════════════ */

'use strict';

const Explorer = (() => {
    let initialized = false;
    let modelData = null;
    let selectedLayerIndex = -1;
    let pulseAnimationId = null;

    // Layer type → color mapping
    const TYPE_COLORS = {
        'Conv2D': '#7c3aed',
        'DepthwiseConv2D': '#8b5cf6',
        'SeparableConv2D': '#a78bfa',
        'Dense': '#06b6d4',
        'GlobalAveragePooling2D': '#ec4899',
        'MaxPooling2D': '#ec4899',
        'AveragePooling2D': '#ec4899',
        'BatchNormalization': '#f97316',
        'Dropout': '#64748b',
        'Flatten': '#64748b',
        'Activation': '#eab308',
        'Add': '#10b981',
        'Concatenate': '#10b981',
        'ReLU': '#eab308',
        'Softmax': '#3b82f6',
        'InputLayer': '#22d3ee',
        'Rescaling': '#64748b',
        'ZeroPadding2D': '#64748b',
    };

    function getLayerColor(layerType) {
        // Exact match
        if (TYPE_COLORS[layerType]) return TYPE_COLORS[layerType];
        // Partial match
        for (const [key, color] of Object.entries(TYPE_COLORS)) {
            if (layerType.toLowerCase().includes(key.toLowerCase())) return color;
        }
        return '#64748b';
    }

    // ─── Init ───
    async function init() {
        if (initialized) return;

        const loading = document.getElementById('explorer-loading');
        loading.classList.remove('hidden');

        try {
            const response = await App.apiFetch('/api/model-info');
            modelData = response.data;

            document.getElementById('explorer-model-name').textContent = modelData.model_name || 'Model';
            document.getElementById('explorer-param-count').textContent = App.formatParams(modelData.total_params) + ' params';

            // Update dashboard
            const dashParams = document.getElementById('dash-total-params');
            if (dashParams) dashParams.textContent = App.formatParams(modelData.total_params);
            const dashName = document.getElementById('dash-model-name');
            if (dashName) dashName.textContent = modelData.model_name || 'Model';

            renderDiagram(modelData.layers);
            initialized = true;

        } catch (err) {
            App.showToast(`Failed to load model info: ${err.message}`, 'error');
            document.getElementById('explorer-model-name').textContent = 'Error';
        } finally {
            loading.classList.add('hidden');
        }
    }

    // ─── Render SVG Network Diagram ───
    function renderDiagram(layers) {
        const svg = document.getElementById('explorer-svg');
        const ns = 'http://www.w3.org/2000/svg';

        // Configuration
        const nodeWidth = 160;
        const nodeHeight = 48;
        const gapX = 24;
        const gapY = 16;
        const paddingX = 40;
        const paddingY = 40;
        const nodesPerRow = 5;

        // Filter to significant layers (limit to ~50 for readability)
        const significantTypes = ['Conv2D', 'DepthwiseConv2D', 'SeparableConv2D', 'Dense',
            'GlobalAveragePooling2D', 'MaxPooling2D', 'AveragePooling2D',
            'BatchNormalization', 'Add', 'Concatenate', 'InputLayer',
            'Dropout', 'Flatten', 'Activation', 'ReLU', 'Softmax', 'Rescaling'];

        let filteredLayers = layers.filter(l =>
            significantTypes.some(t => l.type && l.type.includes(t))
        );

        // If too many, sample
        if (filteredLayers.length > 60) {
            const step = Math.ceil(filteredLayers.length / 50);
            const sampled = [];
            for (let i = 0; i < filteredLayers.length; i++) {
                if (i % step === 0 || i === 0 || i === filteredLayers.length - 1) {
                    sampled.push(filteredLayers[i]);
                }
            }
            filteredLayers = sampled;
        }

        // If no layers at all, use all layers limited
        if (filteredLayers.length === 0) {
            filteredLayers = layers.slice(0, 50);
        }

        const totalRows = Math.ceil(filteredLayers.length / nodesPerRow);
        const svgWidth = paddingX * 2 + nodesPerRow * (nodeWidth + gapX) - gapX;
        const svgHeight = paddingY * 2 + totalRows * (nodeHeight + gapY) - gapY + 60;

        svg.setAttribute('viewBox', `0 0 ${svgWidth} ${svgHeight}`);
        svg.setAttribute('width', svgWidth);
        svg.setAttribute('height', svgHeight);
        svg.innerHTML = '';

        // Defs for gradients and filters
        const defs = document.createElementNS(ns, 'defs');

        // Glow filter
        const filter = document.createElementNS(ns, 'filter');
        filter.setAttribute('id', 'glow');
        filter.innerHTML = `
            <feGaussianBlur stdDeviation="3" result="blur"/>
            <feMerge><feMergeNode in="blur"/><feMergeNode in="SourceGraphic"/></feMerge>
        `;
        defs.appendChild(filter);

        // Flow gradient
        const flowGrad = document.createElementNS(ns, 'linearGradient');
        flowGrad.setAttribute('id', 'flow-gradient');
        flowGrad.innerHTML = `
            <stop offset="0%" stop-color="#7c3aed" stop-opacity="0.6"/>
            <stop offset="100%" stop-color="#06b6d4" stop-opacity="0.6"/>
        `;
        defs.appendChild(flowGrad);

        svg.appendChild(defs);

        // Compute node positions
        const nodePositions = [];
        filteredLayers.forEach((layer, i) => {
            const row = Math.floor(i / nodesPerRow);
            const col = i % nodesPerRow;
            // Serpentine layout
            const actualCol = row % 2 === 0 ? col : (nodesPerRow - 1 - col);

            const x = paddingX + actualCol * (nodeWidth + gapX);
            const y = paddingY + row * (nodeHeight + gapY);
            nodePositions.push({ x, y, layer, index: i });
        });

        // Draw connections
        for (let i = 0; i < nodePositions.length - 1; i++) {
            const from = nodePositions[i];
            const to = nodePositions[i + 1];

            const line = document.createElementNS(ns, 'line');
            line.setAttribute('x1', from.x + nodeWidth / 2);
            line.setAttribute('y1', from.y + nodeHeight);
            line.setAttribute('x2', to.x + nodeWidth / 2);
            line.setAttribute('y2', to.y);
            line.setAttribute('stroke', 'rgba(255,255,255,0.06)');
            line.setAttribute('stroke-width', '1.5');
            svg.appendChild(line);

            // Animated data flow line
            const flowLine = document.createElementNS(ns, 'line');
            flowLine.setAttribute('x1', from.x + nodeWidth / 2);
            flowLine.setAttribute('y1', from.y + nodeHeight);
            flowLine.setAttribute('x2', to.x + nodeWidth / 2);
            flowLine.setAttribute('y2', to.y);
            flowLine.setAttribute('stroke', 'url(#flow-gradient)');
            flowLine.setAttribute('stroke-width', '1.5');
            flowLine.setAttribute('class', 'data-flow-line');
            flowLine.style.animationDelay = `${i * 0.08}s`;
            svg.appendChild(flowLine);
        }

        // Draw nodes
        nodePositions.forEach(({ x, y, layer, index }) => {
            const color = getLayerColor(layer.type || '');
            const group = document.createElementNS(ns, 'g');
            group.setAttribute('class', 'layer-node');
            group.setAttribute('data-index', index);
            group.style.cursor = 'pointer';

            // Node background
            const rect = document.createElementNS(ns, 'rect');
            rect.setAttribute('x', x);
            rect.setAttribute('y', y);
            rect.setAttribute('width', nodeWidth);
            rect.setAttribute('height', nodeHeight);
            rect.setAttribute('rx', '10');
            rect.setAttribute('ry', '10');
            rect.setAttribute('fill', color + '18');
            rect.setAttribute('stroke', color + '60');
            rect.setAttribute('stroke-width', '1.5');
            group.appendChild(rect);

            // Color accent bar
            const accent = document.createElementNS(ns, 'rect');
            accent.setAttribute('x', x);
            accent.setAttribute('y', y);
            accent.setAttribute('width', '4');
            accent.setAttribute('height', nodeHeight);
            accent.setAttribute('rx', '2');
            accent.setAttribute('fill', color);
            group.appendChild(accent);

            // Layer type text
            const typeText = document.createElementNS(ns, 'text');
            typeText.setAttribute('x', x + 14);
            typeText.setAttribute('y', y + 18);
            typeText.setAttribute('fill', '#f1f5f9');
            typeText.setAttribute('font-size', '11');
            typeText.setAttribute('font-weight', '600');
            typeText.setAttribute('font-family', 'Inter, sans-serif');
            typeText.textContent = truncateText(layer.type || 'Layer', 18);
            group.appendChild(typeText);

            // Layer name / shape text
            const nameText = document.createElementNS(ns, 'text');
            nameText.setAttribute('x', x + 14);
            nameText.setAttribute('y', y + 34);
            nameText.setAttribute('fill', '#64748b');
            nameText.setAttribute('font-size', '9');
            nameText.setAttribute('font-family', 'Inter, sans-serif');
            const shapeStr = layer.output_shape || layer.name || '';
            nameText.textContent = truncateText(shapeStr, 22);
            group.appendChild(nameText);

            // Params badge (if any)
            if (layer.params && layer.params > 0) {
                const badgeW = 40;
                const badgeX = x + nodeWidth - badgeW - 8;
                const badgeY = y + 8;

                const badge = document.createElementNS(ns, 'rect');
                badge.setAttribute('x', badgeX);
                badge.setAttribute('y', badgeY);
                badge.setAttribute('width', badgeW);
                badge.setAttribute('height', '16');
                badge.setAttribute('rx', '8');
                badge.setAttribute('fill', color + '30');
                group.appendChild(badge);

                const badgeText = document.createElementNS(ns, 'text');
                badgeText.setAttribute('x', badgeX + badgeW / 2);
                badgeText.setAttribute('y', badgeY + 11);
                badgeText.setAttribute('text-anchor', 'middle');
                badgeText.setAttribute('fill', color);
                badgeText.setAttribute('font-size', '8');
                badgeText.setAttribute('font-weight', '700');
                badgeText.setAttribute('font-family', 'Inter, sans-serif');
                badgeText.textContent = App.formatParams(layer.params);
                group.appendChild(badgeText);
            }

            // Click handler
            group.addEventListener('click', () => selectLayer(index, filteredLayers));

            svg.appendChild(group);
        });

        // Start data pulse animation
        startDataPulse();
    }

    function truncateText(text, max) {
        if (!text) return '';
        return text.length > max ? text.substring(0, max - 1) + '…' : text;
    }

    // ─── Select Layer ───
    function selectLayer(index, layers) {
        selectedLayerIndex = index;
        const layer = layers[index];
        const sidebar = document.getElementById('explorer-layer-info');

        // Highlight node
        document.querySelectorAll('.layer-node').forEach(n => n.classList.remove('selected'));
        const node = document.querySelector(`.layer-node[data-index="${index}"]`);
        if (node) node.classList.add('selected');

        // Build detail view
        const details = [
            { label: 'Name', value: layer.name || '—' },
            { label: 'Type', value: layer.type || '—' },
            { label: 'Output Shape', value: layer.output_shape || '—' },
            { label: 'Parameters', value: layer.params ? layer.params.toLocaleString() : '0' },
        ];

        if (layer.filters) details.push({ label: 'Filters', value: layer.filters });
        if (layer.kernel_size) details.push({ label: 'Kernel Size', value: layer.kernel_size });
        if (layer.activation) details.push({ label: 'Activation', value: layer.activation });

        const color = getLayerColor(layer.type || '');

        sidebar.innerHTML = `
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:16px;padding-bottom:12px;border-bottom:1px solid var(--glass-border)">
                <span style="width:12px;height:12px;border-radius:4px;background:${color};flex-shrink:0"></span>
                <span style="font-weight:700;font-size:0.95rem;color:var(--text-primary)">${layer.type || 'Layer'}</span>
            </div>
            <div class="layer-detail-grid">
                ${details.map(d => `
                    <div class="layer-detail-item">
                        <span class="layer-detail-label">${d.label}</span>
                        <span class="layer-detail-value">${d.value}</span>
                    </div>
                `).join('')}
            </div>
        `;
    }

    // ─── Data Pulse Animation ───
    function startDataPulse() {
        // The CSS handles the flow animation via .data-flow-line
        // Add periodic "bright pulse" traversal
        function pulse() {
            const flowLines = document.querySelectorAll('.data-flow-line');
            if (flowLines.length === 0) return;

            let i = 0;
            const interval = setInterval(() => {
                if (i > 0) {
                    flowLines[i - 1].style.strokeOpacity = '';
                }
                if (i >= flowLines.length) {
                    clearInterval(interval);
                    return;
                }
                flowLines[i].style.strokeOpacity = '1';
                i++;
            }, 60);
        }

        // Pulse every 5 seconds
        pulse();
        pulseAnimationId = setInterval(pulse, 5000);
    }

    // ─── Public API ───
    return {
        init,
        get modelData() { return modelData; }
    };
})();
