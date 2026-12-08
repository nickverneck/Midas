<script lang="ts">
	import { onMount } from 'svelte';
	import type { BufferGeometry, Group, Mesh, Points, WebGLRenderer } from 'three';
	import type { TopologyRun, TopologyScalar, TopologySnapshot } from './sweep-topology';
	export let jobId: string | undefined = undefined;
	export let snapshot: TopologySnapshot | undefined = undefined;
	export let onOpenReplay: ((jobId: string, runId: string) => void) | undefined = undefined;
	export let title = 'Parameter landscape';
	export let description = 'Candidate outcomes across the sweep dimensions.';
	export let allowSurface = true;
	export let metricOptions: Array<{ key: keyof TopologyRun['metrics']; label: string }> | undefined = undefined;
	export let defaultMetric: keyof TopologyRun['metrics'] = 'netPnl';

	type MetricKey = keyof TopologyRun['metrics'];
	const defaultMetrics: Array<{ key: MetricKey; label: string }> = [
		{ key: 'netPnl', label: 'Net P&L' }, { key: 'grossPnl', label: 'Gross P&L' },
		{ key: 'fees', label: 'Fees' }, { key: 'maxDrawdown', label: 'Max drawdown' },
		{ key: 'tradeCount', label: 'Trade count' }, { key: 'fillCount', label: 'Fill count' }
	];
	let metrics = defaultMetrics;
	let metricTouched = false;
	$: metrics = metricOptions?.length ? metricOptions : defaultMetrics;
	let fetched: TopologySnapshot | undefined;
	let error = '';
	let loading = false;
	let activeJob = '';
	let xPath = '';
	let yPath = '';
	let metricKey: MetricKey = 'netPnl';
	let canvasHost: HTMLDivElement;
	let renderer: WebGLRenderer | undefined;
	let scene: Group | undefined;
	let camera: import('three').PerspectiveCamera | undefined;
	let resizeObserver: ResizeObserver | undefined;
	let threeReady = false;
	let webglFailed = false;
	let renderError = '';
	let bestRun: TopologyRun | undefined;
	let bestMetric: number | undefined;
	let pointRuns: TopologyRun[] = [];
	let selectedRunId = '';
	let previewRunId = '';
	let selectedCandidate: TopologyRun | undefined;
	let previewCandidate: TopologyRun | undefined;
	let requestSequence = 0;
	let pollTimer: ReturnType<typeof setTimeout> | undefined;
	let disposed = false;
	let lastRenderKey = '';
	let geometry: BufferGeometry | undefined;
	let surfaceGeometry: BufferGeometry | undefined;
	let pointCloud: Points | undefined;
	let surface: Mesh | undefined;
	let bestMarker: import('three').Mesh | undefined;
	let selectedMarker: import('three').Mesh | undefined;
	let pointerHandlers: { move: (event: PointerEvent) => void; leave: () => void; click: (event: MouseEvent) => void } | undefined;
	let controls: import('three/examples/jsm/controls/OrbitControls.js').OrbitControls | undefined;
	let contextLostHandler: ((event: Event) => void) | undefined;
	let contextRestoredHandler: (() => void) | undefined;
	let surfaceNotice = '';
	type ChartPoint = { run: TopologyRun; x: number; y: number; color: string; label: string; winner: boolean };
	let fallbackPoints: ChartPoint[] = [];
	let fallbackXLabel = '';
	let fallbackYLabel = '';
	$: if (!metricTouched && metricOptions?.length && metrics.some((metric) => metric.key === defaultMetric)) metricKey = defaultMetric;
	$: if (!metrics.some((metric) => metric.key === metricKey)) metricKey = metrics.find((metric) => metric.key === defaultMetric)?.key ?? metrics[0]?.key ?? 'netPnl';

	$: data = snapshot ?? fetched;
	$: if (data) {
		if (!data.axes.some((axis) => axis.path === xPath)) xPath = data.axes[0]?.path ?? '';
		if (!data.axes.some((axis) => axis.path === yPath) || yPath === xPath) yPath = data.axes.find((axis) => axis.path !== xPath)?.path ?? '';
	}
	$: if (data && threeReady && !webglFailed) {
		const renderKey = JSON.stringify({
			sweepId: data.sweepId, xPath, yPath, metricKey, selectedRunId,
			axes: data.axes.map((axis) => [axis.path, axis.values]),
			runs: data.runs.map((run) => [run.runId, run.status, run.metrics[metricKey], run.parameters])
		});
		if (renderKey !== lastRenderKey) { lastRenderKey = renderKey; draw(data); }
	}
	$: fallbackModel = data ? makeFallbackModel(data) : undefined;
	$: if (fallbackModel && (!threeReady || webglFailed)) {
		pointRuns = fallbackModel.valid.map((item) => item.run);
		bestRun = fallbackModel.winner?.run;
		bestMetric = fallbackModel.winner?.metric ?? undefined;
		fallbackPoints = fallbackModel.points;
		fallbackXLabel = fallbackModel.xLabel;
		fallbackYLabel = fallbackModel.yLabel;
	}
	$: selectedCandidate = selectedRunId ? data?.runs.find((run) => run.runId === selectedRunId) : bestRun;
	$: previewCandidate = previewRunId ? data?.runs.find((run) => run.runId === previewRunId) : undefined;
	$: canOpenReplay = !!jobId && !!onOpenReplay && !!selectedCandidate && isCompletedCandidate(selectedCandidate) && ['complete', 'completed', 'done'].includes((data?.status ?? '').toLowerCase());
	$: if (data && selectedRunId) {
		const pinned = data.runs.find((run) => run.runId === selectedRunId);
		if (!pinned || !isCompletedCandidate(pinned)) { selectedRunId = ''; previewRunId = ''; }
	}
	$: if (jobId !== activeJob) {
		activeJob = jobId ?? '';
		selectedRunId = '';
		previewRunId = '';
		requestSequence++;
		if (pollTimer) clearTimeout(pollTimer);
		fetched = undefined; error = '';
		if (activeJob && !snapshot) void loadTopology(activeJob, requestSequence);
	}

	function terminal(status: string) { return ['completed', 'complete', 'done', 'failed', 'cancelled', 'canceled', 'stopped'].includes(status.toLowerCase()); }
	function isCompletedCandidate(run: TopologyRun) { return ['completed', 'complete', 'done'].includes(run.status.toLowerCase()); }
	async function loadTopology(id: string, sequence: number) {
		if (sequence !== requestSequence || disposed || snapshot) return;
		loading = !fetched;
		try {
			const response = await fetch(`/api/strategy/jobs/${encodeURIComponent(id)}/topology`, { cache: 'no-store' });
			const body = await response.json();
			if (!response.ok) throw new Error(body.error ?? `Topology request failed (${response.status}).`);
			if (sequence !== requestSequence || disposed) return;
			fetched = normalizeTopology(body); error = '';
			if (!terminal(fetched.status)) pollTimer = setTimeout(() => void loadTopology(id, sequence), 900);
		} catch (cause) {
			if (sequence === requestSequence) {
				error = cause instanceof Error ? cause.message : 'Unable to load sweep topology.';
				if (!disposed && !snapshot) pollTimer = setTimeout(() => void loadTopology(id, sequence), 900);
			}
		} finally { if (sequence === requestSequence) loading = false; }
	}
	function normalizeTopology(value: unknown): TopologySnapshot {
		const dto = value as {
			sweepId?: string; status?: string;
			parameterAxes?: TopologySnapshot['axes']; candidates?: TopologyRun[];
			plannedCount?: number; completedCount?: number; failedCount?: number; skippedCount?: number; pendingCount?: number;
		};
		return {
			sweepId: dto.sweepId ?? '', status: dto.status ?? 'unknown',
			axes: Array.isArray(dto.parameterAxes) ? dto.parameterAxes : [],
			runs: Array.isArray(dto.candidates) ? dto.candidates : [],
			counts: {
				planned: dto.plannedCount ?? 0, completed: dto.completedCount ?? 0,
				failed: dto.failedCount ?? 0, skipped: dto.skippedCount ?? 0, pending: dto.pendingCount ?? 0
			}
		};
	}
	function numericValues(axis: { values: TopologyScalar[] }) { return axis.values.length > 0 && axis.values.every((value) => typeof value === 'number' && Number.isFinite(value)); }
	function makeFallbackModel(model: TopologySnapshot) {
		const xAxis = model.axes.find((axis) => axis.path === xPath);
		const yAxis = model.axes.find((axis) => axis.path === yPath);
		const candidates = model.runs.map((run) => ({ run, xValue: axisValue(run, xPath), yValue: yPath ? axisValue(run, yPath) : undefined, metric: run.metrics[metricKey] }))
			.filter((item) => typeof item.metric === 'number' && Number.isFinite(item.metric) && isCompletedCandidate(item.run));
		const higherIsBetter = metricKey !== 'fees' && metricKey !== 'maxDrawdown';
		const better = (candidate: number, current: number) => higherIsBetter ? candidate > current : candidate < current;
		const categories = (axis: typeof xAxis) => new Map((axis?.values ?? []).map((value, index) => [String(value), index]));
		const xCategories = categories(xAxis), yCategories = categories(yAxis);
		const coordinate = (value: TopologyScalar | undefined, axis: typeof xAxis, category: Map<string, number>): number | undefined => {
			if (value === undefined || value === null) return undefined;
			if (axis && numericValues(axis)) return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
			return category.get(String(value));
		};
		const singleAxis = !yPath;
		const valid = candidates.filter((item) => coordinate(item.xValue, xAxis, xCategories) !== undefined && (singleAxis || coordinate(item.yValue, yAxis, yCategories) !== undefined));
		let winner: typeof valid[number] | undefined;
		for (const item of valid) if (!winner || better(item.metric as number, winner.metric as number)) winner = item;
		const rawX = valid.map((item) => coordinate(item.xValue, xAxis, xCategories)!);
		const rawY = valid.map((item) => singleAxis ? item.metric as number : coordinate(item.yValue, yAxis, yCategories)!);
		const minX = rawX.length ? Math.min(...rawX) : 0, maxX = rawX.length ? Math.max(...rawX) : 1;
		const minY = rawY.length ? Math.min(...rawY) : 0, maxY = rawY.length ? Math.max(...rawY) : 1;
		const px = (value: number) => 38 + (maxX === minX ? 0.5 : (value - minX) / (maxX - minX)) * 644;
		const py = (value: number) => 286 - (maxY === minY ? 0.5 : (value - minY) / (maxY - minY)) * 244;
		const metricValues = valid.map((item) => item.metric as number);
		const minMetric = metricValues.length ? Math.min(...metricValues) : 0, maxMetric = metricValues.length ? Math.max(...metricValues) : 1;
		const points = valid.map((item, index) => {
			const fraction = maxMetric === minMetric ? 0.5 : ((item.metric as number) - minMetric) / (maxMetric - minMetric);
			const score = higherIsBetter ? fraction : 1 - fraction;
			const hue = 0.09 + 0.22 * score;
			return {
				run: item.run, x: px(rawX[index]), y: py(rawY[index]),
				color: `hsl(${Math.round(hue * 360)} 28% 45%)`,
				label: `${item.run.runId}; ${xPath.split('.').at(-1)} ${String(item.xValue)}${singleAxis ? '' : `; ${yPath.split('.').at(-1)} ${String(item.yValue)}`}; ${metrics.find((metric) => metric.key === metricKey)?.label ?? metricKey} ${format(item.metric as number)}`,
				winner: item.run.runId === winner?.run.runId
			};
		});
		return { valid, winner, points, xLabel: xPath || 'Candidate', yLabel: singleAxis ? metrics.find((metric) => metric.key === metricKey)?.label ?? metricKey : yPath };
	}
	function axisValue(run: TopologyRun, path: string): TopologyScalar | undefined {
		if (Object.prototype.hasOwnProperty.call(run.parameters, path)) return run.parameters[path] as TopologyScalar;
		const last = path.split('.').at(-1);
		return last ? run.parameters[last] as TopologyScalar | undefined : undefined;
	}
	function format(value: number | undefined) { return value === undefined ? '—' : new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 }).format(value); }
	function selectAxis(axis: 'x' | 'y', value: string) {
		if (axis === 'x') { xPath = value; if (xPath === yPath) yPath = data?.axes.find((item) => item.path !== xPath)?.path ?? ''; }
		else yPath = value;
		lastRenderKey = '';
	}
	function selectMetric(value: string) { metricTouched = true; metricKey = value as MetricKey; lastRenderKey = ''; }
	function pinCandidate(run: TopologyRun) { selectedRunId = run.runId; previewRunId = run.runId; lastRenderKey = ''; }
	function openReplay() { if (canOpenReplay && jobId && selectedCandidate) onOpenReplay?.(jobId, selectedCandidate.runId); }
	function handlePlotKeydown(event: KeyboardEvent) {
		if (!pointRuns.length) return;
		const anchorId = selectedRunId || bestRun?.runId;
		const anchorIndex = pointRuns.findIndex((run) => run.runId === anchorId);
		let nextIndex = anchorIndex >= 0 ? anchorIndex : 0;
		if (event.key === 'ArrowRight' || event.key === 'ArrowDown') nextIndex = (nextIndex + 1) % pointRuns.length;
		else if (event.key === 'ArrowLeft' || event.key === 'ArrowUp') nextIndex = (nextIndex - 1 + pointRuns.length) % pointRuns.length;
		else if (event.key === 'Home') nextIndex = 0;
		else if (event.key === 'End') nextIndex = pointRuns.length - 1;
		else if (event.key === 'Enter' && previewCandidate) { event.preventDefault(); pinCandidate(previewCandidate); return; }
		else return;
		event.preventDefault();
		pinCandidate(pointRuns[nextIndex]);
	}

	onMount(() => {
		let cleanup = () => {};
		void (async () => {
			try {
				const [THREE, controlsModule] = await Promise.all([import('three'), import('three/examples/jsm/controls/OrbitControls.js')]);
				if (disposed) return;
				renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true, powerPreference: 'low-power' });
				const activeRenderer = renderer;
				cleanup = () => {
					resizeObserver?.disconnect(); resizeObserver = undefined;
					if (pointerHandlers) {
						activeRenderer.domElement.removeEventListener('pointermove', pointerHandlers.move);
						activeRenderer.domElement.removeEventListener('pointerleave', pointerHandlers.leave);
						activeRenderer.domElement.removeEventListener('click', pointerHandlers.click);
						pointerHandlers = undefined;
					}
					if (contextLostHandler) activeRenderer.domElement.removeEventListener('webglcontextlost', contextLostHandler);
					if (contextRestoredHandler) activeRenderer.domElement.removeEventListener('webglcontextrestored', contextRestoredHandler);
					contextLostHandler = undefined; contextRestoredHandler = undefined;
					controls?.dispose(); controls = undefined;
					activeRenderer.forceContextLoss();
					activeRenderer.dispose(); activeRenderer.domElement.remove();
					if (renderer === activeRenderer) renderer = undefined;
					scene?.clear(); scene = undefined; camera = undefined; sceneUserData = undefined;
				};
				renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
				renderer.setClearColor(0x000000, 0);
				canvasHost.appendChild(renderer.domElement);
				const raycaster = new THREE.Raycaster();
				raycaster.params.Points.threshold = 0.28;
				const pointer = new THREE.Vector2();
				const pickCandidate = (event: PointerEvent) => {
					if (!pointCloud || !camera) return undefined;
					const rect = activeRenderer.domElement.getBoundingClientRect();
					pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
					pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
					raycaster.setFromCamera(pointer, camera);
					const index = raycaster.intersectObject(pointCloud)[0]?.index;
					return typeof index === 'number' ? pointRuns[index] : undefined;
				};
				const move = (event: PointerEvent) => {
					const candidate = pickCandidate(event);
					previewRunId = candidate?.runId ?? '';
					activeRenderer.domElement.style.cursor = candidate ? 'pointer' : 'grab';
				};
				const leave = () => { previewRunId = ''; activeRenderer.domElement.style.cursor = 'grab'; };
				const click = (event: MouseEvent) => { const candidate = pickCandidate(event as PointerEvent); if (candidate) pinCandidate(candidate); };
				pointerHandlers = { move, leave, click };
				activeRenderer.domElement.style.cursor = 'grab';
				activeRenderer.domElement.addEventListener('pointermove', move);
				activeRenderer.domElement.addEventListener('pointerleave', leave);
				activeRenderer.domElement.addEventListener('click', click);
				scene = new THREE.Group();
				const world = new THREE.Scene(); world.background = null; world.add(scene);
				camera = new THREE.PerspectiveCamera(36, 1, 0.1, 1000);
				camera.position.set(8, 7, 11); camera.lookAt(0, 0, 0);
				controls = new controlsModule.OrbitControls(camera, renderer.domElement);
				controls.enableDamping = false; controls.minDistance = 5; controls.maxDistance = 28;
				controls.addEventListener('change', () => { if (renderer && camera) renderer.render(world, camera); });
				world.add(new THREE.HemisphereLight(0xffffff, 0x777264, 2.1));
				const keyLight = new THREE.DirectionalLight(0xffffff, 2.2); keyLight.position.set(5, 10, 8); world.add(keyLight);
				const grid = new THREE.GridHelper(10, 10, 0xb8b2a4, 0xe1ddd3);
				grid.position.y = -2.6; scene.add(grid);
				const axes = new THREE.AxesHelper(5.1);
				const axisMaterials = Array.isArray(axes.material) ? axes.material : [axes.material];
				axisMaterials.forEach((material) => { material.transparent = true; material.opacity = 0.35; }); scene.add(axes);
				const resize = () => {
					if (!renderer || !camera || !canvasHost) return;
					const width = Math.max(1, canvasHost.clientWidth), height = Math.max(220, canvasHost.clientHeight);
					renderer.setSize(width, height, false); camera.aspect = width / height; camera.updateProjectionMatrix(); renderer.render(world, camera);
				};
				contextLostHandler = (event) => {
					event.preventDefault();
					webglFailed = true;
					activeRenderer.domElement.style.display = 'none';
					renderError = 'The 3D graphics context was lost. A 2D candidate plot is shown while WebGL is unavailable.';
				};
				contextRestoredHandler = () => {
					if (disposed || !renderer || !camera) return;
					activeRenderer.domElement.style.display = 'block';
					webglFailed = false; renderError = '';
					if (data) { lastRenderKey = ''; draw(data); }
					else renderer.render(world, camera);
				};
				renderer.domElement.addEventListener('webglcontextlost', contextLostHandler);
				renderer.domElement.addEventListener('webglcontextrestored', contextRestoredHandler);
				resizeObserver = new ResizeObserver(resize); resizeObserver.observe(canvasHost); resize();
				threeReady = true;
				// Keep the scene closure available to draw without a continuous animation loop.
				sceneUserData = { THREE, world };
			} catch {
				cleanup(); cleanup = () => {};
				webglFailed = true;
				renderError = '3D rendering is unavailable in this browser. Use the 2D candidate plot below.';
			}
		})();
		return () => { disposed = true; if (pollTimer) clearTimeout(pollTimer); disposeMeshes(); cleanup(); };
	});
	let sceneUserData: { THREE: typeof import('three'); world: import('three').Scene } | undefined;
	function disposeMeshes() {
		geometry?.dispose(); surfaceGeometry?.dispose();
		if (pointCloud) { scene?.remove(pointCloud); (Array.isArray(pointCloud.material) ? pointCloud.material : [pointCloud.material]).forEach((material) => material.dispose()); }
		if (surface) { scene?.remove(surface); (Array.isArray(surface.material) ? surface.material : [surface.material]).forEach((material) => material.dispose()); }
		if (bestMarker) { scene?.remove(bestMarker); bestMarker.geometry.dispose(); (Array.isArray(bestMarker.material) ? bestMarker.material : [bestMarker.material]).forEach((material) => material.dispose()); }
		if (selectedMarker) { scene?.remove(selectedMarker); selectedMarker.geometry.dispose(); (Array.isArray(selectedMarker.material) ? selectedMarker.material : [selectedMarker.material]).forEach((material) => material.dispose()); }
		geometry = undefined; surfaceGeometry = undefined; pointCloud = undefined; surface = undefined; bestMarker = undefined; selectedMarker = undefined;
	}
	function draw(model: TopologySnapshot) {
		if (!scene || !sceneUserData || !renderer || !camera) return;
		const THREE = sceneUserData.THREE;
		try {
			disposeMeshes();
			const xAxis = model.axes.find((axis) => axis.path === xPath);
			const yAxis = model.axes.find((axis) => axis.path === yPath);
			const xNumeric = xAxis ? numericValues(xAxis) : false;
			const yNumeric = yAxis ? numericValues(yAxis) : false;
			const varyingAxes = model.axes.filter((axis) => new Set(axis.values.map(String)).size > 1);
			const selectedAxesCoverSweep = !!xPath && !!yPath && varyingAxes.every((axis) => axis.path === xPath || axis.path === yPath);
			const canDrawSurface = allowSurface && xNumeric && yNumeric && selectedAxesCoverSweep;
			surfaceNotice = !allowSurface
				? 'Evolution candidates are shown as individual observations; connecting them would imply a continuous surface that does not exist.'
				: !xNumeric || !yNumeric
				? 'No surface: choose numeric X and Y parameter axes.'
				: !selectedAxesCoverSweep
					? 'No surface: this sweep varies across additional parameter axes. Select axes that account for every varying dimension; the point cloud shows all candidates.'
					: '';
			const categoryX = new Map((xAxis?.values ?? []).map((value, index) => [String(value), index]));
			const categoryY = new Map((yAxis?.values ?? []).map((value, index) => [String(value), index]));
			const candidates = model.runs.map((run) => ({ run, xValue: axisValue(run, xPath), yValue: yPath ? axisValue(run, yPath) : undefined, metric: run.metrics[metricKey] }))
				.filter((item) => typeof item.metric === 'number' && Number.isFinite(item.metric) && isCompletedCandidate(item.run));
			const higherIsBetter = metricKey !== 'fees' && metricKey !== 'maxDrawdown';
			const isBetter = (candidate: number, current: number) => higherIsBetter ? candidate > current : candidate < current;
			const coordinates = (value: TopologyScalar | undefined, numeric: boolean, categories: Map<string, number>): number | undefined => {
				if (value === undefined || value === null) return undefined;
				if (numeric) return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
				return categories.get(String(value));
			};
			const valid = candidates.filter((item) => coordinates(item.xValue, xNumeric, categoryX) !== undefined && (!yPath || coordinates(item.yValue, yNumeric, categoryY) !== undefined));
			pointRuns = valid.map((item) => item.run);
			if (previewRunId && !pointRuns.some((run) => run.runId === previewRunId)) previewRunId = '';
			const xs = valid.map((item) => coordinates(item.xValue, xNumeric, categoryX)!);
			const ys = valid.map((item) => yPath ? coordinates(item.yValue, yNumeric, categoryY)! : 0);
			const zs = valid.map((item) => item.metric as number);
			const domainValues = (axis: { values: TopologyScalar[] } | undefined, numeric: boolean, categories: Map<string, number>) =>
				(axis?.values ?? []).map((value) => coordinates(value, numeric, categories)).filter((value): value is number => value !== undefined && Number.isFinite(value));
			const xDomain = domainValues(xAxis, xNumeric, categoryX), yDomain = yPath ? domainValues(yAxis, yNumeric, categoryY) : [0];
			const range = (values: number[]) => values.length ? [Math.min(...values), Math.max(...values)] as const : [0, 0] as const;
			const [minX, maxX] = range([...xDomain, ...xs]), [minY, maxY] = range([...yDomain, ...ys]), [minZ, maxZ] = range(zs);
			const midX = (minX + maxX) / 2, midY = (minY + maxY) / 2, midZ = (minZ + maxZ) / 2;
			const spanX = Math.max(1e-9, maxX - minX), spanY = Math.max(1e-9, maxY - minY), spanZ = Math.max(1e-9, maxZ - minZ);
			// Keep the full normalized cube and the best-candidate sphere inside the
			// diagonal perspective frustum. ±2.6 leaves room for the marker and
			// prevents edge candidates from clipping as the live surface fills in.
			const normal = (v: number, mid: number, span: number) => ((v - mid) / span) * 5.2;
			const positions: number[] = [], colors: number[] = [];
			const cells = new Map<string, { run: TopologyRun; x: number; y: number; z: number }>();
			let winner: typeof valid[number] | undefined;
			for (let index = 0; index < valid.length; index++) {
				const item = valid[index], metric = item.metric as number, x = xs[index], y = ys[index];
				if (!winner || isBetter(metric, winner.metric as number)) winner = item;
				positions.push(normal(x, midX, spanX), normal(metric, midZ, spanZ), normal(y, midY, spanY));
				const rawScore = maxZ === minZ ? 0.5 : (metric - minZ) / spanZ;
				const score = higherIsBetter ? rawScore : 1 - rawScore;
				const color = new THREE.Color().setHSL(0.09 + 0.22 * score, 0.47, 0.53);
				colors.push(color.r, color.g, color.b);
				if (canDrawSurface) {
					if (typeof item.xValue !== 'number' || !Number.isFinite(item.xValue) || typeof item.yValue !== 'number' || !Number.isFinite(item.yValue)) {
						surfaceNotice = 'No surface: some measured candidates are missing numeric X or Y coordinates.';
					} else {
						const key = `${x}\u0000${y}`;
						if (cells.has(key)) surfaceNotice = 'No surface: multiple candidates map to the same grid position, so outcomes cannot be combined safely.';
						else cells.set(key, { run: item.run, x, y, z: metric });
					}
				}
			}
			bestRun = winner?.run; bestMetric = winner?.metric as number | undefined;
			geometry = new THREE.BufferGeometry();
			geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
			geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
			pointCloud = new THREE.Points(geometry, new THREE.PointsMaterial({ size: 0.25, vertexColors: true, sizeAttenuation: true, transparent: true, opacity: 0.98 }));
			scene.add(pointCloud);
			const domainOrder = (axis: { values: TopologyScalar[] } | undefined, numeric: boolean, categories: Map<string, number>) =>
				[...new Set((axis?.values ?? []).map((value) => coordinates(value, numeric, categories)).filter((value): value is number => value !== undefined))].sort((a, b) => a - b);
			const xOrder = domainOrder(xAxis, xNumeric, categoryX);
			const yOrder = domainOrder(yAxis, yNumeric, categoryY);
			if (canDrawSurface && !surfaceNotice && (xOrder.length < 2 || yOrder.length < 2)) surfaceNotice = 'No surface: both numeric axes need at least two configured values.';
			const surfaceEligible = canDrawSurface && !surfaceNotice && xOrder.length > 1 && yOrder.length > 1;
			const cellIndex = new Map([...cells.values()].map((cell) => [`${cell.x}\u0000${cell.y}`, cell]));
			const surfacePositions: number[] = [], indices: number[] = [];
			const vertex = new Map<string, number>();
			let measuredCellCount = 0;
			const totalCellCount = Math.max(0, xOrder.length - 1) * Math.max(0, yOrder.length - 1);
			for (const cell of cells.values()) {
				const key = `${cell.x}\u0000${cell.y}`; vertex.set(key, surfacePositions.length / 3);
				surfacePositions.push(normal(cell.x, midX, spanX), normal(cell.z, midZ, spanZ), normal(cell.y, midY, spanY));
			}
			for (let yi = 0; surfaceEligible && yi < yOrder.length - 1; yi++) for (let xi = 0; xi < xOrder.length - 1; xi++) {
				const x0 = xOrder[xi], x1 = xOrder[xi + 1], y0 = yOrder[yi], y1 = yOrder[yi + 1];
				const keys = [`${x0}\u0000${y0}`, `${x1}\u0000${y0}`, `${x0}\u0000${y1}`, `${x1}\u0000${y1}`];
				if (keys.every((key) => cellIndex.has(key))) {
					const a = vertex.get(keys[0])!, b = vertex.get(keys[1])!, c = vertex.get(keys[2])!, d = vertex.get(keys[3])!;
					indices.push(a, b, c, b, d, c); measuredCellCount++;
				}
			}
			if (surfaceEligible && measuredCellCount < totalCellCount) {
				surfaceNotice = measuredCellCount
					? `Partial surface: ${measuredCellCount} of ${totalCellCount} adjacent grid cells are measured; incomplete cells are omitted.`
					: 'No surface: no adjacent grid cell has all four measured corners.';
			}
			if (indices.length && surfaceEligible) {
				surfaceGeometry = new THREE.BufferGeometry(); surfaceGeometry.setAttribute('position', new THREE.Float32BufferAttribute(surfacePositions, 3)); surfaceGeometry.setIndex(indices); surfaceGeometry.computeVertexNormals();
				surface = new THREE.Mesh(surfaceGeometry, new THREE.MeshStandardMaterial({ color: 0x829979, roughness: 0.65, metalness: 0, transparent: true, opacity: 0.56, side: THREE.DoubleSide })); scene.add(surface);
			}
			if (winner) {
				const x = coordinates(winner.xValue, xNumeric, categoryX)!, y = yPath ? coordinates(winner.yValue, yNumeric, categoryY)! : 0, z = winner.metric as number;
				bestMarker = new THREE.Mesh(new THREE.SphereGeometry(0.24, 16, 12), new THREE.MeshStandardMaterial({ color: 0xb17d36, emissive: 0x5a3a12, roughness: 0.36 }));
				bestMarker.position.set(normal(x, midX, spanX), normal(z, midZ, spanZ), normal(y, midY, spanY)); scene.add(bestMarker);
			}
			const selected = valid.find((item) => item.run.runId === selectedRunId);
			if (selected && selected.run.runId !== winner?.run.runId) {
				const x = coordinates(selected.xValue, xNumeric, categoryX)!, y = yPath ? coordinates(selected.yValue, yNumeric, categoryY)! : 0, z = selected.metric as number;
				selectedMarker = new THREE.Mesh(new THREE.SphereGeometry(0.31, 16, 12), new THREE.MeshStandardMaterial({ color: 0x527c89, emissive: 0x173c45, roughness: 0.34 }));
				selectedMarker.position.set(normal(x, midX, spanX), normal(z, midZ, spanZ), normal(y, midY, spanY)); scene.add(selectedMarker);
			}
			controls?.update();
			renderer.render(sceneUserData.world, camera); renderError = '';
		} catch (cause) { renderError = cause instanceof Error ? cause.message : 'Unable to draw sweep topology.'; }
	}
</script>

	<section class="topology" aria-label="Three dimensional strategy sweep topology">
		<header><div><span class="eyebrow">SWEEP TOPOLOGY</span><h2>{title}</h2><p>{description}</p></div>
		{#if data}<div class="counts" aria-label="Sweep counts"><span>{data.counts.completed} done</span><span>{data.counts.failed} failed</span><span>{data.counts.skipped} skipped</span><span>{data.counts.pending} pending</span></div>{/if}
	</header>
	{#if error}<p class="error" role="alert">{error}</p>{/if}
	{#if loading && !data}<p class="message" role="status">Loading sweep topology…</p>
	{:else if data}
		<div class="controls">
			<label>X axis<select aria-label="X axis" value={xPath} onchange={(event) => selectAxis('x', event.currentTarget.value)}>{#each data.axes as axis}<option value={axis.path}>{axis.path}</option>{/each}</select></label>
			{#if data.axes.length > 1}<label>Y axis<select aria-label="Y axis" value={yPath} onchange={(event) => selectAxis('y', event.currentTarget.value)}>{#each data.axes as axis}<option value={axis.path} disabled={axis.path === xPath}>{axis.path}</option>{/each}</select></label>{/if}
			<label>Metric<select aria-label="Topology metric" value={metricKey} onchange={(event) => selectMetric(event.currentTarget.value)}>{#each metrics as metric}<option value={metric.key}>{metric.label}</option>{/each}</select></label>
			<span class="state">{data.status}</span>
		</div>
		<div class="plot-wrap"><!-- svelte-ignore a11y_no_noninteractive_tabindex a11y_no_noninteractive_element_interactions --><div class="plot" bind:this={canvasHost} role="application" tabindex="0" aria-label="Sweep candidates. Hover to preview. Click a point to pin it. Use arrow keys to select candidates." onkeydown={handlePlotKeydown}>{#if webglFailed}<svg class="fallback-chart" viewBox="0 0 720 340" role="group" aria-label="Two dimensional candidate plot. Color represents the selected metric.">
					<defs><linearGradient id="metric-gradient" x1="0" x2="1"><stop offset="0%" stop-color="#a65b4e"/><stop offset="50%" stop-color="#a8905e"/><stop offset="100%" stop-color="#668269"/></linearGradient></defs>
					{#each [0, 1, 2, 3] as tick}<line x1="38" x2="682" y1={42 + tick * 81} y2={42 + tick * 81} class="chart-grid" />{/each}
					<line x1="38" x2="682" y1="286" y2="286" class="chart-axis"/><line x1="38" x2="38" y1="42" y2="286" class="chart-axis"/>
					<text x="360" y="326" class="chart-label" text-anchor="middle">{fallbackXLabel}</text><text x="15" y="164" class="chart-label" text-anchor="middle" transform="rotate(-90 15 164)">{fallbackYLabel}</text>
					{#each fallbackPoints as point (point.run.runId)}
						{#if point.winner}<text x={point.x} y={point.y - 15} class="chart-winner" text-anchor="middle" aria-hidden="true">★</text>{/if}
						<circle cx={point.x} cy={point.y} r={selectedRunId === point.run.runId ? 10 : 8} fill={point.color} class:pinned={selectedRunId === point.run.runId} class:previewed={previewRunId === point.run.runId} class="chart-point" tabindex="0" role="button" aria-label={point.label} aria-pressed={selectedRunId === point.run.runId} onpointerenter={() => previewRunId = point.run.runId} onpointerleave={() => { if (previewRunId === point.run.runId) previewRunId = ''; }} onfocus={() => previewRunId = point.run.runId} onblur={() => { if (previewRunId === point.run.runId) previewRunId = ''; }} onclick={() => pinCandidate(point.run)} onkeydown={(event) => { if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); pinCandidate(point.run); } }}><title>{point.label} · click to pin</title></circle>
					{/each}
					<rect x="548" y="12" width="112" height="7" rx="3.5" fill="url(#metric-gradient)"/><text x="548" y="31" class="chart-small">worse outcome</text><text x="660" y="31" class="chart-small" text-anchor="end">better outcome</text>
				</svg>{/if}</div>{#if !threeReady && !webglFailed}<p class="message overlay">Preparing 3D view…</p>{/if}</div>
		{#if data.counts.completed}<p class="selection-hint">Hover over a point to preview it. Click to pin a candidate, or focus the plot and use arrow keys.</p>{/if}
		{#if webglFailed || renderError}<p class="fallback" role="status">{renderError || '3D rendering is unavailable in this browser. The sweep status and best candidate are still shown below.'}</p>{/if}
		<div class="legend"><span class="completed"></span> completed candidate {#if allowSurface}<span class="surface-key"></span> measured surface {/if}<span class="selected-key"></span> pinned candidate <span class="winner-key">★</span> actual best</div>
		<p class="axes-copy">X: <strong>{xPath || '—'}</strong>{yPath ? ` · Y: ${yPath}` : ' · One parameter axis'} · Z: <strong>{metrics.find((item) => item.key === metricKey)?.label}</strong></p>
		{#if surfaceNotice && threeReady && !webglFailed}<p class="surface-notice" role="status">{surfaceNotice}</p>{/if}
		{#if previewCandidate && previewCandidate.runId !== selectedCandidate?.runId}<aside class="preview" aria-live="polite"><span class="eyebrow">PREVIEW · {metrics.find((item) => item.key === metricKey)?.label} {format(previewCandidate.metrics[metricKey] ?? undefined)}</span><strong>{previewCandidate.runId}</strong><span>{Object.entries(previewCandidate.parameters).map(([key, value]) => `${key.split('.').at(-1)}=${String(value)}`).join(' · ')}</span></aside>{/if}
		{#if selectedCandidate && isCompletedCandidate(selectedCandidate)}<aside class="best" aria-live="polite"><div><span class="eyebrow">{selectedRunId ? 'PINNED CANDIDATE' : 'BEST CANDIDATE'} · {metrics.find((item) => item.key === metricKey)?.label} {format(selectedCandidate.metrics[metricKey] ?? undefined)}</span><strong>{selectedCandidate.runId}</strong><span class="candidate-parameters">{Object.entries(selectedCandidate.parameters).map(([key, value]) => `${key.split('.').at(-1)}=${String(value)}`).join(' · ')}</span><div class="candidate-metrics"><span>Net P&amp;L <b>{format(selectedCandidate.metrics.netPnl ?? undefined)}</b></span><span>Fees <b>{format(selectedCandidate.metrics.fees ?? undefined)}</b></span><span>Max drawdown <b>{format(selectedCandidate.metrics.maxDrawdown ?? undefined)}</b></span><span>Trades <b>{format(selectedCandidate.metrics.tradeCount ?? undefined)}</b></span><span>Fills <b>{format(selectedCandidate.metrics.fillCount ?? undefined)}</b></span></div></div><div class="candidate-actions">{#if canOpenReplay}<button type="button" onclick={openReplay}>Open replay details</button>{/if}<details><summary>Exact parameters</summary><pre>{JSON.stringify(selectedCandidate.parameters, null, 2)}</pre></details></div></aside>
		{:else}<p class="message">No completed candidates have a value for this metric yet.</p>{/if}
	{:else if !jobId}<p class="message">Provide a job ID or topology snapshot to view a sweep.</p>{/if}
</section>

<style>
	.topology{min-width:0;border:1px solid #e7e2d8;border-radius:12px;background:#fbfaf7;padding:16px;color:#555449}.topology header{display:flex;justify-content:space-between;align-items:start;gap:12px}.eyebrow{display:block;color:#927744;font-size:9px;font-weight:700;letter-spacing:.12em}.topology h2{margin:4px 0 0;color:#48483f;font:700 15px Manrope,system-ui}.topology header p{margin:4px 0 0;color:#858174;font-size:10px}.counts{display:flex;justify-content:flex-end;flex-wrap:wrap;gap:5px}.counts span,.state{border:1px solid #e8e3d8;border-radius:99px;background:#fff;padding:4px 7px;color:#777164;font-size:9px;white-space:nowrap}.controls{display:flex;align-items:end;flex-wrap:wrap;gap:9px;margin:12px 0}.controls label{display:grid;gap:4px;color:#777164;font-size:9px}.controls select{max-width:min(38vw,230px);min-width:116px;border:1px solid #ded8cb;border-radius:6px;background:#fff;padding:6px 8px;color:#514e45;font:10px Manrope,system-ui}.state{margin-left:auto;text-transform:capitalize}.plot-wrap{position:relative;overflow:hidden;min-height:250px;border:1px solid #e8e4dc;border-radius:9px;background:radial-gradient(ellipse at 50% 30%,#fff 0%,#f5f3ed 75%,#eeece4 100%)}.plot{width:100%;height:clamp(250px,36vw,420px)}.plot :global(canvas){display:block;width:100%;height:100%}.message{margin:12px 0;color:#898477;font-size:10px}.overlay{position:absolute;left:12px;top:8px}.fallback{padding:8px 10px;border-radius:7px;background:#f4eee1;color:#78643e;font-size:10px}.legend{display:flex;align-items:center;gap:6px;margin-top:10px;color:#817b6f;font-size:9px}.legend span{width:9px;height:9px;border-radius:50%;margin-left:8px}.legend span:first-child{margin-left:0}.completed{background:#718a72}.surface-key{border-radius:2px!important;background:#a6b39b;transform:rotate(45deg)}.winner-key{width:auto!important;height:auto!important;color:#a47734;font-size:13px}.axes-copy{margin:6px 0;color:#898477;font-size:9px}.axes-copy strong{color:#625f54;font-weight:600}.best{display:flex;justify-content:space-between;align-items:start;gap:12px;margin-top:10px;padding:10px 12px;border:1px solid #e8e0d0;border-radius:8px;background:#fffdf8}.best>div{display:grid;gap:4px;min-width:0}.best strong{overflow-wrap:anywhere;color:#514e45;font:600 11px ui-monospace,monospace}.best details{max-width:48%}.best summary{cursor:pointer;color:#777164;font-size:9px}.best pre{max-width:100%;max-height:180px;overflow:auto;margin:7px 0 0;color:#625f54;font-size:9px;white-space:pre-wrap;overflow-wrap:anywhere}.error{color:#a74f42;font-size:10px}.topology select:focus-visible,.best summary:focus-visible{outline:2px solid #718a72;outline-offset:2px}@media(max-width:520px){.topology{padding:12px}.topology header{display:block}.counts{justify-content:flex-start;margin-top:8px}.plot{height:260px}.best{display:block}.best details{max-width:none;margin-top:9px}}
	.plot{outline:none}.plot:focus-visible{outline:2px solid #718a72;outline-offset:2px}.selection-hint{margin:6px 0;color:#898477;font-size:9px}.selected-key{background:#527c89}.preview{display:flex;align-items:center;flex-wrap:wrap;gap:7px;margin-top:10px;padding:9px 11px;border:1px solid #d9e3e3;border-radius:8px;background:#f7fbfb}.preview>span:last-child,.candidate-parameters{color:#777164;font-size:9px;overflow-wrap:anywhere}.preview strong{color:#514e45;font:600 10px ui-monospace,monospace}.best>div{flex:1}.candidate-metrics{display:flex;flex-wrap:wrap;gap:8px 14px;color:#817b6f;font-size:9px}.candidate-metrics span{display:grid;gap:2px}.candidate-metrics b{color:#514e45;font-size:10px}.candidate-actions{display:grid;gap:8px;justify-items:end}.candidate-actions button{border:1px solid #718a72;border-radius:6px;background:#718a72;padding:6px 9px;color:#fff;font:600 9px Manrope,system-ui;cursor:pointer}.candidate-actions button:focus-visible{outline:2px solid #718a72;outline-offset:2px}@media(max-width:520px){.candidate-actions{justify-items:start;margin-top:9px}}
	.fallback-chart{display:block;width:100%;height:100%;min-height:250px}.chart-grid{stroke:#e6e2d8;stroke-width:1}.chart-axis{stroke:#aaa493;stroke-width:1}.chart-label{fill:#817b6f;font:11px Manrope,system-ui}.chart-small{fill:#898477;font:8px Manrope,system-ui}.chart-point{stroke:#fffdf8;stroke-width:2;cursor:pointer;transition:r .12s,stroke-width .12s}.chart-point:hover,.chart-point.previewed{stroke:#343c34;stroke-width:3}.chart-point.pinned{stroke:#344f55;stroke-width:3}.chart-winner{fill:#9b6d2d;font:15px system-ui;pointer-events:none}.surface-notice{margin:6px 0;color:#78643e;font-size:9px}
</style>
