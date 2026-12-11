<script lang="ts">
	import { onMount } from 'svelte';
	import { Activity, BarChart3, Brain, Check, ChevronDown, CircleStop, Cpu, Database, Dna, FlaskConical, LoaderCircle, Play, RefreshCw, Sparkles } from 'lucide-svelte';
	import TrainingResults from './TrainingResults.svelte';

	export let active = true;

	type Task = 'ga' | 'rl' | 'supervised-prepare' | 'supervised-train';
	type Mode = 'ga' | 'rl' | 'supervised';
	type Dataset = { id: string; path: string; name: string; kind: string; sizeBytes: number; availableFor?: string[] };
	type DatasetPreview = {
		path: string;
		rowCount: number;
		firstTimestamp: string | null;
		lastTimestamp: string | null;
		firstTimestampNs: string | null;
		lastTimestampNs: string | null;
		timestampsOrdered: boolean | null;
		gapsOverFiveMinutes: number | null;
		largestGapSeconds: number | null;
		missingTimestampCount: number | null;
	};
	type DatasetPreviewState = { loading?: boolean; data?: DatasetPreview; error?: string };
	type TrainingJob = {
		id: string;
		task: Task;
		status: 'queued' | 'running' | 'complete' | 'failed' | 'cancelled';
		createdAt: string;
		updatedAt: string;
		datasetPath?: string;
		runDir?: string;
		progress?: unknown;
		logs?: { stdout?: string; stderr?: string };
		result?: unknown;
		error?: string;
	};
	type Catalog = { capabilities?: any; datasets: Dataset[]; runs: any[]; jobs: TrainingJob[] };

	let mode: Mode = 'ga';
	let task: Task = 'ga';
	let supervisedStage: 'prepare' | 'train' = 'prepare';
	let catalog: Catalog = { datasets: [], runs: [], jobs: [] };
	let loading = true;
	let catalogError = '';
	let actionError = '';
	let actionBusy = false;
	let currentRequest = 0;
	let selectedJobId = '';
	let selectedRunId = '';
	let resultsMode = false;
	let resultRun: any;
	let resultPayload: any;
	let resultsLoading = false;
	let resultsError = '';
	let resultsRequest = 0;
	let pollTimer: ReturnType<typeof setInterval> | undefined;
	const pollingJobIds = new Set<string>();
	let catalogBusy = false;
	let idlePollTicks = 0;
	let datasetPreviews: Record<string, DatasetPreviewState> = {};
	const previewPending = new Set<string>();
	let previewPaths: string[] = [];
	let trainPreviewText = '';
	let validationPreviewText = '';
	let testPreviewText = '';
	let singlePreviewText = '';
	let trainPreviewWarning = false;
	let validationPreviewWarning = false;
	let testPreviewWarning = false;
	let singlePreviewWarning = false;
	let splitPreviewWarning = '';

	let dataMode: 'splits' | 'single' = 'splits';
	let trainDatasetPath = '';
	let validationDatasetPath = '';
	let testDatasetPath = '';
	let singleDatasetPath = '';
	let prepareDatasetPath = '';
	let preparedDatasetPath = '';
	let supervisedDatasetPath = '';
	let instrument = 'GC';
	let contract = 'GCZ6';
	let triggerFast = 10;
	let triggerSlow = 30;
	let contextFast = 210;
	let contextSlow = 240;
	let barKind = 'minute';
	let barValue = 1;
	let barShapeConfirmed = false;
	let roundTripCost = 0;
	let labelMode = 'normal-skip-invert';
	let timestampUnit = 'ns';
	let gaGenerations = 2;
	let gaPopulation = 6;
	let gaSeed = 42;
	let rlAlgorithm = 'ppo';
	let rlEpochs = 1;
	let rlWindow = 512;
	let rlStep = 256;
	let rlEvalWindows = 2;
	let rlSeed = 42;
	let rlLearnExitProfiles = false;
	let rlSlowEmaContext = true;
	let rlProtectionMultiplier = '';
	let rlProtectionMargin = '';
	let rlProtectionBalance = '10000';
	let supervisedBackend = 'cpu-linear';
	let supervisedEpochs = 500;
	let learningRate = 0.001;
	let l2 = 0.0001;
	let supervisedSeed = 42;
	let trainFraction = 0.6;
	let validationFraction = 0.2;
	let checkpointEvery = 0;

	$: task = mode === 'supervised' ? (supervisedStage === 'prepare' ? 'supervised-prepare' : 'supervised-train') : mode;
	$: jobs = [...(catalog.jobs ?? [])].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
	$: activeJob = jobs.find((job) => job.status === 'queued' || job.status === 'running');
	$: selectedJob = jobs.find((job) => job.id === selectedJobId) ?? activeJob ?? jobs[0];
	$: visibleRuns = [...(catalog.runs ?? [])]
		.sort((a, b) => String(b.updatedAt ?? '').localeCompare(String(a.updatedAt ?? '')))
		.filter((run, index, runs) => runs.findIndex((candidate) => trainingRunKey(candidate) === trainingRunKey(run)) === index)
		.slice(0, 8);
	$: usableDatasets = catalog.datasets ?? [];
	$: barDatasets = usableDatasets.filter((dataset) => dataset.availableFor?.some((value) => value === 'ga' || value === 'rl' || value === 'supervised-prepare') ?? dataset.kind === 'bars');
	$: preparedDatasets = usableDatasets.filter((dataset) => dataset.availableFor?.includes('supervised-train') ?? dataset.kind === 'supervised');
	$: capabilityNote = catalog.capabilities?.backends?.candle?.note ?? catalog.capabilities?.note ?? 'Candle CPU is the available training runtime in this workspace.';
	$: logText = selectedJob ? [selectedJob.logs?.stdout?.trim(), selectedJob.logs?.stderr?.trim() ? `stderr:\n${selectedJob.logs.stderr.trim()}` : ''].filter(Boolean).join('\n') : '';
	$: trainingDisabled = !!activeJob || actionBusy;
	$: splitSelectionDistinct = new Set([trainDatasetPath, validationDatasetPath, testDatasetPath].filter(Boolean)).size === 3;
	$: previewPaths = mode === 'ga' || mode === 'rl'
		? dataMode === 'single' ? [singleDatasetPath] : [trainDatasetPath, validationDatasetPath, testDatasetPath]
		: task === 'supervised-prepare' ? [prepareDatasetPath] : [];
	$: if (active) for (const path of previewPaths) void loadDatasetPreview(path);
	$: trainPreviewText = formatDatasetPreview(trainDatasetPath, datasetPreviews[trainDatasetPath]);
	$: validationPreviewText = formatDatasetPreview(validationDatasetPath, datasetPreviews[validationDatasetPath]);
	$: testPreviewText = formatDatasetPreview(testDatasetPath, datasetPreviews[testDatasetPath]);
	$: singlePreviewText = formatDatasetPreview(singleDatasetPath, datasetPreviews[singleDatasetPath]);
	$: trainPreviewWarning = hasDatasetPreviewWarning(datasetPreviews[trainDatasetPath]);
	$: validationPreviewWarning = hasDatasetPreviewWarning(datasetPreviews[validationDatasetPath]);
	$: testPreviewWarning = hasDatasetPreviewWarning(datasetPreviews[testDatasetPath]);
	$: singlePreviewWarning = hasDatasetPreviewWarning(datasetPreviews[singleDatasetPath]);
	$: splitPreviewWarning = getSplitPreviewWarning(trainDatasetPath, validationDatasetPath, testDatasetPath, datasetPreviews);
	$: runtimeName = mode === 'supervised' ? task === 'supervised-prepare' ? 'Rust preparer' : supervisedBackend : 'Candle';
	$: readyToStart = (mode === 'supervised'
		? task === 'supervised-prepare' ? !!prepareDatasetPath && barShapeConfirmed : !!supervisedDatasetPath
		: dataMode === 'single' ? !!singleDatasetPath : splitSelectionDistinct)
		&& (mode !== 'rl' || !rlLearnExitProfiles || (Number(rlProtectionMultiplier) > 0 && Number(rlProtectionMargin) > 0 && Number(rlProtectionBalance) > 0));

	function supportsBackend(taskName: Task, backend: string) {
		if (taskName === 'supervised-prepare') return true;
		const capability = catalog.capabilities?.backends?.[backend];
		const key = taskName.startsWith('supervised') ? 'supervised' : taskName;
		return capability?.[key] !== false;
	}

	function datasetLabel(path: string) {
		const found = usableDatasets.find((dataset) => dataset.path === path);
		return found ? `${found.name} · ${formatBytes(found.sizeBytes)}` : path;
	}

	function formatBytes(value: number) {
		if (!Number.isFinite(value) || value < 0) return 'size unknown';
		if (value < 1_000_000) return `${Math.max(1, Math.round(value / 1000))} KB`;
		return `${(value / 1_000_000).toFixed(1)} MB`;
	}

	function formatPreviewTimestamp(value: string | null | undefined) {
		if (!value) return 'range unavailable';
		return value.replace('T', ' ');
	}

	function formatGapDuration(value: number | null) {
		if (value === null || !Number.isFinite(value)) return 'unavailable';
		if (value < 60) return `${Math.round(value)}s`;
		if (value < 3600) return `${Math.round(value / 60)}m`;
		const hours = Math.floor(value / 3600);
		const minutes = Math.round((value - hours * 3600) / 60);
		return minutes ? `${hours}h ${minutes}m` : `${hours}h`;
	}

	function formatDatasetPreview(path: string, state?: DatasetPreviewState) {
		if (!path) return '';
		if (!path.toLowerCase().endsWith('.parquet')) return 'Date preview is available for Parquet files.';
		if (state?.loading) return 'Reading row count and date range…';
		if (state?.error) return state.error;
		const preview = state?.data;
		if (!preview) return 'Reading row count and date range…';
		const range = preview.firstTimestamp && preview.lastTimestamp
			? `${formatPreviewTimestamp(preview.firstTimestamp)} – ${formatPreviewTimestamp(preview.lastTimestamp)}`
			: 'timestamp range unavailable';
		const order = preview.timestampsOrdered === false ? ' · timestamps out of order' : '';
		const gaps = preview.gapsOverFiveMinutes === null || preview.largestGapSeconds === null
			? ' · time-gap summary unavailable'
			: ` · ${preview.gapsOverFiveMinutes.toLocaleString()} gaps >5m; largest ${formatGapDuration(preview.largestGapSeconds)}`;
		const missing = preview.missingTimestampCount === null
			? (!preview.firstTimestampNs ? ' · timestamp quality unavailable' : '')
			: preview.missingTimestampCount > 0 ? ` · ${preview.missingTimestampCount.toLocaleString()} rows missing timestamps` : '';
		return `${preview.rowCount.toLocaleString()} rows · ${range}${order}${gaps}${missing}`;
	}

	function hasDatasetPreviewWarning(state?: DatasetPreviewState) {
		const preview = state?.data;
		return !!state?.error || (!!preview && (
			preview.missingTimestampCount === null
			|| preview.missingTimestampCount > 0
			|| preview.timestampsOrdered !== true
			|| !preview.firstTimestampNs
			|| !preview.lastTimestampNs
		));
	}

	function parseTimestampNs(value: string | null | undefined): bigint | null {
		if (!value || !/^-?\d+$/.test(value)) return null;
		try {
			return BigInt(value);
		} catch {
			return null;
		}
	}

	async function loadDatasetPreview(path: string) {
		if (!path || !path.toLowerCase().endsWith('.parquet') || datasetPreviews[path] || previewPending.has(path)) return;
		previewPending.add(path);
		datasetPreviews = { ...datasetPreviews, [path]: { loading: true } };
		try {
			const response = await fetch(`/api/training/dataset-preview?path=${encodeURIComponent(path)}`, { cache: 'no-store' });
			const body = await response.json();
			if (!response.ok) throw new Error(parseError(body, `Dataset preview failed (${response.status}).`));
			datasetPreviews = { ...datasetPreviews, [path]: { data: body as DatasetPreview } };
		} catch (error) {
			datasetPreviews = {
				...datasetPreviews,
				[path]: { error: error instanceof Error ? error.message : 'Dataset preview unavailable.' }
			};
		} finally {
			previewPending.delete(path);
		}
	}

	function getSplitPreviewWarning(
		trainPath: string,
		validationPath: string,
		testPath: string,
		previews: Record<string, DatasetPreviewState>
	) {
		if (!trainPath || !validationPath || !testPath) return '';
		const states = [trainPath, validationPath, testPath].map((path) => previews[path]);
		if (states.some((state) => state?.error)) {
			return 'Split comparison unavailable: at least one selected file could not be previewed.';
		}
		if (states.some((state) => !state?.data && !state?.loading)) {
			return 'Split comparison unavailable: at least one selected dataset has no Parquet preview.';
		}
		if (states.some((state) => state?.loading || !state?.data)) return '';
		const train = previews[trainPath]?.data;
		const validation = previews[validationPath]?.data;
		const test = previews[testPath]?.data;
		if (!train || !validation || !test) return 'Split comparison unavailable: a selected preview is missing.';
		if ([train, validation, test].some((preview) => preview.timestampsOrdered === false)) {
			return 'Split comparison unavailable: at least one selected file has timestamps out of order.';
		}
		if ([train, validation, test].some((preview) => preview.timestampsOrdered !== true)
			|| !train.firstTimestampNs || !train.lastTimestampNs || !validation.firstTimestampNs || !validation.lastTimestampNs || !test.firstTimestampNs || !test.lastTimestampNs) {
			return 'Split comparison unavailable: one or more files has no readable timestamp range.';
		}
		const rangeNs = [train.firstTimestampNs, train.lastTimestampNs, validation.firstTimestampNs, validation.lastTimestampNs, test.firstTimestampNs, test.lastTimestampNs].map(parseTimestampNs);
		if (rangeNs.some((value) => value === null)) {
			return 'Split comparison unavailable: one or more files has an invalid timestamp range.';
		}
		const checkedRangeNs = rangeNs as bigint[];
		if (checkedRangeNs[1] >= checkedRangeNs[2] || checkedRangeNs[3] >= checkedRangeNs[4]) {
			return 'Selected date ranges overlap or are out of order.';
		}
		const missingRows = [train, validation, test].reduce((sum, preview) => sum + (preview.missingTimestampCount ?? 0), 0);
		if (missingRows > 0) return `Split comparison uses timestamped rows only; ${missingRows.toLocaleString()} rows have no timestamp.`;
		return '';
	}

	function taskLabel(value: Task | string) {
		if (value === 'ga') return 'Genetic algorithm';
		if (value === 'rl') return 'Reinforcement learning';
		if (value === 'supervised-prepare') return 'Prepare supervised data';
		if (value === 'supervised-train') return 'Supervised model';
		return value;
	}

	function trainingRunKey(run: any) {
		return JSON.stringify([run.task ?? run.engine ?? 'run', run.id ?? '', run.path ?? '', run.updatedAt ?? '']);
	}

	function statusLabel(value: string) {
		return value === 'complete' ? 'Complete' : value === 'running' ? 'Running' : value === 'queued' ? 'Queued' : value === 'cancelled' ? 'Stopped' : 'Failed';
	}

	function parseError(body: any, fallback: string) {
		return typeof body?.error === 'string' ? body.error : fallback;
	}

	async function loadCatalog() {
		if (catalogBusy) return;
		catalogBusy = true;
		const request = ++currentRequest;
		try {
			const response = await fetch('/api/training', { cache: 'no-store' });
			const body = await response.json();
			if (!response.ok) throw new Error(parseError(body, `Training catalog request failed (${response.status}).`));
			if (request !== currentRequest) return;
			const datasets: Dataset[] = Array.isArray(body.datasets) ? body.datasets : [];
			const existingPrepared = datasets.find((dataset) => dataset.availableFor?.includes('supervised-train') ?? dataset.kind === 'supervised');
			catalog = {
				capabilities: body.capabilities ?? {},
				datasets,
				runs: Array.isArray(body.runs) ? body.runs : [],
				jobs: Array.isArray(body.jobs) ? body.jobs : []
			};
			if (!selectedJobId && catalog.jobs.length) selectedJobId = [...catalog.jobs].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt))[0].id;
			if (!supervisedDatasetPath || !preparedDatasetPath) {
				if (existingPrepared) {
					if (!supervisedDatasetPath) supervisedDatasetPath = existingPrepared.path;
					if (!preparedDatasetPath) preparedDatasetPath = existingPrepared.path;
				}
			}
			catalogError = '';
		} catch (error) {
			if (request === currentRequest) catalogError = error instanceof Error ? error.message : 'Unable to load training data.';
		} finally {
			if (request === currentRequest) loading = false;
			catalogBusy = false;
		}
	}

	async function pollJob(id: string) {
		if (pollingJobIds.has(id)) return;
		pollingJobIds.add(id);
		try {
			const response = await fetch(`/api/training/jobs/${encodeURIComponent(id)}`, { cache: 'no-store' });
			const body = await response.json();
			if (!response.ok) throw new Error(parseError(body, 'Unable to refresh training status.'));
			const job: TrainingJob = body.job ?? body;
			const current = catalog.jobs.find((item) => item.id === job.id);
			if (!current || Date.parse(job.updatedAt) >= Date.parse(current.updatedAt)) {
				catalog = { ...catalog, jobs: [job, ...catalog.jobs.filter((item) => item.id !== job.id)] };
			}
			if (job.status === 'complete' && job.task === 'supervised-prepare') {
				const result = job.result as any;
				const path = result?.datasetPath ?? result?.artifactPath ?? result?.preparedDatasetPath;
				if (typeof path === 'string' && path) {
					preparedDatasetPath = path;
					supervisedDatasetPath = path;
					if (mode === 'supervised' && supervisedStage === 'prepare' && selectedJobId === job.id) supervisedStage = 'train';
				}
			}
		} catch (error) {
			if (selectedJobId === id) actionError = error instanceof Error ? error.message : 'Unable to refresh training status.';
		} finally {
			pollingJobIds.delete(id);
		}
	}

	function buildPayload() {
		if (mode === 'ga' || mode === 'rl') {
			const params: Record<string, unknown> = { backend: 'candle', device: 'cpu' };
			if (dataMode === 'single') {
				params.singleFile = true;
				params.fullFile = true;
			} else {
				Object.assign(params, { windowed: true });
			}
			if (mode === 'ga') Object.assign(params, { generations: Number(gaGenerations), popSize: Number(gaPopulation), seed: Number(gaSeed) });
			else {
				Object.assign(params, { algorithm: rlAlgorithm, epochs: Number(rlEpochs), window: Number(rlWindow), step: Number(rlStep), evalWindows: Number(rlEvalWindows), seed: Number(rlSeed), learnExitProfiles: rlLearnExitProfiles });
				if (rlLearnExitProfiles) Object.assign(params, { protectionContractMultiplier: Number(rlProtectionMultiplier), protectionMarginPerContract: Number(rlProtectionMargin), initialBalance: Number(rlProtectionBalance), slowEmaContext: rlSlowEmaContext });
			}
			return dataMode === 'single'
				? { task: mode, datasetPath: singleDatasetPath, params }
				: { task: mode, trainDatasetPath, validationDatasetPath, testDatasetPath, params };
		}

		if (task === 'supervised-prepare') {
			return {
				task,
				datasetPath: prepareDatasetPath,
				params: {
					instrument,
					contract,
					triggerFast: Number(triggerFast),
					triggerSlow: Number(triggerSlow),
					contextFast: Number(contextFast),
					contextSlow: Number(contextSlow),
					barKind,
					barValue: Number(barValue),
					barShapeConfirmed,
					roundTripCost: Number(roundTripCost),
					labelMode,
					timestampUnit
				}
			};
		}

		return {
			task,
			datasetPath: supervisedDatasetPath,
			params: {
				backend: supervisedBackend,
				device: 'cpu',
				mode: 'new',
				epochs: Number(supervisedEpochs),
				learningRate: Number(learningRate),
				l2: Number(l2),
				seed: Number(supervisedSeed),
				trainFraction: Number(trainFraction),
				validationFraction: Number(validationFraction),
				checkpointEvery: Number(checkpointEvery)
			}
		};
	}

	async function startTraining() {
		actionError = '';
		if (!readyToStart) {
			actionError = mode === 'supervised' && task === 'supervised-prepare'
				? prepareDatasetPath ? 'Confirm that the selected file already contains the configured bars; preparation does not resample.' : 'Choose a raw bar dataset first.'
				: mode === 'rl' && rlLearnExitProfiles && (!(Number(rlProtectionMultiplier) > 0) || !(Number(rlProtectionMargin) > 0) || !(Number(rlProtectionBalance) > 0)) ? 'Enter the contract multiplier, per-contract margin, and starting balance before training protected actions.'
				: mode === 'supervised' ? 'Choose a dataset first.' : dataMode === 'splits' ? 'Choose train, validation, and test datasets.' : 'Choose a dataset first.';
			return;
		}
		if (mode === 'supervised' && task === 'supervised-train' && !supportsBackend(task, supervisedBackend)) {
			actionError = `${supervisedBackend} does not support supervised training on this server.`;
			return;
		}
		actionBusy = true;
		try {
			const response = await fetch('/api/training/jobs', {
				method: 'POST',
				headers: { 'content-type': 'application/json' },
				body: JSON.stringify(buildPayload())
			});
			const body = await response.json();
			if (!response.ok) throw new Error(parseError(body, `Unable to start ${taskLabel(task).toLowerCase()} (${response.status}).`));
			const job: TrainingJob = body.job ?? body;
			selectedJobId = job.id;
			catalog = { ...catalog, jobs: [job, ...catalog.jobs.filter((item) => item.id !== job.id)] };
		} catch (error) {
			actionError = error instanceof Error ? error.message : 'Unable to start training.';
		} finally {
			actionBusy = false;
		}
	}

	async function stopTraining() {
		if (!activeJob) return;
		actionError = '';
		try {
			const response = await fetch(`/api/training/jobs/${encodeURIComponent(activeJob.id)}`, { method: 'DELETE' });
			const body = await response.json();
			if (!response.ok) throw new Error(parseError(body, 'Unable to stop training.'));
			const job: TrainingJob = body.job ?? body;
			catalog = { ...catalog, jobs: [job, ...catalog.jobs.filter((item) => item.id !== job.id)] };
		} catch (error) {
			actionError = error instanceof Error ? error.message : 'Unable to stop training.';
		}
	}

	function canShowResults(run: any) {
		return String(run?.status ?? '').toLowerCase() === 'complete'
			&& ['ga', 'rl', 'supervised-train'].includes(String(run?.task ?? ''))
			&& !!run?.path;
	}

	async function openRunResults(run: any) {
		if (!canShowResults(run)) {
			resultsMode = true;
			resultsError = 'This run does not have saved training results.';
			return;
		}
		const request = ++resultsRequest;
		resultsMode = true;
		resultsLoading = true;
		resultsError = '';
		resultPayload = undefined;
		resultRun = run;
		selectedRunId = trainingRunKey(run);
		try {
			const query = new URLSearchParams({ task: run.task, path: run.path });
			const response = await fetch(`/api/training/results?${query}`, { cache: 'no-store' });
			const body = await response.json();
			if (!response.ok) throw new Error(parseError(body, `Unable to load results (${response.status}).`));
			if (request === resultsRequest) { resultPayload = body; resultRun = body.run ?? run; }
		} catch (error) {
			if (request === resultsRequest) resultsError = error instanceof Error ? error.message : 'Unable to load training results.';
		} finally {
			if (request === resultsRequest) resultsLoading = false;
		}
	}

	async function openSelectedJobResults() {
		if (!selectedJob || selectedJob.status !== 'complete' || !canShowResults({ task: selectedJob.task, path: selectedJob.runDir, status: selectedJob.status })) return;
		const run = catalog.runs.find((candidate) => candidate.task === selectedJob.task && candidate.path === selectedJob.runDir) ?? {
			id: selectedJob.id, task: selectedJob.task, path: selectedJob.runDir, status: selectedJob.status, updatedAt: selectedJob.updatedAt
		};
		await openRunResults(run);
	}

	function closeResults() {
		resultsRequest++;
		resultsMode = false;
		resultsLoading = false;
		resultsError = '';
	}

	function pickMode(value: Mode) {
		mode = value;
		actionError = '';
	}

	onMount(() => {
		if (active) void loadCatalog();
		pollTimer = setInterval(() => {
			if (!active) return;
			if (activeJob) {
				idlePollTicks = 0;
				void pollJob(activeJob.id);
			} else if (++idlePollTicks >= 6) {
				idlePollTicks = 0;
				void loadCatalog();
			}
		}, 1400);
		return () => {
			if (pollTimer) clearInterval(pollTimer);
		};
	});
</script>

<section class="training-workspace" aria-labelledby="training-title">
	{#if resultsMode}
		{#if resultsLoading}<div class="results-loading"><LoaderCircle size={18} class="spin"/> Loading training results…</div>
		{:else if resultsError}<div class="results-loading error" role="alert"><span>{resultsError}</span><button type="button" onclick={closeResults}>Back to training</button></div>
		{:else if resultPayload}<TrainingResults payload={resultPayload} run={resultRun} runs={visibleRuns.filter(canShowResults)} onBack={closeResults} onSelectRun={openRunResults} />{/if}
	{:else}
	<header class="training-header">
		<div>
			<div class="eyebrow"><Sparkles size={13} /> MODEL LAB</div>
			<h1 id="training-title">Train a trading model</h1>
			<p>Choose a method, data, and a small set of settings. Training runs locally on this machine.</p>
		</div>
		<div class="runtime-badge" title={capabilityNote}><Cpu size={15} /><span>{runtimeName} · CPU</span><i></i></div>
	</header>

	<div class="method-tabs" role="group" aria-label="Training method">
		<button type="button" aria-pressed={mode === 'ga'} class:active={mode === 'ga'} onclick={() => pickMode('ga')}><Dna size={16} /><span>Genetic</span></button>
		<button type="button" aria-pressed={mode === 'rl'} class:active={mode === 'rl'} onclick={() => pickMode('rl')}><Brain size={16} /><span>Reinforcement</span></button>
		<button type="button" aria-pressed={mode === 'supervised'} class:active={mode === 'supervised'} onclick={() => pickMode('supervised')}><FlaskConical size={16} /><span>Supervised</span></button>
	</div>

	<div class="training-body">
		<div class="setup-column">
			<section class="form-card data-card" aria-label="Training data">
				<header class="card-heading"><span class="step">01</span><div><b>Data</b><small>Select local Parquet datasets</small></div><Database size={16} /></header>
				{#if mode === 'ga' || mode === 'rl'}
					<div class="choice-row" aria-label="Dataset split mode">
						<button class:chosen={dataMode === 'splits'} type="button" onclick={() => (dataMode = 'splits')}>Train / validation / test</button>
						<button class:chosen={dataMode === 'single'} type="button" onclick={() => (dataMode = 'single')}>Single-file smoke test</button>
					</div>
					{#if dataMode === 'splits'}
						<div class="dataset-grid three">
			<label><span>Train</span><select bind:value={trainDatasetPath} aria-label="Training dataset"><option value="">Choose train data</option>{#each barDatasets as dataset (dataset.id)}<option value={dataset.path}>{dataset.name} · {formatBytes(dataset.sizeBytes)}</option>{/each}</select>{#if trainDatasetPath}<small class="dataset-preview" class:warning={trainPreviewWarning} aria-live="polite">{trainPreviewText}</small>{/if}</label>
			<label><span>Validation</span><select bind:value={validationDatasetPath} aria-label="Validation dataset"><option value="">Choose validation data</option>{#each barDatasets as dataset (dataset.id)}<option value={dataset.path}>{dataset.name} · {formatBytes(dataset.sizeBytes)}</option>{/each}</select>{#if validationDatasetPath}<small class="dataset-preview" class:warning={validationPreviewWarning} aria-live="polite">{validationPreviewText}</small>{/if}</label>
			<label><span>Test</span><select bind:value={testDatasetPath} aria-label="Test dataset"><option value="">Choose test data</option>{#each barDatasets as dataset (dataset.id)}<option value={dataset.path}>{dataset.name} · {formatBytes(dataset.sizeBytes)}</option>{/each}</select>{#if testDatasetPath}<small class="dataset-preview" class:warning={testPreviewWarning} aria-live="polite">{testPreviewText}</small>{/if}</label>
						</div>
						{#if splitPreviewWarning}<small class="split-preview-warning" role="alert">{splitPreviewWarning}</small>{/if}
					{:else}
		<label class="field"><span>Dataset</span><select bind:value={singleDatasetPath} aria-label="Single-file training dataset"><option value="">Choose data</option>{#each barDatasets as dataset (dataset.id)}<option value={dataset.path}>{dataset.name} · {formatBytes(dataset.sizeBytes)}</option>{/each}</select>{#if singleDatasetPath}<small class="dataset-preview" class:warning={singlePreviewWarning} aria-live="polite">{singlePreviewText}</small>{/if}</label>
						<p class="notice">This uses one file for training and evaluation. Use it for a smoke run; it is not a holdout test.</p>
					{/if}
				{:else if task === 'supervised-prepare'}
					<label class="field"><span>Raw bar dataset</span><select bind:value={prepareDatasetPath} onchange={() => (barShapeConfirmed = false)} aria-label="Raw bars for supervised preparation"><option value="">Choose OHLC bars</option>{#each barDatasets as dataset (dataset.id)}<option value={dataset.path}>{dataset.name} · {formatBytes(dataset.sizeBytes)}</option>{/each}</select></label>
					<div class="split-fields"><label><span>Instrument</span><input bind:value={instrument} maxlength="24" /></label><label><span>Contract</span><input bind:value={contract} maxlength="24" /></label></div>
					<label class="bar-shape-confirm"><input type="checkbox" bind:checked={barShapeConfirmed} aria-label="Confirm the selected dataset already contains the configured bar type and size" /><span>I confirm this file already contains {barKind} bars at {barValue}. Preparation does not convert or resample bars.</span></label>
				{:else}
					<label class="field"><span>Prepared event dataset</span><select bind:value={supervisedDatasetPath} aria-label="Prepared supervised dataset"><option value="">Choose prepared data</option>{#each preparedDatasets as dataset (dataset.id)}<option value={dataset.path}>{dataset.name} · {formatBytes(dataset.sizeBytes)}</option>{/each}</select></label>
					{#if preparedDatasetPath}<small class="selected-path">{datasetLabel(preparedDatasetPath)}</small>{/if}
				{/if}
				{#if loading}<p class="subtle"><LoaderCircle size={13} class="spin" /> Loading local datasets…</p>{:else if !usableDatasets.length}<p class="notice">No training Parquet files were found in the configured local data folders.</p>{/if}
			</section>

			<section class="form-card settings-card" aria-label="Training settings">
				<header class="card-heading"><span class="step">02</span><div><b>{mode === 'supervised' && task === 'supervised-prepare' ? 'Prepare labels' : 'Settings'}</b><small>{mode === 'ga' ? 'Evolution controls' : mode === 'rl' ? 'Policy-learning controls' : task === 'supervised-prepare' ? 'Causal EMA event definition' : 'Model fit and holdout'}</small></div><Activity size={16} /></header>
				{#if mode === 'ga'}
					<div class="fields two"><label><span>Generations</span><input type="number" min="1" max="10000" bind:value={gaGenerations} /></label><label><span>Population</span><input type="number" min="2" max="1024" bind:value={gaPopulation} /></label></div>
					<details class="advanced"><summary>Advanced <ChevronDown size={14} /></summary><label><span>Random seed</span><input type="number" min="0" bind:value={gaSeed} /></label></details>
				{:else if mode === 'rl'}
					<div class="fields two"><label><span>Algorithm</span><select bind:value={rlAlgorithm}><option value="ppo">PPO</option><option value="grpo">GRPO</option></select></label><label><span>Epochs</span><input type="number" min="1" max="10000" bind:value={rlEpochs} /></label></div>
					<div class="fields two"><label><span>Window bars</span><input type="number" min="32" max="1000000" bind:value={rlWindow} /></label><label><span>Step bars</span><input type="number" min="1" max="1000000" bind:value={rlStep} /></label></div>
					<div class="fields"><label><span>Eval windows</span><input type="number" min="0" max="10000" bind:value={rlEvalWindows} /><small class="subtle">Default 2 evaluates the first two windows. 0 evaluates all validation and test windows.</small></label></div>
					<label class="profile-toggle"><input type="checkbox" bind:checked={rlLearnExitProfiles} /><span><b>Learn per-entry exit profile</b><small>Direct long/short/hold/flat actions; one-contract cap.</small></span></label>
					{#if rlLearnExitProfiles}
						<label class="profile-toggle"><input type="checkbox" bind:checked={rlSlowEmaContext} /><span><b>Use EMA 560/612 trend context</b><small>5 ATR-normalized distance, spread, and 5-bar slope features; 617-bar warmup.</small></span></label>
						<div class="fields two"><label><span>Contract multiplier</span><input type="number" min="0.000001" step="any" bind:value={rlProtectionMultiplier} /></label><label><span>Margin per contract</span><input type="number" min="0.01" step="any" bind:value={rlProtectionMargin} /></label></div>
						<div class="fields"><label><span>Starting balance</span><input type="number" min="0.01" step="any" bind:value={rlProtectionBalance} /></label></div>
						<p class="subtle profile-note">Required for dollar-denominated P&amp;L and the one-contract margin check. The policy chooses none, a 1 ATR stop / 1.5 ATR target, or a 1 ATR trailing stop when it enters or reverses. Stops start next bar, use stop-first OHLC fills, and fill gaps at the bar open. This protected checkpoint is not yet supported by the policy inspector or backtest consumer.</p>
					{/if}
					<details class="advanced"><summary>Advanced <ChevronDown size={14} /></summary><label><span>Random seed</span><input type="number" min="0" bind:value={rlSeed} /></label></details>
				{:else if task === 'supervised-prepare'}
					<div class="fields two"><label><span>Trigger EMA fast</span><input type="number" min="1" bind:value={triggerFast} /></label><label><span>Trigger EMA slow</span><input type="number" min="2" bind:value={triggerSlow} /></label></div>
					<div class="fields two"><label><span>Context EMA fast</span><input type="number" min="1" bind:value={contextFast} /></label><label><span>Context EMA slow</span><input type="number" min="2" bind:value={contextSlow} /></label></div>
					<details class="advanced"><summary>Bar, label, and timestamp options <ChevronDown size={14} /></summary><div class="fields two"><label><span>Bar type</span><select bind:value={barKind} onchange={() => (barShapeConfirmed = false)}><option value="minute">Minute</option><option value="second">Second</option><option value="tick">Tick</option><option value="volume">Volume</option><option value="range">Range</option></select></label><label><span>Bar value</span><input type="number" min="0.000001" step="any" bind:value={barValue} oninput={() => (barShapeConfirmed = false)} /></label></div><div class="fields two"><label><span>Round-trip cost</span><input type="number" min="0" step="any" bind:value={roundTripCost} /></label><label><span>Label mode</span><select bind:value={labelMode}><option value="normal-skip-invert">Normal, skip, invert</option><option value="normal-invert">Normal, invert</option></select></label></div><div class="fields two"><label><span>Numeric timestamp unit</span><select bind:value={timestampUnit}><option value="ns">Nanoseconds</option><option value="us">Microseconds</option><option value="ms">Milliseconds</option><option value="s">Seconds</option></select></label><small class="subtle">Used for numeric timestamp columns. Text and datetime columns ignore this setting.</small></div></details>
				{:else}
					<div class="fields two"><label><span>Backend</span><select bind:value={supervisedBackend}><option value="cpu-linear">CPU linear</option><option value="candle">Candle</option></select></label><label><span>Epochs</span><input type="number" min="1" max="100000" bind:value={supervisedEpochs} /><small class="subtle">500 is the research default; use 5 for a smoke check.</small></label></div>
					<div class="fields two"><label><span>Learning rate</span><input type="number" min="0.00000001" max="1" step="any" bind:value={learningRate} /></label><label><span>L2 penalty</span><input type="number" min="0" max="1" step="any" bind:value={l2} /></label></div>
					<details class="advanced"><summary>Split and checkpoint settings <ChevronDown size={14} /></summary><div class="fields two"><label><span>Train fraction</span><input type="number" min="0.05" max="0.9" step="0.05" bind:value={trainFraction} /></label><label><span>Validation fraction</span><input type="number" min="0.05" max="0.9" step="0.05" bind:value={validationFraction} /></label></div><div class="fields two"><label><span>Random seed</span><input type="number" min="0" bind:value={supervisedSeed} /></label><label><span>Checkpoint every</span><input type="number" min="0" bind:value={checkpointEvery} /></label></div></details>
				{/if}
			</section>

			<div class="start-row">
				{#if mode === 'supervised'}
					{#if supervisedStage === 'prepare' && preparedDatasetPath}
						<button type="button" class="secondary-button" onclick={() => { supervisedDatasetPath = preparedDatasetPath; supervisedStage = 'train'; }} disabled={trainingDisabled}>Train from prepared</button>
					{:else if supervisedStage === 'train'}
						<button type="button" class="secondary-button" onclick={() => (supervisedStage = 'prepare')} disabled={trainingDisabled}>Prepare data</button>
					{/if}
				{/if}
				<button type="button" class="start-button" onclick={startTraining} disabled={trainingDisabled || !readyToStart || !supportsBackend(task, mode === 'supervised' ? supervisedBackend : 'candle')}>
					{#if actionBusy || activeJob}<LoaderCircle size={16} class="spin" />{:else}<Play size={15} fill="currentColor" />{/if}
					{task === 'supervised-prepare' ? 'Prepare dataset' : 'Start training'}
				</button>
			</div>
			{#if actionError}<p class="error" role="alert">{actionError}</p>{/if}
			{#if catalogError}<p class="error" role="alert">{catalogError}</p>{/if}
		</div>

		<aside class="monitor-column" aria-label="Training run status">
			<section class="monitor-card" aria-live="polite">
				<header class="monitor-heading"><div><div class="eyebrow">03 · RUN MONITOR</div><b>{selectedJob ? taskLabel(selectedJob.task) : 'Your next run'}</b></div>
					{#if selectedJob}<span class="status" class:running={selectedJob.status === 'running' || selectedJob.status === 'queued'} class:failed={selectedJob.status === 'failed'} class:complete={selectedJob.status === 'complete'}><i></i>{statusLabel(selectedJob.status)}</span>{/if}
				</header>
				{#if selectedJob}
					<div class="job-meta"><span>{selectedJob.runDir ?? selectedJob.datasetPath ?? ''}</span><time>{new Date(selectedJob.updatedAt).toLocaleString()}</time></div>
					{#if selectedJob.progress}<div class="progress-info">{typeof selectedJob.progress === 'string' ? selectedJob.progress : JSON.stringify(selectedJob.progress)}</div>{/if}
					{#if selectedJob.error}<p class="error">{selectedJob.error}</p>{/if}
					{#if activeJob?.id === selectedJob.id}<button class="stop-button" type="button" onclick={stopTraining}><CircleStop size={15} />Stop training</button>{/if}
					{#if logText}<details class="log-panel" open={selectedJob.status === 'running'}><summary>Live output <span>{logText.split('\n').length} lines</span><ChevronDown size={14}/></summary><pre>{logText.split('\n').slice(-220).join('\n')}</pre></details>{:else if selectedJob.status === 'queued' || selectedJob.status === 'running'}<p class="subtle"><LoaderCircle size={13} class="spin" /> Waiting for trainer output…</p>{/if}
					{#if canShowResults({ task: selectedJob.task, path: selectedJob.runDir, status: selectedJob.status })}<button class="results-button" type="button" onclick={openSelectedJobResults}><BarChart3 size={14}/>View training results</button>{/if}
				{:else}
					<div class="empty-monitor"><div class="empty-icon"><Sparkles size={20} /></div><b>Ready when you are</b><span>Choose a method and dataset. You can watch progress here while the model trains.</span></div>
				{/if}
			</section>

			<section class="history-card" aria-label="Recent training runs">
				<header><div><b>Recent runs</b><small>{visibleRuns.length} available</small></div><button type="button" aria-label="Refresh runs" onclick={() => void loadCatalog()} disabled={loading}><RefreshCw size={14} /></button></header>
				{#if !visibleRuns.length}<p class="subtle">Completed model runs will appear here.</p>{:else}<div class="history-list">{#each visibleRuns as run (trainingRunKey(run))}<button type="button" class:active={selectedRunId === trainingRunKey(run)} onclick={() => void openRunResults(run)} disabled={!canShowResults(run)}><span class="run-icon"><Check size={13} /></span><span><b>{run.name ?? run.id ?? taskLabel(run.task ?? 'ga')}</b><small>{taskLabel(run.task ?? run.engine ?? 'ga')} · {run.path ?? ''}</small></span><span class="run-state">{run.status ?? 'saved'}</span></button>{/each}</div>{/if}
				{#if selectedRunId}{#each visibleRuns.filter((run) => trainingRunKey(run) === selectedRunId) as run}<div class="run-detail"><span>{run.path}</span>{#if run.artifacts}<small>{Array.isArray(run.artifacts) ? run.artifacts.join(' · ') : JSON.stringify(run.artifacts)}</small>{/if}</div>{/each}{/if}
			</section>
		</aside>
	</div>
	{/if}
</section>

<style>
	.training-workspace{height:100%;min-height:0;display:flex;flex-direction:column;gap:10px;color:#30332b;overflow:hidden}
	.results-loading{display:flex;align-items:center;justify-content:center;gap:9px;flex:1;min-height:0;color:#777164;font-size:11px}.results-loading.error{flex-direction:column;color:#a74f42}.results-loading button{border:1px solid #e1ddd2;border-radius:7px;background:#fbfaf7;padding:7px 10px;color:#57594e;font-size:10px;cursor:pointer}
	.training-header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex:0 0 auto;padding:2px 3px}
	.eyebrow{display:flex;align-items:center;gap:6px;color:#a3864c;font-size:9px;font-weight:800;letter-spacing:.14em}
	.training-header h1{margin:4px 0 2px;font:700 19px/1.2 Manrope,'DM Sans',sans-serif;letter-spacing:-.03em;color:#30332b}
	.training-header p{margin:0;color:#858174;font-size:10px;line-height:1.4}
	.runtime-badge{display:flex;align-items:center;gap:8px;flex:0 0 auto;padding:8px 10px;border:1px solid #e7e2d7;border-radius:9px;background:#fbfaf7;color:#68665a;font-size:10px;font-weight:650}
	.runtime-badge i{width:7px;height:7px;border-radius:50%;background:#729477;box-shadow:0 0 0 3px #72947720}
	.method-tabs{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px;flex:0 0 auto;padding:4px;border:1px solid #e8e4db;border-radius:11px;background:#eeece5}
	.method-tabs button{min-width:0;height:34px;display:flex;align-items:center;justify-content:center;gap:7px;border:1px solid transparent;border-radius:8px;background:transparent;color:#7a776b;font-size:10px;font-weight:650;transition:background .18s ease,color .18s ease,box-shadow .18s ease}
	.method-tabs button:hover{color:#3f443a}.method-tabs button.active{border-color:#e7e2d7;background:#fffefa;color:#384136;box-shadow:0 2px 6px #383b3110}
	.training-body{display:grid;grid-template-columns:minmax(0,1.08fr) minmax(290px,.92fr);gap:10px;min-height:0;flex:1;overflow:hidden}
	.setup-column,.monitor-column{min-width:0;min-height:0;display:flex;flex-direction:column;gap:9px;overflow:auto;scrollbar-width:thin;scrollbar-color:#c8c3b6 transparent}
	.setup-column{padding-right:2px}.monitor-column{padding-right:2px}
	.form-card,.monitor-card,.history-card{min-width:0;border:1px solid #e8e4db;border-radius:11px;background:#fbfaf7;box-shadow:0 2px 7px #403b2c08}
	.form-card{padding:11px 12px}
	.card-heading{display:flex;align-items:center;gap:9px;margin-bottom:10px}
	.card-heading :global(svg){margin-left:auto;color:#9b8b63}.card-heading b,.card-heading small{display:block}.card-heading b{font-size:11px;color:#494a40}.card-heading small{margin-top:2px;color:#979184;font-size:9px}
	.step{width:24px;height:24px;display:grid;place-items:center;border-radius:7px;background:#f0eee7;color:#9c895a;font-size:9px;font-weight:800}
	.choice-row{display:flex;gap:5px;margin-bottom:9px;padding:3px;border-radius:8px;background:#f0eee8}
	.choice-row button{min-width:0;flex:1;min-height:27px;padding:4px 6px;border:1px solid transparent;border-radius:6px;background:transparent;color:#817d70;font-size:9px;font-weight:600}
	.choice-row button.chosen{border-color:#e5e1d8;background:#fffefa;color:#4a4e43;box-shadow:0 1px 3px #34362c0c}
	.dataset-grid{display:grid;gap:7px}.dataset-grid.three{grid-template-columns:repeat(3,minmax(0,1fr))}
	.field,.dataset-grid label,.fields label,.split-fields label,.advanced label{min-width:0;display:grid;gap:4px;color:#7b776b;font-size:9px;font-weight:600}
	.dataset-preview{min-height:10px;color:#8b8577;font-size:8px;font-weight:500;line-height:1.35;overflow-wrap:anywhere}.dataset-preview.warning{color:#9b7541}.split-preview-warning{display:block;margin-top:7px;color:#a24f42;font-size:9px;line-height:1.4}
	.field select,.dataset-grid select,.fields input,.fields select,.split-fields input,.advanced input,.advanced select{width:100%;min-width:0;height:31px;padding:0 8px;border:1px solid #e5e1d8;border-radius:7px;background:#fffefa;color:#4f5046;font-size:10px;outline:0}
	.bar-shape-confirm{display:flex;align-items:flex-start;gap:7px;margin-top:8px;color:#8b7546;font-size:9px;line-height:1.45;cursor:pointer}
	.bar-shape-confirm input{flex:0 0 auto;margin:1px 0 0;accent-color:#9b8047}
	.profile-toggle{display:flex!important;align-items:flex-start;gap:8px;margin-top:9px;padding:8px;border:1px solid #e8e4db;border-radius:8px;background:#fbfaf7;cursor:pointer}
	.profile-toggle input{flex:0 0 auto;width:13px;height:13px;margin:1px 0 0;accent-color:#718a72}
	.profile-toggle span{display:grid;gap:2px}.profile-toggle b{color:#55564b;font-size:9px}.profile-toggle small{color:#8b8577;font-size:8px;font-weight:500}
	.profile-note{display:block;margin:6px 0 0;padding:7px 8px;border-radius:7px;background:#f8f3e8;color:#8b7546;line-height:1.45}
	.field select:focus,.dataset-grid select:focus,.fields input:focus,.fields select:focus,.split-fields input:focus,.advanced input:focus,.advanced select:focus{border-color:#b39a61;box-shadow:0 0 0 3px #b39a611d}
	.fields{display:grid;gap:7px;margin-top:7px}.fields.two,.split-fields{grid-template-columns:repeat(2,minmax(0,1fr))}.split-fields{display:grid;gap:7px;margin-top:8px}
	.advanced{margin-top:8px;border-top:1px solid #eeece5;padding-top:7px}.advanced summary,.log-panel summary{display:flex;align-items:center;gap:6px;list-style:none;cursor:pointer;color:#807b6d;font-size:9px;font-weight:650}.advanced summary::-webkit-details-marker,.log-panel summary::-webkit-details-marker{display:none}.advanced summary :global(svg:last-child),.log-panel summary :global(svg){margin-left:auto;transition:transform .18s ease}.advanced[open] summary :global(svg:last-child),.log-panel[open] summary :global(svg){transform:rotate(180deg)}
	.advanced>label{margin-top:7px}
	.notice{margin:8px 0 0;padding:7px 8px;border-radius:7px;background:#f8f3e8;color:#8b7546;font-size:9px;line-height:1.45}
	.subtle{display:flex;align-items:center;gap:6px;margin:8px 0 0;color:#989386;font-size:9px}.selected-path{display:block;margin-top:6px;overflow-wrap:anywhere;color:#958f81;font-size:9px}
	.start-row{display:flex;justify-content:flex-end;gap:7px;flex:0 0 auto}.start-button,.secondary-button,.stop-button{min-height:36px;display:inline-flex;align-items:center;justify-content:center;gap:7px;padding:0 12px;border:1px solid #343a30;border-radius:8px;background:#343a30;color:#f8f6ed;font-size:10px;font-weight:700;transition:transform .16s ease,background .16s ease,box-shadow .16s ease}.start-button:hover:not(:disabled){transform:translateY(-1px);background:#454c40;box-shadow:0 4px 12px #30372a24}.start-button:disabled{cursor:not-allowed;opacity:.45}
	.results-button{display:flex;align-items:center;justify-content:center;gap:6px;width:100%;min-height:31px;margin-top:9px;border:1px solid #dfe7dd;border-radius:7px;background:#f4f8f1;color:#5f795e;font-size:9px;font-weight:700;cursor:pointer}.results-button:hover{background:#ebf2e8}
	.secondary-button{border-color:#e2ddd2;background:#f7f6f1;color:#676459}.stop-button{min-height:28px;margin:6px 0 2px;border-color:#e8c8c0;background:#fbefeb;color:#a24f41;font-size:9px}.error{margin:7px 0 0;color:#a94b3e;font-size:9px;line-height:1.45}
	.monitor-column{overflow:hidden}.monitor-card{min-height:0;flex:1;display:flex;flex-direction:column;overflow:hidden;padding:11px 12px}.monitor-heading,.history-card>header{display:flex;align-items:center;justify-content:space-between;gap:8px;flex:0 0 auto}.monitor-heading b{display:block;margin-top:4px;color:#484a40;font:700 12px Manrope,'DM Sans',sans-serif}.status{display:flex;align-items:center;gap:5px;padding:5px 7px;border-radius:99px;background:#f0eee8;color:#8a8475;font-size:8px;font-weight:750;text-transform:uppercase;letter-spacing:.05em}.status i{width:6px;height:6px;border-radius:50%;background:#aaa493}.status.running{background:#f7f1e4;color:#8d7444}.status.running i{background:#b6934a;animation:pulse 1.4s ease-in-out infinite}.status.complete{background:#eaf1e9;color:#60795f}.status.complete i{background:#779674}.status.failed{background:#f8ece8;color:#a35447}.status.failed i{background:#bd6c5a}
	.job-meta{display:grid;gap:4px;margin-top:9px;padding:7px 0;border-top:1px solid #eeece5;border-bottom:1px solid #eeece5;color:#8c877a;font-size:8px}.job-meta span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.job-meta time{color:#a19b8e}.progress-info{margin-top:8px;overflow-wrap:anywhere;color:#777468;font-size:9px;line-height:1.4}.log-panel{min-height:0;margin-top:8px}.log-panel pre{max-height:170px;overflow:auto;margin:6px 0 0;padding:8px;border:1px solid #ece8df;border-radius:7px;background:#f3f1eb;color:#5b5c52;font:9px/1.45 ui-monospace,SFMono-Regular,monospace;white-space:pre-wrap;overflow-wrap:anywhere}.log-panel{display:flex;flex-direction:column;flex:1}.log-panel[open]{min-height:80px}.log-panel summary{flex:0 0 auto}.log-panel summary span{margin-left:auto;color:#aaa393;font-size:8px;font-weight:500}.log-panel summary :global(svg){margin-left:2px}.log-panel pre{min-height:0;flex:1}.empty-monitor{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:8px;padding:18px;text-align:center;color:#918d82}.empty-monitor b{color:#68685e;font:700 12px Manrope,'DM Sans',sans-serif}.empty-monitor span{max-width:270px;font-size:9px;line-height:1.55}.empty-icon{width:38px;height:38px;display:grid;place-items:center;border-radius:11px;background:#f0eee8;color:#a18b57}
	.history-card{flex:0 0 auto;padding:10px 12px}.history-card>header{margin-bottom:7px}.history-card>header b,.history-card>header small{display:block}.history-card>header b{color:#56564c;font-size:10px}.history-card>header small{margin-top:2px;color:#9a9588;font-size:8px}.history-card>header button{width:27px;height:27px;display:grid;place-items:center;border:1px solid #e7e3da;border-radius:7px;background:#fffefa;color:#777366}.history-list{max-height:112px;display:flex;flex-direction:column;gap:4px;overflow:auto}.history-list>button{min-width:0;display:grid;grid-template-columns:22px minmax(0,1fr) auto;align-items:center;gap:7px;padding:5px;border:1px solid transparent;border-radius:7px;background:transparent;text-align:left}.history-list>button:hover,.history-list>button.active{border-color:#ebe7de;background:#f5f3ed}.history-list b,.history-list small{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.history-list b{color:#626157;font-size:8px}.history-list small{margin-top:2px;color:#9c9689;font-size:7px}.run-icon{width:20px;height:20px;display:grid;place-items:center;border-radius:6px;background:#edf1e9;color:#70866c}.run-state{color:#999385;font-size:7px;text-transform:uppercase}.run-detail{display:grid;gap:3px;margin-top:5px;padding:6px 7px;border-radius:6px;background:#f3f1eb;color:#918a7c;font-size:8px;overflow-wrap:anywhere}.run-detail small{font-size:8px;line-height:1.4}:global(.spin){animation:spin 1.1s linear infinite}
	@keyframes spin{to{transform:rotate(360deg)}}@keyframes pulse{50%{opacity:.4;box-shadow:0 0 0 4px #b6934a20}}
	@media(max-width:900px){.training-body{grid-template-columns:minmax(0,1fr) minmax(270px,.9fr);gap:8px}.dataset-grid.three{grid-template-columns:1fr}.dataset-grid.three label{display:grid;grid-template-columns:82px minmax(0,1fr);align-items:center}.setup-column,.monitor-column{gap:7px}}
	@media(max-width:640px){.training-workspace{gap:7px}.training-header h1{font-size:16px}.training-header p{max-width:245px;font-size:9px}.runtime-badge{gap:5px;padding:7px;font-size:8px}.method-tabs button{height:32px;gap:5px;font-size:9px}.training-body{display:flex;flex-direction:column;gap:7px;overflow:auto;overscroll-behavior:contain;padding-right:1px}.setup-column,.monitor-column{flex:0 0 auto;height:max-content;min-height:max-content;overflow:visible}.monitor-card{min-height:160px;flex:1}.log-panel pre{max-height:110px}.history-card{min-height:60px}.dataset-grid.three{grid-template-columns:1fr}.dataset-grid.three label{grid-template-columns:72px minmax(0,1fr)}.form-card{padding:9px 10px}.card-heading{margin-bottom:8px}.choice-row button{font-size:8px}.start-button,.secondary-button{min-height:40px}.start-row .secondary-button{padding:0 8px;font-size:9px}}
	@media(max-width:640px) and (orientation:landscape){.training-header{min-height:36px}.training-header p{display:none}.training-header h1{margin-top:2px;font-size:14px}.method-tabs button{height:29px}.training-body{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,.9fr);grid-template-rows:minmax(0,1fr);overflow:hidden}.setup-column,.monitor-column{height:auto;min-height:0;flex:initial;overflow:auto}.monitor-card{min-height:110px}.history-card{max-height:120px;overflow:auto}.form-card{padding:7px 9px}.fields{gap:5px;margin-top:5px}.field select,.dataset-grid select,.fields input,.fields select,.split-fields input,.advanced input,.advanced select{height:27px}}
	@media(prefers-reduced-motion:reduce){.training-workspace *{scroll-behavior:auto!important;animation-duration:.01ms!important;animation-iteration-count:1!important;transition-duration:.01ms!important}}
</style>
