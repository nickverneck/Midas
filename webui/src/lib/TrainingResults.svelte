<script lang="ts">
	import { ArrowLeft, Box, Braces, Check, CircleAlert, FileText, Gauge, Sparkles } from 'lucide-svelte';
	import type { TopologySnapshot } from './sweep-topology';
	import SweepTopology3D from './SweepTopology3D.svelte';
	import TrainingTraceChart from './TrainingTraceChart.svelte';
	export let payload: any;
	export let run: any;
	export let runs: any[] = [];
	export let onBack: () => void;
	export let onSelectRun: (run: any) => void;

	type ResultTab = 'overview' | 'topology' | 'artifacts';
	let tab: ResultTab = 'overview';
	$: task = String(payload?.task ?? run?.task ?? 'ga');
	$: result = payload?.result ?? {};
	$: summary = result?.summary ?? {};
	$: generations = Array.isArray(result?.generations) ? result.generations : [];
	$: history = Array.isArray(result?.history) ? result.history : [];
	$: testSummary = result?.testSummary ?? null;
	$: supervised = result?.metrics ?? {};
	$: supervisedSummary = result?.summary ?? {};
	$: supervisedHoldout = supervisedSummary.holdout ?? supervised.holdout ?? {};
	$: topology = result?.topology as TopologySnapshot | undefined;
	$: taskName = task === 'ga' ? 'Genetic algorithm' : task === 'rl' ? `${summary.algorithm?.toUpperCase?.() ?? 'RL'} training` : 'Supervised model';
	$: holdoutWarning = payload?.chronologyVerified === true ? '' : payload?.validationWarning ?? (payload?.splitMode === 'single-file-smoke' ? 'Single-file smoke run: the same data was used for train, validation, and test; results are not out-of-sample.' : 'A chronological holdout was not verified for this run. Treat evaluation metrics as validation results until split provenance confirms otherwise.');
	let splitRows: Array<Record<string, any>> = [];
	$: splitRows = ['train', 'validation', 'holdout'].map((name) => ({ name, ...((supervisedSummary[name] ?? supervised[name]) as Record<string, any> ?? {}) })).filter((split: Record<string, any>) => split.rows !== undefined || split.accuracy !== undefined);
	$: datasetPath = payload?.dataset?.datasetPath ?? payload?.dataset?.trainDatasetPath ?? 'Dataset unavailable';
	$: runPath = run?.path ?? payload?.run?.path ?? '';
	let shownRunPath = '';
	$: if (runPath !== shownRunPath) { shownRunPath = runPath; tab = 'overview'; }
	$: artifacts = Array.isArray(payload?.run?.artifacts) ? payload.run.artifacts : [];
	$: resultRunKey = (candidate: any) => `${candidate.task ?? ''}|${candidate.path ?? ''}`;

	function number(value: unknown, digits = 2) {
		if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
		return new Intl.NumberFormat(undefined, { maximumFractionDigits: digits }).format(value);
	}
	function money(value: unknown) { return typeof value === 'number' && Number.isFinite(value) ? `${value < 0 ? '−' : ''}$${number(Math.abs(value), 2)}` : '—'; }
	function totalCosts(commission: unknown, slippage: unknown) {
		return typeof commission === 'number' && Number.isFinite(commission) && typeof slippage === 'number' && Number.isFinite(slippage)
			? money(commission + slippage)
			: '—';
	}
	function percent(value: unknown) { return typeof value === 'number' && Number.isFinite(value) ? `${number(value * 100, 1)}%` : '—'; }
	function testTimeRange(value: any) {
		if (!value || typeof value.start !== 'string' || typeof value.end !== 'string') return '';
		const kind = value.kind === 'evaluated-windows' ? 'Evaluated window range' : 'Source test split range';
		const start = new Date(value.start);
		const end = new Date(value.end);
		if (!Number.isFinite(start.getTime()) || !Number.isFinite(end.getTime())) return `${kind}: ${value.start} – ${value.end}`;
		return `${kind}: ${start.toLocaleString()} – ${end.toLocaleString()}`;
	}
	function json(value: unknown) { return value == null ? 'Not recorded' : JSON.stringify(value, null, 2); }
	function openTab(next: ResultTab) { tab = next; }
</script>

<section class="results-view" aria-labelledby="results-title">
	<header class="results-header">
		<div class="heading-line"><button type="button" class="back" onclick={onBack} aria-label="Back to training setup"><ArrowLeft size={16}/></button><div><span class="eyebrow"><Sparkles size={12}/> TRAINING RESULTS</span><h1 id="results-title">{run?.name ?? taskName}</h1><p>{run?.updatedAt ? new Date(run.updatedAt).toLocaleString() : 'Saved training run'} <span>·</span> {runPath.split('/').at(-1) ?? runPath}</p></div></div>
		<div class="header-actions">
			{#if runs.length > 1}<label class="run-picker"><span>Run</span><select value={resultRunKey(run)} onchange={(event) => { const selected = runs.find((candidate) => resultRunKey(candidate) === event.currentTarget.value); if (selected) onSelectRun(selected); }} aria-label="Select a saved training run">{#each runs as candidate (resultRunKey(candidate))}<option value={resultRunKey(candidate)}>{candidate.name ?? candidate.task} · {String(candidate.updatedAt ?? '').slice(0, 16)}</option>{/each}</select></label>{/if}
			<span class="complete"><Check size={13}/> Complete</span>
		</div>
	</header>

	<div class="result-tabs" aria-label="Training result views" role="tablist">
		<button type="button" role="tab" aria-selected={tab === 'overview'} class:active={tab === 'overview'} onclick={() => openTab('overview')}><Gauge size={14}/> Overview</button>
		{#if task === 'ga'}<button type="button" role="tab" aria-selected={tab === 'topology'} class:active={tab === 'topology'} onclick={() => openTab('topology')}><Box size={14}/> 3D evolution</button>{/if}
		<button type="button" role="tab" aria-selected={tab === 'artifacts'} class:active={tab === 'artifacts'} onclick={() => openTab('artifacts')}><FileText size={14}/> Artifacts</button>
	</div>

	<div class="result-content" role="tabpanel">
		{#if tab === 'overview'}
			{#if task === 'ga'}
				{#if holdoutWarning}<div class="warning"><CircleAlert size={15}/><span>{holdoutWarning}</span></div>{/if}
				<div class="metric-grid">
					<article class="metric-card"><span>Candidates</span><strong>{number(summary.candidateCount, 0)}</strong><small>evaluated across {number(summary.generationCount, 0)} generations</small></article>
					<article class="metric-card"><span>Best evaluation fitness</span><strong>{number(summary.bestEvalFitness, 3)}</strong><small>generation {number(summary.bestGeneration, 0)}, candidate {number(summary.bestCandidate, 0)}</small></article>
					<article class="metric-card"><span>Best fitness candidate P&amp;L</span><strong>{money(summary.fitnessCandidateEvalNetPnl)}</strong><small>evaluation net P&amp;L for the fitness winner</small></article>
					<article class="metric-card"><span>Highest evaluation P&amp;L</span><strong>{money(summary.maxEvalNetPnl)}</strong><small>maximum candidate P&amp;L, independent of fitness</small></article>
				</div>
				<TrainingTraceChart title="Evolution by generation" subtitle="Best and average evaluation fitness. Higher fitness is better." points={generations.map((point: any) => ({ label: `Gen ${point.generation}`, values: { best: point.bestEvalFitness, mean: point.meanEvalFitness } }))} series={[{ key: 'best', label: 'Best candidate', color: '#718a72' }, { key: 'mean', label: 'Population mean', color: '#b28b4c' }]} />
				<div class="info-strip"><Box size={15}/><span>The 3D view plots the recorded generation, population slot, and evaluation fitness for every sampled candidate. Population slots are discrete observations, so no interpolated surface is drawn.</span><button type="button" onclick={() => openTab('topology')}>Open topology</button></div>
			{:else if task === 'rl'}
				{#if holdoutWarning}<div class="warning"><CircleAlert size={15}/><span>{holdoutWarning}</span></div>{/if}
				{#if result.protectionProfiles}
					<section class="protection-card" aria-label="Learned direct actions and exit profiles">
						<header><div><h2>Direct actions and exit profiles</h2><p>Policy action mapping and simulated exits for this protected RL checkpoint.</p></div><span class="protection-badge">1 contract max</span></header>
						<p class="protection-meta">{result.protectionProfiles.actionSchema ?? result.protectionProfiles.schema} · {result.protectionProfiles.intrabarFillPolicy} · {result.protectionProfiles.entryPolicy} · {result.protectionProfiles.terminalPositionPolicy}</p>
						<div class="protection-grid">{#each result.protectionProfiles.profiles ?? [] as profile (profile.id)}<article><span>{profile.name}</span><strong>{number(result.protectionProfiles.validationAverageProfileEntriesPerWindow?.[profile.id], 1)}</strong><small>average validation entries / window</small></article>{/each}</div>
						{#if result.protectionProfiles.validationActionFractions}<div class="protection-actions"><span>Validation actions</span><b>Long {percent(result.protectionProfiles.validationActionFractions.long)}</b><b>Short {percent(result.protectionProfiles.validationActionFractions.short)}</b><b>Hold {percent(result.protectionProfiles.validationActionFractions.hold)}</b><b>Flat {percent(result.protectionProfiles.validationActionFractions.flat)}</b></div>{/if}
						<p class="protection-meta">Multiplier {number(result.protectionProfiles.contractMultiplier, 2)} · margin/contract {money(result.protectionProfiles.marginPerContract)} · start {money(result.protectionProfiles.startingBalance)} · commission {money(result.protectionProfiles.commissionRoundTurn)} RT · slippage {money(result.protectionProfiles.slippagePerContractPerSide)} / side</p>
						{#if result.protectionProfiles.slowEmaContext?.enabled}<p class="protection-meta">EMA 560/612 trend context · {number(result.protectionProfiles.slowEmaContext.warmupBars, 0)}-bar warmup · price distance, EMA spread, and 5-bar slopes normalized by ATR14.</p>{/if}
						<p class="protection-meta">Reward: {result.protectionProfiles.rewardPolicy}</p>
						<p class="protection-meta">{result.protectionProfiles.inferenceSupport}</p>
					</section>
				{/if}
				<div class="metric-grid">
					<article class="metric-card"><span>Epochs</span><strong>{number(summary.epochCount, 0)}</strong><small>{summary.algorithm?.toUpperCase?.() ?? 'RL'} policy training</small></article>
					<article class="metric-card"><span>Best logged fitness</span><strong>{number(summary.bestLoggedFitness, 3)}</strong><small>epoch {number(summary.bestFitnessEpoch, 0)}</small></article>
					<article class="metric-card"><span>Best validation P&amp;L</span><strong>{money(summary.bestEvalPnl)}</strong><small>epoch {number(summary.bestEvalPnlEpoch, 0)}</small></article>
					<article class="metric-card"><span>Final validation P&amp;L</span><strong>{money(summary.finalEvalPnl)}</strong><small>last recorded epoch</small></article>
				</div>
				{#if testSummary}
					<section class="test-summary-card protection-card" aria-label="RL test dataset metrics">
						<header><div><h2>{payload?.chronologyVerified === true ? 'Chronological holdout test' : testSummary.sameDatasetAsTraining === true ? 'In-sample test / validation' : 'Test metrics (unverified)'}</h2><p>{payload?.chronologyVerified === true ? 'Evaluated after reloading the best validation checkpoint on the separate chronological test split.' : testSummary.sameDatasetAsTraining === true ? 'The same dataset was used for training, validation, and test; these metrics are in-sample only.' : 'This test dataset is not verified as a chronological holdout. Read these metrics alongside the warning above.'}</p></div><span>{testSummary.availableWindowCount !== undefined ? `${number(testSummary.evaluationWindowCount, 0)} / ${number(testSummary.availableWindowCount, 0)} windows` : `${number(testSummary.evaluationWindowCount, 0)} windows`}</span></header>
						{#if testSummary.availableWindowCount !== undefined || testSummary.windowBars !== undefined || testSummary.configuredWindowBars != null || testSummary.timeRange}
							<div class="training-details coverage-details">
								{#if testSummary.evaluatedAllEligibleWindows !== undefined}<span>All eligible windows <b>{testSummary.evaluatedAllEligibleWindows ? 'evaluated' : 'not evaluated'}</b></span>{/if}
								{#if testSummary.configuredWindowBars != null}<span>Configured window / step <b>{number(testSummary.configuredWindowBars, 0)} / {number(testSummary.stepBars, 0)} bars</b></span>{/if}
								{#if testSummary.windowBars != null}<span>First evaluated window <b>{number(testSummary.windowBars, 0)} bars{testSummary.configuredWindowBars != null && testSummary.windowBars < testSummary.configuredWindowBars ? ' (clipped after warmup)' : ''}</b></span>{/if}
								{#if testSummary.timeRange}<span>{testTimeRange(testSummary.timeRange)}</span>{/if}
							</div>
						{/if}
						<p class="protection-meta">Values below are means of per-window metrics, not a combined full-period trade ledger. {#if testSummary.overlappingWindows === true}Overlapping windows are correlated, so these summaries are not independent evidence.{:else}These window summaries are exploratory and do not establish independent evidence.{/if}</p>
						<div class="metric-grid">
							<article class="metric-card featured"><span>Test P&amp;L avg/window</span><strong>{money(testSummary.pnl)}</strong><small>realized avg/window {money(testSummary.realizedPnl)}</small></article>
							<article class="metric-card"><span>Sortino avg/window</span><strong>{number(testSummary.sortino, 3)}</strong></article>
							<article class="metric-card"><span>Max drawdown avg/window</span><strong>{money(testSummary.maxDrawdown)}</strong></article>
							<article class="metric-card"><span>Costs avg/window</span><strong>{totalCosts(testSummary.commission, testSummary.slippage)}</strong><small>commission {money(testSummary.commission)} · slippage {money(testSummary.slippage)}</small></article>
						</div>
						<div class="training-details"><span>Entries avg/window <b>{number(testSummary.entries, 1)}</b></span><span>Exits avg/window <b>{number(testSummary.exits, 1)}</b></span><span>Flips avg/window <b>{number(testSummary.flips, 1)}</b></span><span>Average hold/window <b>{number(testSummary.averageHoldBars, 1)} bars</b></span></div>
						<div class="protection-actions"><span>Avg action mix/window</span><b>{testSummary.actionMode === 'direct' ? 'Long' : 'Buy'} {percent(testSummary.actionFractions?.long)}</b><b>{testSummary.actionMode === 'direct' ? 'Short' : 'Sell'} {percent(testSummary.actionFractions?.short)}</b><b>{testSummary.actionMode === 'direct' ? 'Hold' : 'Hold'} {percent(testSummary.actionFractions?.hold)}</b><b>{testSummary.actionMode === 'direct' ? 'Flat' : 'Revert'} {percent(testSummary.actionFractions?.flat)}</b></div>
						{#if Array.isArray(testSummary.averageProfileEntryCounts)}<p class="protection-meta">Average profile entries / window: none {number(testSummary.averageProfileEntryCounts[0], 1)} · fixed {number(testSummary.averageProfileEntryCounts[1], 1)} · trailing {number(testSummary.averageProfileEntryCounts[2], 1)}</p>{/if}
					</section>
				{/if}
					<TrainingTraceChart title="Learning curve" subtitle="Recorded training and validation P&amp;L by epoch." points={history.map((point: any) => ({ label: `Epoch ${point.epoch}`, values: { train: point.trainPnl, validation: point.evalPnl } }))} series={[{ key: 'train', label: 'Train P&L', color: '#b28b4c' }, { key: 'validation', label: 'Validation P&L', color: '#718a72' }]} />
				<div class="training-details"><span>Final validation drawdown <b>{money(summary.finalEvalDrawdown)}</b></span><span>Policy loss <b>{number(summary.finalPolicyLoss, 4)}</b></span><span>Total loss <b>{number(summary.finalTotalLoss, 2)}</b></span><span>Entropy <b>{number(summary.finalEntropy, 4)}</b></span></div>
			{:else}
				{#if supervisedSummary.holdout || supervised.holdout}
					<div class="metric-grid">
						<article class="metric-card featured"><span>Holdout accuracy</span><strong>{percent(supervisedHoldout.accuracy)}</strong><small>held-out for this run · {number(supervisedHoldout.rows, 0)} events</small></article>
						<article class="metric-card"><span>Holdout macro F1</span><strong>{number(supervisedHoldout.macro_f1, 3)}</strong><small>balanced performance across actions</small></article>
						<article class="metric-card"><span>Holdout cross entropy</span><strong>{number(supervisedHoldout.cross_entropy, 3)}</strong><small>lower is better</small></article>
						<article class="metric-card"><span>Holdout predicted P&amp;L</span><strong>{money(supervisedHoldout.predicted_pnl)}</strong><small>{number(supervisedHoldout.sessions, 0)} holdout sessions</small></article>
					</div>
				{:else}
					<div class="warning"><CircleAlert size={15}/><span>This run has no recorded holdout split. Its train and validation metrics do not show out-of-sample performance.</span></div>
				{/if}
				{#if supervisedHoldout.predicted_pnl !== undefined}
					<section class="baseline-card" aria-label="Holdout event-label baselines">
						<header><div><h2>Holdout event-label baselines</h2><p>Fixed action choices on the same labeled crossover events; diagnostic comparisons, not separate engine replays.</p></div></header>
						<div class="baseline-grid">
							<article class="baseline-row model"><span>Model policy</span><strong>{money(supervisedHoldout.predicted_pnl)}</strong></article>
							<article class="baseline-row"><span>Always normal</span><strong>{money(supervisedHoldout.always_normal_pnl)}</strong></article>
							<article class="baseline-row"><span>Always skip</span><strong>{money(supervisedHoldout.always_skip_pnl)}</strong></article>
							<article class="baseline-row"><span>Always invert</span><strong>{money(supervisedHoldout.always_invert_pnl)}</strong></article>
						</div>
						<div class="action-mix"><span>Model action mix</span><b>{number(supervisedHoldout.normal_actions, 0)} normal</b><b>{number(supervisedHoldout.skip_actions, 0)} skip</b><b>{number(supervisedHoldout.invert_actions, 0)} invert</b></div>
					</section>
				{/if}
				<section class="split-card"><header><div><h2>Split comparison</h2><p>Chronological event and session metrics for each data split.</p></div><span class:passed={supervisedSummary.leakageCheck === 'passed' || supervised.leakage_check === 'passed'} class="leakage">Leakage check · {supervisedSummary.leakageCheck ?? supervised.leakage_check ?? 'not recorded'}</span></header>
					{#if splitRows.length}<div class="split-grid">{#each splitRows as split (split.name)}<article><span class="split-name">{split.name}</span><strong>{percent(split.accuracy)}</strong><small>accuracy · macro F1 {number(split.macro_f1, 3)}</small><div><span>{number(split.rows, 0)} events</span><span>{number(split.sessions, 0)} sessions</span></div><small class="pnl">Predicted P&amp;L <b>{money(split.predicted_pnl)}</b></small></article>{/each}</div>{:else}<div class="empty">No split metrics were found in this run.</div>{/if}
				</section>
			{/if}
			<div class="source-line"><span>Dataset</span><code>{datasetPath}</code>{#if task === 'supervised-train'}<span>·</span><span>{number(supervisedSummary.featureCount ?? supervised.feature_count, 0)} features</span>{/if}</div>
		{:else if tab === 'topology' && task === 'ga'}
			{#if topology}<SweepTopology3D snapshot={topology} title="Evolution topology" description={`Showing ${number(summary.sampledCandidateCount, 0)} plotted candidates from ${number(summary.candidateCount, 0)} evaluated candidates.`} allowSurface={false} metricOptions={[{ key: 'evalFitness', label: 'Evaluation fitness' }, { key: 'fitness', label: 'Training fitness' }, { key: 'netPnl', label: 'Evaluation net P&L' }, { key: 'maxDrawdown', label: 'Evaluation drawdown' }]} defaultMetric="evalFitness" />{:else}<div class="warning"><CircleAlert size={15}/>No candidate topology was recorded for this run.</div>{/if}
		{:else}
			<div class="artifact-layout">
				<section class="artifact-card"><header><Braces size={15}/><div><h2>Run configuration</h2><p>Parameters saved for this training job.</p></div></header><pre>{json(payload?.configuration)}</pre></section>
				<section class="artifact-card"><header><FileText size={15}/><div><h2>Files and runtime</h2><p>Outputs generated by the trainer.</p></div></header><div class="artifact-list">{#each artifacts as artifact}<div><FileText size={13}/><code>{artifact}</code></div>{/each}{#if !artifacts.length}<p class="empty">Artifact index is not available for this run.</p>{/if}</div><pre>{json(payload?.trainingStack)}</pre></section>
				<details class="raw-details"><summary>Full result data</summary><pre>{json(payload)}</pre></details>
			</div>
		{/if}
	</div>
</section>

<style>
	.results-view{height:100%;min-height:0;display:flex;flex-direction:column;gap:9px;overflow:hidden;color:#30332b}
	.results-header{display:flex;align-items:center;justify-content:space-between;gap:12px;flex:0 0 auto;padding:1px 2px}
	.heading-line{display:flex;align-items:center;gap:10px;min-width:0}.back{width:31px;height:31px;display:grid;place-items:center;flex:0 0 auto;border:1px solid #e7e2d7;border-radius:9px;background:#fbfaf7;color:#68665a;cursor:pointer}.back:hover{background:#f0eee7}
	.eyebrow{display:flex;align-items:center;gap:5px;color:#a3864c;font-size:8px;font-weight:800;letter-spacing:.14em}
	h1{margin:3px 0 1px;overflow:hidden;color:#30332b;font:700 17px/1.15 Manrope,system-ui;text-overflow:ellipsis;white-space:nowrap}
	.results-header p{margin:0;color:#858174;font-size:9px}.results-header p span{margin:0 4px}
	.header-actions{display:flex;align-items:center;gap:8px;flex:0 0 auto}.complete,.leakage{display:flex;align-items:center;gap:5px;padding:5px 8px;border:1px solid #dfe7dd;border-radius:99px;background:#f4f8f1;color:#5f795e;font-size:9px;font-weight:700;white-space:nowrap}
	.run-picker{display:flex;align-items:center;gap:6px;color:#898477;font-size:9px}.run-picker select{max-width:220px;border:1px solid #e1ddd2;border-radius:7px;background:#fbfaf7;padding:6px;color:#555449;font:10px Manrope,system-ui}
	.result-tabs{display:flex;gap:5px;flex:0 0 auto;padding:4px;border:1px solid #e8e4db;border-radius:9px;background:#eeece5}
	.result-tabs button{display:flex;align-items:center;justify-content:center;gap:6px;min-height:29px;padding:5px 10px;border:1px solid transparent;border-radius:6px;background:transparent;color:#7a776b;font-size:9px;font-weight:650;cursor:pointer;transition:all .16s ease}
	.result-tabs button.active{border-color:#e7e2d7;background:#fffefa;color:#384136;box-shadow:0 1px 4px #383b3110}
	.result-content{display:flex;flex:1;flex-direction:column;gap:9px;min-height:0;overflow:auto;overscroll-behavior:contain;padding:1px 2px 4px;scrollbar-width:thin}
	.metric-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px}
	.metric-card{display:grid;gap:3px;min-width:0;padding:10px 11px;border:1px solid #e8e4db;border-radius:10px;background:#fbfaf7}.metric-card>span{color:#817d70;font-size:9px;font-weight:600}.metric-card strong{overflow:hidden;color:#4c5448;font:700 19px/1.1 Manrope,system-ui;letter-spacing:-.03em;text-overflow:ellipsis}.metric-card small{color:#979184;font-size:8px;line-height:1.35}.metric-card.featured{border-color:#dce6d8;background:#f7faf4}.metric-card.featured strong{color:#607c60}
	.info-strip,.warning{display:flex;align-items:center;gap:8px;padding:9px 11px;border:1px solid #e9e2d2;border-radius:9px;background:#fbf8ef;color:#786b4d;font-size:9px;line-height:1.45}.info-strip :global(svg),.warning :global(svg){flex:0 0 auto}.info-strip span{flex:1}.info-strip button{flex:0 0 auto;border:0;background:none;color:#6d865e;font-size:9px;font-weight:700;cursor:pointer}
	.protection-card{display:grid;gap:7px;min-width:0;padding:9px 11px;border:1px solid #e8e4db;border-radius:10px;background:#fbfaf7}.protection-card>header{display:flex;align-items:center;justify-content:space-between;gap:8px}.protection-card h2{margin:0;color:#48483f;font:700 11px Manrope,system-ui}.protection-card header p{margin:3px 0 0;color:#898477;font-size:8px}.protection-badge{padding:4px 7px;border:1px solid #dce6d8;border-radius:99px;background:#f7faf4;color:#607c60;font-size:8px;font-weight:700;white-space:nowrap}.protection-meta{margin:0;color:#898477;font-size:8px;line-height:1.4;overflow-wrap:anywhere}.protection-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:6px}.protection-grid article{display:grid;gap:3px;padding:7px 8px;border:1px solid #ece8df;border-radius:7px;background:#fffefa}.protection-grid span{color:#817d70;font-size:8px;overflow-wrap:anywhere}.protection-grid strong{color:#4c5448;font:700 14px Manrope,system-ui}.protection-grid small{color:#979184;font-size:7px}
	.protection-actions{display:flex;align-items:center;flex-wrap:wrap;gap:5px}.protection-actions>span{color:#817d70;font-size:8px;font-weight:700}.protection-actions b{padding:3px 6px;border:1px solid #ece8df;border-radius:99px;background:#fffefa;color:#69675d;font-size:7px;font-weight:650}
	.training-details{display:flex;flex-wrap:wrap;gap:6px}.training-details span{display:flex;align-items:center;gap:5px;padding:6px 8px;border:1px solid #e8e4db;border-radius:7px;background:#fbfaf7;color:#898477;font-size:8px}.training-details b{color:#57594e;font-weight:700}
	.coverage-details span:last-child{overflow-wrap:anywhere}
	.split-card,.artifact-card{min-width:0;padding:11px 12px;border:1px solid #e8e4db;border-radius:10px;background:#fbfaf7}.split-card>header,.artifact-card>header{display:flex;align-items:center;justify-content:space-between;gap:10px}.split-card h2,.artifact-card h2{margin:0;color:#48483f;font:700 12px Manrope,system-ui}.split-card header p,.artifact-card header p{margin:3px 0 0;color:#898477;font-size:9px}.leakage{font-size:8px}.leakage.passed{border-color:#dfe7dd;background:#f4f8f1;color:#5f795e}
	.baseline-card{display:grid;gap:7px;min-width:0;padding:9px 11px;border:1px solid #e8e4db;border-radius:10px;background:#fbfaf7}.baseline-card header h2{margin:0;color:#48483f;font:700 11px Manrope,system-ui}.baseline-card header p{margin:3px 0 0;color:#898477;font-size:8px;line-height:1.35}.baseline-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px}.baseline-row{display:flex;align-items:center;justify-content:space-between;gap:6px;min-width:0;padding:6px 8px;border:1px solid #ece8df;border-radius:7px;background:#fffefa}.baseline-row span{overflow:hidden;color:#817d70;font-size:8px;text-overflow:ellipsis;white-space:nowrap}.baseline-row strong{flex:0 0 auto;color:#55564c;font:700 11px Manrope,system-ui}.baseline-row.model{border-color:#dce6d8;background:#f7faf4}.baseline-row.model strong{color:#607c60}.action-mix{display:flex;align-items:center;flex-wrap:wrap;gap:5px}.action-mix>span{margin-right:2px;color:#817d70;font-size:8px;font-weight:700}.action-mix b{padding:3px 6px;border:1px solid #ece8df;border-radius:99px;background:#fffefa;color:#69675d;font-size:7px;font-weight:650}
	.split-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin-top:9px}.split-grid article{display:grid;gap:4px;padding:9px;border:1px solid #ece8df;border-radius:8px;background:#fffefa}.split-name{color:#817d70;font-size:9px;font-weight:700;text-transform:capitalize}.split-grid strong{color:#4c5448;font:700 17px Manrope,system-ui}.split-grid small{color:#8b8577;font-size:8px}.split-grid article>div{display:flex;justify-content:space-between;gap:6px;padding-top:5px;border-top:1px solid #efede6;color:#777164;font-size:8px}.split-grid .pnl{display:flex;justify-content:space-between;gap:5px}.split-grid .pnl b{color:#54564b}
	.source-line{display:flex;align-items:center;gap:7px;min-width:0;margin-top:auto;padding:6px 3px;color:#898477;font-size:8px}.source-line code{overflow:hidden;color:#777164;text-overflow:ellipsis;white-space:nowrap}
	.artifact-layout{display:grid;grid-template-columns:1fr 1fr;gap:9px}.artifact-card>header{justify-content:flex-start;color:#9b8b63}.artifact-card pre,.raw-details pre{max-height:260px;overflow:auto;margin:9px 0 0;padding:9px;border:1px solid #efede6;border-radius:7px;background:#fffefa;color:#625f54;font:9px/1.5 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere}.artifact-list{display:grid;gap:5px;margin-top:10px}.artifact-list>div{display:flex;align-items:center;gap:6px;min-width:0;color:#9b8b63}.artifact-list code{overflow:hidden;color:#6d6a5f;font:9px ui-monospace,monospace;text-overflow:ellipsis;white-space:nowrap}.raw-details{grid-column:1/-1;padding:9px 11px;border:1px solid #e8e4db;border-radius:9px;background:#fbfaf7}.raw-details summary{color:#777164;font-size:9px;cursor:pointer}.empty{display:grid;min-height:70px;place-items:center;color:#898477;font-size:9px}
	@media(max-width:760px){.results-header{align-items:flex-start}.header-actions{align-items:flex-end;flex-direction:column}.run-picker{max-width:42vw}.run-picker select{max-width:36vw}.metric-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.baseline-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.source-line{margin-top:0}}
	@media(max-width:520px){.results-view{gap:7px}.results-header{flex-direction:column;gap:6px}.heading-line{width:100%}.heading-line>div{min-width:0}.results-header p{max-width:68vw;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.header-actions{align-self:stretch;align-items:center;flex-direction:row;justify-content:flex-end;gap:7px}.run-picker{flex:1;min-width:0;max-width:none}.run-picker select{flex:1;min-width:0;max-width:none}.complete{font-size:8px}.result-tabs{display:grid;grid-template-columns:repeat(auto-fit,minmax(90px,1fr))}.result-tabs button{padding:5px 6px}.metric-card{padding:9px}.metric-card strong{font-size:17px}.split-card>header{align-items:flex-start;flex-direction:column}.split-grid{grid-template-columns:1fr}.baseline-grid{grid-template-columns:1fr 1fr}.baseline-row{padding:6px}.artifact-layout{grid-template-columns:1fr}.raw-details{grid-column:auto}.info-strip{align-items:flex-start;flex-wrap:wrap}.info-strip button{margin-left:22px}}
</style>
