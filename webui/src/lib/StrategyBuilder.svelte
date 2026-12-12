<script lang="ts">
	import { onMount } from 'svelte';
	import StrategySweepEditor from '$lib/StrategySweepEditor.svelte';
	export let view: 'new' | 'load' = 'new';
	type FeeSchedule = { name: string; currency: string; commissionPerContract: number; exchangePerContract: number; clearingPerContract: number; regulatoryPerContract: number; miscPerContract: number };
	type Sweep = { id: string; name: string; sweepId: string; datasetViewId?: string; nativeStrategy?: string; feeSchedule?: FeeSchedule };
	type ScriptSweepParameter = { name: string; kind: 'Lua' | 'Int' | 'Float'; inputId?: number; defaultValue: string; start: string; end: string; step: string; enabled: boolean };
	export let sweeps: Sweep[] = [];
	export let onNativeCreated: (sweep: Sweep) => void = () => {};
	export let onNativeSelected: (sweep: Sweep) => void = () => {};
	export let onScriptSelected: (script: ScriptStrategy) => void = () => {};
	type ScriptStrategy = { id: string; name: string; mode: 'lua' | 'pine'; source: string; filename: string; contextSweepId: string; updatedAt: string; sweepParameters?: ScriptSweepParameter[] };
	type PineInput = { id: number; kind: string; title: string; defaultValue?: number; min?: number; max?: number; step?: number };
	const storageKey = 'midas.strategy-scripts.v1';
	const defaultLua = `function on_bar(ctx, bar)\n  local threshold = ctx.params.threshold or 0\n  if bar.close > bar.open + threshold then return "buy" end\n  if bar.close < bar.open - threshold then return "sell" end\n  return "hold"\nend`;
	const defaultPine = `//@version=6\nstrategy("New strategy", overlay=true)\nfastLength = input.int(9, "Fast length", minval=8, maxval=10, step=1)\nslowLength = input.int(21, "Slow length", minval=20, maxval=22, step=1)\nfast = ta.ema(close, fastLength)\nslow = ta.ema(close, slowLength)\nif ta.crossover(fast, slow)\n    strategy.entry("long", strategy.long)\nif ta.crossunder(fast, slow)\n    strategy.close("long")`;
	let mode: 'native' | 'lua' | 'pine' = 'native';
	let name = '';
	let source = defaultLua;
	let filename = '';
	let contextSweepId = '';
	let scripts: ScriptStrategy[] = [];
	let search = '';
	let contextSearch = '';
	let error = '';
	let notice = '';
	let maxSourceBytes = 12_288;
	let sourceBytes = 0;
	let matches: typeof sweeps = [];
	let contextMatches: typeof sweeps = [];
	let visibleContextSweeps: typeof sweeps = [];
	let selectedContextSweep: (typeof sweeps)[number] | undefined;
	let scriptMatches: ScriptStrategy[] = [];
	let activeModeLabel = 'Lua';
	let sweepParameters: ScriptSweepParameter[] = [];
	let pineInspectedSource = '';
	let pineInputBusy = false;
	$: maxSourceBytes = mode === 'lua' ? 12_288 : 256 * 1024;
	$: sourceBytes = new TextEncoder().encode(source).length;
	$: matches = sweeps.filter((sweep) => `${sweep.name} ${sweep.sweepId}`.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase())).slice(0, 100);
	$: contextMatches = sweeps.filter((sweep) => `${sweep.name} ${sweep.sweepId} ${sweep.feeSchedule?.name ?? ''}`.toLocaleLowerCase().includes(contextSearch.trim().toLocaleLowerCase()));
	$: visibleContextSweeps = contextMatches.slice(0, 100);
	$: selectedContextSweep = sweeps.find((sweep) => sweep.id === contextSweepId);
	$: if (selectedContextSweep && !visibleContextSweeps.some((sweep) => sweep.id === selectedContextSweep?.id)) visibleContextSweeps = [selectedContextSweep, ...visibleContextSweeps];
	$: scriptMatches = scripts.filter((script) => `${script.name} ${script.filename} ${script.mode}`.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase()));
	$: activeModeLabel = mode === 'lua' ? 'Lua' : 'Pine Script · WebAssembly';
	$: activeSweepParameters = sweepParameters.filter((parameter) => parameter.enabled);
	$: sweepCombinationCount = activeSweepParameters.reduce((count, parameter) => count * (parameterValues(parameter)?.length ?? 0), 1);
	$: sweepValidationError = getSweepError(activeSweepParameters, sweepCombinationCount);
	$: if (!contextSweepId && sweeps.length) contextSweepId = mode === 'pine' ? firstFeePresetId() : sweeps[0].id;
	const feePerSide = (sweep: Sweep) => {
		const schedule = sweep.feeSchedule;
		return schedule ? schedule.commissionPerContract + schedule.exchangePerContract + schedule.clearingPerContract + schedule.regulatoryPerContract + schedule.miscPerContract : 0;
	};
	const feeLabel = (sweep: Sweep) => {
		const schedule = sweep.feeSchedule;
		if (!schedule) return 'No fee schedule';
		const amount = new Intl.NumberFormat(undefined, { style: 'currency', currency: schedule.currency, maximumFractionDigits: 4 }).format(feePerSide(sweep));
		return `${schedule.name} · ${amount}/contract/side`;
	};
	const firstFeePresetId = () => sweeps.find((sweep) => sweep.feeSchedule && feePerSide(sweep) > 0)?.id ?? sweeps.find((sweep) => sweep.feeSchedule)?.id ?? sweeps[0]?.id ?? '';

	onMount(() => {
		contextSweepId = mode === 'pine' ? firstFeePresetId() : sweeps[0]?.id ?? '';
		try {
			const saved = JSON.parse(localStorage.getItem(storageKey) ?? '[]');
			if (Array.isArray(saved)) scripts = saved.filter(isScriptStrategy).slice(0, 200);
		} catch { scripts = []; }
	});

	function isScriptStrategy(value: unknown): value is ScriptStrategy {
		if (!value || typeof value !== 'object') return false;
		const script = value as Partial<ScriptStrategy>;
		return typeof script.id === 'string' && typeof script.name === 'string' && (script.mode === 'lua' || script.mode === 'pine') && typeof script.source === 'string' && typeof script.filename === 'string' && typeof script.contextSweepId === 'string' && typeof script.updatedAt === 'string';
	}

	function parameterValues(parameter: ScriptSweepParameter): number[] | undefined {
		const start = Number(parameter.start), end = Number(parameter.end), step = Math.abs(Number(parameter.step));
		if (![start, end, step].every(Number.isFinite) || step <= 0) return undefined;
		if (parameter.kind === 'Int' && (![start, end, step].every(Number.isInteger))) return undefined;
		const direction = end >= start ? 1 : -1;
		const values: number[] = [];
		for (let value = start, index = 0; index < 17; value = start + direction * step * ++index) {
			if (direction > 0 ? value > end + step * 1e-9 : value < end - step * 1e-9) break;
			values.push(parameter.kind === 'Int' ? Math.round(value) : Number(value.toPrecision(12)));
		}
		return values.length ? values : undefined;
	}

	function getSweepError(parameters: ScriptSweepParameter[], combinationCount: number) {
		if (!parameters.some((parameter) => (parameterValues(parameter)?.length ?? 0) > 1)) return 'Add at least one input with multiple values.';
		if (parameters.some((parameter) => !parameterValues(parameter) || parameterValues(parameter)!.length > 16)) return 'Each input range must produce 1 to 16 valid values.';
		if (combinationCount > 32) return 'Sweep ranges are limited to 32 combinations.';
		return '';
	}

	function syncLuaSweepParameters() {
		const names = [...new Set([...source.matchAll(/\bctx\s*\.\s*params\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)/g)].map((match) => match[1]))];
		const previous = new Map(sweepParameters.filter((parameter) => parameter.kind === 'Lua').map((parameter) => [parameter.name, parameter]));
		sweepParameters = names.map((name) => previous.get(name) ?? { name, kind: 'Lua', defaultValue: '0', start: '0', end: '0', step: '1', enabled: true });
	}

	async function scanPineInputs() {
		pineInputBusy = true; error = ''; notice = '';
		let worker: Worker | undefined;
		try {
			worker = new Worker('/pinewasm/strategy-worker.js', { type: 'module' });
			const response = await new Promise<any>((resolve, reject) => {
				const timeout = window.setTimeout(() => { worker?.terminate(); reject(new Error('Pine input scan exceeded the 30 second worker limit.')); }, 30000);
				worker!.onmessage = (event) => { window.clearTimeout(timeout); resolve(event.data); };
				worker!.onerror = (event) => { window.clearTimeout(timeout); reject(new Error(event.message || 'PineWASM worker failed to load.')); };
				worker!.postMessage({ operation: 'inspect', source });
			});
			if (!response?.ok) throw new Error(response?.error || 'Pine input scan failed.');
			const inputs = (response.inputs as PineInput[]).filter((input) => input.kind === 'Int' || input.kind === 'Float');
			const old = new Map(sweepParameters.filter((parameter) => parameter.inputId !== undefined).map((parameter) => [parameter.inputId, parameter]));
			sweepParameters = inputs.map((input) => {
				const saved = old.get(input.id);
				if (saved && saved.kind === input.kind) return { ...saved, name: input.title };
				const base = input.defaultValue ?? 0;
				return { name: input.title, kind: input.kind as 'Int' | 'Float', inputId: input.id, defaultValue: String(base), start: String(input.min ?? base), end: String(input.max ?? base), step: String(input.step ?? (input.kind === 'Int' ? 1 : 0.1)), enabled: true };
			});
			pineInspectedSource = source;
			notice = `${inputs.length} numeric Pine input${inputs.length === 1 ? '' : 's'} available for sweeps.`;
		} catch (e) { error = e instanceof Error ? e.message : 'Unable to scan Pine inputs.'; }
		finally { worker?.terminate(); pineInputBusy = false; }
	}

	function changeMode(next: 'native' | 'lua' | 'pine') {
		mode = next; error = ''; notice = ''; filename = '';
		sweepParameters = []; pineInspectedSource = '';
		if (next === 'lua') { source = defaultLua; syncLuaSweepParameters(); }
		if (next === 'pine') {
			source = defaultPine;
			pineInspectedSource = '';
			const selected = sweeps.find((sweep) => sweep.id === contextSweepId);
			if (!selected?.feeSchedule || feePerSide(selected) === 0) contextSweepId = firstFeePresetId();
		}
	}

	async function upload(event: Event) {
		error = ''; notice = '';
		const file = (event.currentTarget as HTMLInputElement).files?.[0];
		if (!file) return;
		const expected = mode === 'lua' ? /\.lua$/i : /\.pine$/i;
		if (!expected.test(file.name)) { error = `Choose a ${mode === 'lua' ? '.lua' : '.pine'} file.`; return; }
		if (file.size > maxSourceBytes) { error = 'Script file exceeds the 256 KiB editor limit.'; return; }
		try { source = await file.text(); filename = file.name; name = file.name.replace(/\.(lua|pine)$/i, ''); if (mode === 'lua') syncLuaSweepParameters(); else { sweepParameters = []; pineInspectedSource = ''; } notice = `${file.name} loaded into the editor.`; }
		catch { error = 'Unable to read this script file.'; }
	}

	function saveScript() {
		error = ''; notice = '';
		if (!name.trim()) { error = 'Give this strategy a name before saving.'; return; }
		if (!source.trim()) { error = 'Add strategy source before saving.'; return; }
		if (sourceBytes > maxSourceBytes) { error = 'Script exceeds the 256 KiB editor limit.'; return; }
		if (!contextSweepId) { error = mode === 'lua' ? 'Load a Native replay preset first so Lua can use its dataset and replay settings.' : 'Choose a fee schedule preset for this Pine strategy.'; return; }
		if (mode === 'pine' && sweepParameters.length && pineInspectedSource !== source) { error = 'Scan Pine inputs again after editing the source.'; return; }
		if (activeSweepParameters.length && sweepValidationError) { error = sweepValidationError; return; }
		const id = globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
		const scriptMode = mode === 'lua' ? 'lua' : 'pine';
		const item: ScriptStrategy = { id, name: name.trim(), mode: scriptMode, source, filename: filename || `${name.trim()}.${scriptMode === 'lua' ? 'lua' : 'pine'}`, contextSweepId, updatedAt: new Date().toISOString(), sweepParameters: scriptMode === 'pine' && pineInspectedSource !== source ? [] : sweepParameters };
		scripts = [item, ...scripts.filter((script) => script.name.toLocaleLowerCase() !== item.name.toLocaleLowerCase())].slice(0, 200);
		try { localStorage.setItem(storageKey, JSON.stringify(scripts)); }
		catch { error = 'Browser storage is full; remove an old saved strategy and retry.'; return; }
		notice = `${item.name} saved in this browser.`;
		onScriptSelected(item);
	}

	function loadScript(script: ScriptStrategy) {
		error = ''; notice = `${script.name} selected.`;
		onScriptSelected(script);
	}

	function editScript(script: ScriptStrategy) {
		mode = script.mode; name = script.name; source = script.source; filename = script.filename; contextSweepId = script.contextSweepId; sweepParameters = script.sweepParameters ?? []; pineInspectedSource = script.mode === 'pine' && script.sweepParameters?.length ? script.source : '';
		view = 'new'; error = ''; notice = `${script.name} opened for editing.`;
	}

	function deleteScript(id: string) {
		scripts = scripts.filter((script) => script.id !== id);
		try { localStorage.setItem(storageKey, JSON.stringify(scripts)); } catch { /* The in-memory list remains usable. */ }
	}
</script>

<div class="builder">
	<nav class="builder-tabs" aria-label="Strategy builder view">
		<button class:active={view === 'new'} type="button" onclick={() => { view = 'new'; error = ''; notice = ''; }}>New strategy</button>
		<button class:active={view === 'load'} type="button" onclick={() => { view = 'load'; error = ''; notice = ''; }}>Load strategy</button>
	</nav>
	{#if view === 'new'}
		<div class="builder-pane">
		<div class="mode-select" aria-label="Strategy runtime">
			<button class:active={mode === 'native'} type="button" onclick={() => changeMode('native')}><strong>Native Rust</strong><small>Built-in strategies and parameter sweeps</small></button>
			<button class:active={mode === 'lua'} type="button" onclick={() => changeMode('lua')}><strong>Lua</strong><small>Write or upload a replay script</small></button>
			<button class:active={mode === 'pine'} type="button" onclick={() => changeMode('pine')}><strong>Pine · WASM</strong><small>Run Pine Script in the browser</small></button>
		</div>
		{#if mode === 'native'}
			<StrategySweepEditor {sweeps} onCreated={onNativeCreated}/>
		{:else}
			<section class="script-editor" aria-labelledby="script-editor-title">
				<div class="script-head"><div><span class="eyebrow">{mode === 'lua' ? 'ISOLATED NATIVE REPLAY' : 'LOCAL WEBASSEMBLY'}</span><h3 id="script-editor-title">Build with {activeModeLabel}</h3></div><small>{sourceBytes.toLocaleString()} / {maxSourceBytes.toLocaleString()} bytes</small></div>
			<p>{mode === 'lua' ? 'Lua replays use the selected native preset’s market data, fees, account settings, and first configured TP/SL values.' : 'PineWASM uses the chart bars loaded here. The selected fee preset is applied after the run, per contract per side.'}</p>
				<label for="script-name">Strategy name</label><input id="script-name" bind:value={name} maxlength="100" placeholder="My strategy" />
				<label for="script-context-search">{mode === 'lua' ? 'Find replay preset' : 'Find fee schedule preset'}</label><input id="script-context-search" type="search" bind:value={contextSearch} placeholder={mode === 'lua' ? 'Search replay preset name or ID' : 'Search fee preset name or ID'} />
				<small>{mode === 'lua' ? `${contextMatches.length.toLocaleString()} replay presets` : `${contextMatches.length.toLocaleString()} fee presets`}{contextMatches.length > 100 ? ' · showing first 100; refine search' : ''}</small>
				<label for="script-context">{mode === 'lua' ? 'Replay preset' : 'Fee schedule preset'}</label><select id="script-context" bind:value={contextSweepId}><option value="">Select a {mode === 'lua' ? 'replay' : 'fee'} preset</option>{#each visibleContextSweeps as sweep (sweep.id)}<option value={sweep.id}>{mode === 'lua' ? `${sweep.name} · ${sweep.sweepId}` : `${feeLabel(sweep)} · ${sweep.name}`}</option>{/each}</select>
				<label class="upload" for="script-upload">{filename || `Upload ${mode === 'lua' ? '.lua' : '.pine'} or write below`}<input id="script-upload" type="file" accept={mode === 'lua' ? '.lua,text/plain' : '.pine,text/plain'} onchange={upload}/></label>
				<label for="script-source">{mode === 'lua' ? 'Lua source' : 'Pine Script source'}</label><textarea id="script-source" bind:value={source} oninput={() => { if (mode === 'lua') syncLuaSweepParameters(); else pineInspectedSource = ''; }} spellcheck="false" maxlength={maxSourceBytes}></textarea>
				<section class="script-sweep" aria-label="Script sweep inputs">
					<div class="sweep-head"><div><strong>Parameter sweep</strong><small>{mode === 'lua' ? 'Use ctx.params.name in Lua to read each selected value.' : 'Scan input.int and input.float declarations to set numeric ranges.'}</small></div>{#if mode === 'pine'}<button type="button" class="scan-button" onclick={scanPineInputs} disabled={pineInputBusy}>{pineInputBusy ? 'Scanning…' : 'Scan Pine inputs'}</button>{/if}</div>
					{#if mode === 'pine' && !pineInspectedSource}<small class="sweep-note">Scan the current script to load its numeric inputs.</small>{/if}
					{#if sweepParameters.length}
						<div class="sweep-rows">{#each sweepParameters as parameter (`${parameter.kind}:${parameter.inputId ?? parameter.name}`)}
							<div class="sweep-row"><label class="sweep-enable"><input type="checkbox" bind:checked={parameter.enabled}/><strong>{parameter.name}</strong></label><label>Default<input type="number" bind:value={parameter.defaultValue} step={parameter.kind === 'Int' ? '1' : 'any'} aria-label={`${parameter.name} default value`}/></label><label>Start<input type="number" bind:value={parameter.start} step={parameter.kind === 'Int' ? '1' : 'any'} aria-label={`${parameter.name} sweep start`}/></label><label>End<input type="number" bind:value={parameter.end} step={parameter.kind === 'Int' ? '1' : 'any'} aria-label={`${parameter.name} sweep end`}/></label><label>Step<input type="number" bind:value={parameter.step} min="0.00000001" step={parameter.kind === 'Int' ? '1' : 'any'} aria-label={`${parameter.name} sweep step`}/></label></div>
						{/each}</div>
						<small class="sweep-note">{activeSweepParameters.length ? `${sweepCombinationCount} combinations · max 32` : 'Select an input to include it.'}{sweepValidationError && activeSweepParameters.length ? ` · ${sweepValidationError}` : ''}</small>
					{:else if mode === 'lua'}<small class="sweep-note">No Lua parameters found. Reference values with <code>ctx.params.name</code> in the source.</small>{/if}
				</section>
				{#if mode === 'pine'}<small class="runtime-note">PineWASM uses the AGPL-3.0-only license. Build its browser runtime with <code>bun run build:pinewasm</code> before the first run.</small>{/if}
				<div class="script-actions"><button class="primary" type="button" onclick={saveScript} disabled={!name.trim() || !source.trim() || sourceBytes > maxSourceBytes || !contextSweepId}>Save and select</button></div>
			</section>
		{/if}
		</div>
	{:else}
		<div class="load-view">
			<label for="strategy-search">Search strategies</label><input id="strategy-search" type="search" bind:value={search} placeholder="Search saved strategies and replay specs" />
			<div class="load-results">
			{#if scriptMatches.length}
				<h3>Saved scripts</h3>
				<ul class="load-list">{#each scriptMatches as script (script.id)}<li><div class="load-item"><span><strong>{script.name}</strong><small>{script.mode === 'lua' ? 'Lua replay' : 'Pine · WebAssembly'} · {script.filename}</small></span><div class="script-row-actions"><button type="button" onclick={() => loadScript(script)}>Load</button><button type="button" onclick={() => editScript(script)}>Edit</button></div></div><button type="button" class="delete" aria-label={`Delete ${script.name}`} onclick={() => deleteScript(script.id)}>×</button></li>{/each}</ul>
			{/if}
			<h3>Native replay presets</h3>
			{#if matches.length}
				<ul class="load-list">{#each matches as sweep (sweep.id)}<li><button type="button" class="load-item" onclick={() => onNativeSelected(sweep)}><span><strong>{sweep.name}</strong><small>{sweep.nativeStrategy ?? 'Native Rust'} · {sweep.sweepId}</small></span><b>Load</b></button></li>{/each}</ul>
			{:else}<p class="empty">No replay presets match this search.</p>{/if}
			</div>
		</div>
	{/if}
	{#if error}<p class="message error" role="alert">{error}</p>{/if}
	{#if notice}<p class="message success" role="status">{notice}</p>{/if}
</div>

<style>
	.builder{display:flex;flex-direction:column;min-height:0;color:#5d5b52}.builder-tabs{flex:0 0 auto;display:flex;gap:5px;border-bottom:1px solid #e8e4da;padding:0 0 8px}.builder-tabs button{border:1px solid transparent;border-radius:6px;background:transparent;color:#878174;font:600 10px Manrope;padding:7px 10px;cursor:pointer}.builder-tabs button.active{background:#eeeee7;border-color:#dedfd3;color:#465b4b}.mode-select{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin:12px 0}.mode-select button{display:flex;flex-direction:column;align-items:flex-start;gap:4px;border:1px solid #e6e1d6;border-radius:8px;background:#fff;padding:10px;text-align:left;color:#625f55;cursor:pointer}.mode-select button.active{border-color:#a8b5a3;background:#f2f4ee;box-shadow:inset 0 0 0 1px #d7dfd2}.mode-select strong{font:700 10px Manrope}.mode-select small{font-size:9px;line-height:1.35;color:#928c7e}.script-editor{border:1px solid #e7e2d8;border-radius:10px;background:#fbfaf7;padding:13px;margin:12px 0}.script-head{display:flex;align-items:center;justify-content:space-between;gap:8px}.eyebrow{font-size:8px;letter-spacing:.12em;color:#9a895c}.script-head h3{font:700 14px Manrope;margin:4px 0 0;color:#48483f}.script-head small,.runtime-note{font-size:9px;color:#918c80}.script-editor p{font-size:10px;line-height:1.5;color:#868174;margin:10px 0}.script-editor>label:not(.upload){display:block;font-size:9px;font-weight:600;margin:9px 0 5px}.script-editor input:not([type=file]),.script-editor select,.load-view input{box-sizing:border-box;width:100%;border:1px solid #e3dfd5;border-radius:6px;background:#fff;padding:8px;color:#555146;font:10px Manrope}.upload{display:flex;align-items:center;min-height:30px;margin:9px 0 4px;padding:0 9px;border:1px dashed #d9d4c7;border-radius:6px;background:#fff;color:#817a6b;font-size:9px;cursor:pointer}.upload input{position:absolute;width:1px;height:1px;opacity:0}.script-editor textarea{box-sizing:border-box;width:100%;min-height:230px;resize:vertical;border:1px solid #e3dfd5;border-radius:7px;background:#fff;padding:10px;color:#42453f;font:11px/1.55 ui-monospace,SFMono-Regular,monospace;tab-size:2}.runtime-note{display:block;margin-top:7px;line-height:1.4}.runtime-note code{font-family:ui-monospace,monospace;color:#68765f}.script-actions{display:flex;justify-content:flex-end;margin-top:9px}.script-actions button{border:1px solid #dce4d8;border-radius:6px;background:#e9ede7;color:#54705c;font:600 10px Manrope;padding:7px 10px;cursor:pointer}.script-actions button:disabled{opacity:.5;cursor:not-allowed}.builder-pane{flex:1 1 auto;min-height:0;overflow-y:auto;overscroll-behavior:contain;padding-right:2px}.load-view{display:flex;flex-direction:column;flex:1 1 auto;min-height:0;padding:12px 0 0}.load-results{flex:1 1 auto;min-height:0;margin-top:8px;overflow-y:auto;overscroll-behavior:contain;padding-right:2px}.load-results h3:first-child{margin-top:0}.load-view>label{display:block;margin:0 0 5px;font-size:9px;font-weight:600}.load-view h3{margin:14px 0 5px;font:700 10px Manrope;color:#6c685c}.load-list{list-style:none;margin:0;padding:0;border:1px solid #e8e4da;border-radius:7px;background:#fff;overflow:hidden}.load-list li{display:flex;align-items:stretch;border-top:1px solid #eeeae1}.load-list li:first-child{border-top:0}.load-item{display:flex;flex:1;min-width:0;align-items:center;justify-content:space-between;gap:10px;border:0;background:transparent;text-align:left;padding:9px;color:#5f5d53}.load-item span{display:flex;min-width:0;flex-direction:column;gap:3px}.load-item strong{overflow:hidden;font:600 10px Manrope;text-overflow:ellipsis;white-space:nowrap}.load-item small{overflow:hidden;color:#948d7d;font-size:9px;text-overflow:ellipsis;white-space:nowrap}.script-row-actions{display:flex;align-items:center;gap:4px}.script-row-actions button{border:1px solid #e6e1d6;border-radius:5px;background:#faf9f5;color:#637b65;font-size:9px;padding:4px 7px;cursor:pointer}.delete{width:31px;border:0;border-left:1px solid #eeeae1;background:#fff;color:#a08d86;font-size:18px;cursor:pointer}.empty{font-size:10px;color:#8d877a}.message{flex:0 0 auto;margin:9px 0 0;font-size:10px}.message.error{color:#a74f42}.message.success{color:#54705c}
	.script-sweep{margin-top:11px;padding:10px;border:1px solid #e7e2d8;border-radius:8px;background:#fff}.sweep-head{display:flex;align-items:center;justify-content:space-between;gap:8px}.sweep-head>div{display:flex;min-width:0;flex-direction:column;gap:3px}.sweep-head strong{font:700 10px Manrope;color:#53554c}.sweep-head small,.sweep-note{font-size:9px;line-height:1.35;color:#918c80}.scan-button{flex:0 0 auto;border:1px solid #e1dccf;border-radius:5px;background:#f8f7f2;color:#637b65;font-size:9px;padding:6px 8px;cursor:pointer}.scan-button:disabled{opacity:.6;cursor:wait}.sweep-rows{display:grid;gap:6px;margin-top:8px}.sweep-row{display:grid;grid-template-columns:minmax(95px,1.5fr) repeat(4,minmax(55px,1fr));align-items:end;gap:6px}.sweep-row>label{display:grid;gap:3px;color:#918c80;font-size:8px}.sweep-row input{box-sizing:border-box;min-width:0;width:100%;height:27px;padding:4px 6px;border:1px solid #e3dfd5;border-radius:5px;background:#fff;color:#555146;font:9px Manrope}.sweep-row .sweep-enable{display:flex;align-items:center;gap:5px;min-height:27px;color:#5d6258}.sweep-enable input{width:12px;height:12px;accent-color:#71816d}.sweep-enable strong{overflow:hidden;font-size:9px;text-overflow:ellipsis;white-space:nowrap}.sweep-note{display:block;margin-top:6px}.sweep-note code{font-family:ui-monospace,monospace;color:#68765f}
</style>
