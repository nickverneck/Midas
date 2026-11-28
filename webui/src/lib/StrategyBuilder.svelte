<script lang="ts">
	import { onMount } from 'svelte';
	import StrategySweepEditor from '$lib/StrategySweepEditor.svelte';
	export let view: 'new' | 'load' = 'new';
	type FeeSchedule = { name: string; currency: string; commissionPerContract: number; exchangePerContract: number; clearingPerContract: number; regulatoryPerContract: number; miscPerContract: number };
	type Sweep = { id: string; name: string; sweepId: string; datasetViewId?: string; nativeStrategy?: string; feeSchedule?: FeeSchedule };
	export let sweeps: Sweep[] = [];
	export let onNativeCreated: (sweep: Sweep) => void = () => {};
	export let onNativeSelected: (sweep: Sweep) => void = () => {};
	export let onScriptSelected: (script: ScriptStrategy) => void = () => {};
	type ScriptStrategy = { id: string; name: string; mode: 'lua' | 'pine'; source: string; filename: string; contextSweepId: string; updatedAt: string };
	const storageKey = 'midas.strategy-scripts.v1';
	const defaultLua = `function on_bar(ctx, bar)\n  return "hold"\nend`;
	const defaultPine = `//@version=6\nstrategy("New strategy")\nfast = ta.ema(close, 9)\nslow = ta.ema(close, 21)\nif ta.crossover(fast, slow)\n    strategy.entry("long", strategy.long)\nif ta.crossunder(fast, slow)\n    strategy.close("long")`;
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
	$: maxSourceBytes = mode === 'lua' ? 12_288 : 256 * 1024;
	$: sourceBytes = new TextEncoder().encode(source).length;
	$: matches = sweeps.filter((sweep) => `${sweep.name} ${sweep.sweepId}`.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase())).slice(0, 100);
	$: contextMatches = sweeps.filter((sweep) => `${sweep.name} ${sweep.sweepId} ${sweep.feeSchedule?.name ?? ''}`.toLocaleLowerCase().includes(contextSearch.trim().toLocaleLowerCase()));
	$: visibleContextSweeps = contextMatches.slice(0, 100);
	$: selectedContextSweep = sweeps.find((sweep) => sweep.id === contextSweepId);
	$: if (selectedContextSweep && !visibleContextSweeps.some((sweep) => sweep.id === selectedContextSweep?.id)) visibleContextSweeps = [selectedContextSweep, ...visibleContextSweeps];
	$: scriptMatches = scripts.filter((script) => `${script.name} ${script.filename} ${script.mode}`.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase()));
	$: activeModeLabel = mode === 'lua' ? 'Lua' : 'Pine Script · WebAssembly';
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

	function changeMode(next: 'native' | 'lua' | 'pine') {
		mode = next; error = ''; notice = ''; filename = '';
		if (next === 'lua') source = defaultLua;
		if (next === 'pine') {
			source = defaultPine;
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
		try { source = await file.text(); filename = file.name; name = file.name.replace(/\.(lua|pine)$/i, ''); notice = `${file.name} loaded into the editor.`; }
		catch { error = 'Unable to read this script file.'; }
	}

	function saveScript() {
		error = ''; notice = '';
		if (!name.trim()) { error = 'Give this strategy a name before saving.'; return; }
		if (!source.trim()) { error = 'Add strategy source before saving.'; return; }
		if (sourceBytes > maxSourceBytes) { error = 'Script exceeds the 256 KiB editor limit.'; return; }
		if (!contextSweepId) { error = mode === 'lua' ? 'Load a Native replay preset first so Lua can use its dataset and replay settings.' : 'Choose a fee schedule preset for this Pine strategy.'; return; }
		const id = globalThis.crypto?.randomUUID?.() ?? `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
		const scriptMode = mode === 'lua' ? 'lua' : 'pine';
		const item: ScriptStrategy = { id, name: name.trim(), mode: scriptMode, source, filename: filename || `${name.trim()}.${scriptMode === 'lua' ? 'lua' : 'pine'}`, contextSweepId, updatedAt: new Date().toISOString() };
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
		mode = script.mode; name = script.name; source = script.source; filename = script.filename; contextSweepId = script.contextSweepId;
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
				<label for="script-source">{mode === 'lua' ? 'Lua source' : 'Pine Script source'}</label><textarea id="script-source" bind:value={source} spellcheck="false" maxlength={maxSourceBytes}></textarea>
				{#if mode === 'pine'}<small class="runtime-note">PineWASM uses the AGPL-3.0-only license. Build its browser runtime with <code>bun run build:pinewasm</code> before the first run.</small>{/if}
				<div class="script-actions"><button class="primary" type="button" onclick={saveScript} disabled={!name.trim() || !source.trim() || sourceBytes > maxSourceBytes || !contextSweepId}>Save and select</button></div>
			</section>
		{/if}
	{:else}
		<div class="load-view">
			<label for="strategy-search">Search strategies</label><input id="strategy-search" type="search" bind:value={search} placeholder="Search saved strategies and replay specs" />
			{#if scriptMatches.length}
				<h3>Saved scripts</h3>
				<ul class="load-list">{#each scriptMatches as script (script.id)}<li><div class="load-item"><span><strong>{script.name}</strong><small>{script.mode === 'lua' ? 'Lua replay' : 'Pine · WebAssembly'} · {script.filename}</small></span><div class="script-row-actions"><button type="button" onclick={() => loadScript(script)}>Load</button><button type="button" onclick={() => editScript(script)}>Edit</button></div></div><button type="button" class="delete" aria-label={`Delete ${script.name}`} onclick={() => deleteScript(script.id)}>×</button></li>{/each}</ul>
			{/if}
			<h3>Native replay presets</h3>
			{#if matches.length}
				<ul class="load-list">{#each matches as sweep (sweep.id)}<li><button type="button" class="load-item" onclick={() => onNativeSelected(sweep)}><span><strong>{sweep.name}</strong><small>{sweep.nativeStrategy ?? 'Native Rust'} · {sweep.sweepId}</small></span><b>Load</b></button></li>{/each}</ul>
			{:else}<p class="empty">No replay presets match this search.</p>{/if}
		</div>
	{/if}
	{#if error}<p class="message error" role="alert">{error}</p>{/if}
	{#if notice}<p class="message success" role="status">{notice}</p>{/if}
</div>

<style>
	.builder{color:#5d5b52}.builder-tabs{display:flex;gap:5px;border-bottom:1px solid #e8e4da;padding:0 0 8px}.builder-tabs button{border:1px solid transparent;border-radius:6px;background:transparent;color:#878174;font:600 10px Manrope;padding:7px 10px;cursor:pointer}.builder-tabs button.active{background:#eeeee7;border-color:#dedfd3;color:#465b4b}.mode-select{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin:12px 0}.mode-select button{display:flex;flex-direction:column;align-items:flex-start;gap:4px;border:1px solid #e6e1d6;border-radius:8px;background:#fff;padding:10px;text-align:left;color:#625f55;cursor:pointer}.mode-select button.active{border-color:#a8b5a3;background:#f2f4ee;box-shadow:inset 0 0 0 1px #d7dfd2}.mode-select strong{font:700 10px Manrope}.mode-select small{font-size:9px;line-height:1.35;color:#928c7e}.script-editor{border:1px solid #e7e2d8;border-radius:10px;background:#fbfaf7;padding:13px;margin:12px 0}.script-head{display:flex;align-items:center;justify-content:space-between;gap:8px}.eyebrow{font-size:8px;letter-spacing:.12em;color:#9a895c}.script-head h3{font:700 14px Manrope;margin:4px 0 0;color:#48483f}.script-head small,.runtime-note{font-size:9px;color:#918c80}.script-editor p{font-size:10px;line-height:1.5;color:#868174;margin:10px 0}.script-editor>label:not(.upload){display:block;font-size:9px;font-weight:600;margin:9px 0 5px}.script-editor input:not([type=file]),.script-editor select,.load-view input{box-sizing:border-box;width:100%;border:1px solid #e3dfd5;border-radius:6px;background:#fff;padding:8px;color:#555146;font:10px Manrope}.upload{display:flex;align-items:center;min-height:30px;margin:9px 0 4px;padding:0 9px;border:1px dashed #d9d4c7;border-radius:6px;background:#fff;color:#817a6b;font-size:9px;cursor:pointer}.upload input{position:absolute;width:1px;height:1px;opacity:0}.script-editor textarea{box-sizing:border-box;width:100%;min-height:230px;resize:vertical;border:1px solid #e3dfd5;border-radius:7px;background:#fff;padding:10px;color:#42453f;font:11px/1.55 ui-monospace,SFMono-Regular,monospace;tab-size:2}.runtime-note{display:block;margin-top:7px;line-height:1.4}.runtime-note code{font-family:ui-monospace,monospace;color:#68765f}.script-actions{display:flex;justify-content:flex-end;margin-top:9px}.script-actions button{border:1px solid #dce4d8;border-radius:6px;background:#e9ede7;color:#54705c;font:600 10px Manrope;padding:7px 10px;cursor:pointer}.script-actions button:disabled{opacity:.5;cursor:not-allowed}.load-view{padding:12px 0}.load-view>label{display:block;margin:0 0 5px;font-size:9px;font-weight:600}.load-view h3{margin:14px 0 5px;font:700 10px Manrope;color:#6c685c}.load-list{list-style:none;margin:0;padding:0;border:1px solid #e8e4da;border-radius:7px;background:#fff;overflow:hidden}.load-list li{display:flex;align-items:stretch;border-top:1px solid #eeeae1}.load-list li:first-child{border-top:0}.load-item{display:flex;flex:1;min-width:0;align-items:center;justify-content:space-between;gap:10px;border:0;background:transparent;text-align:left;padding:9px;color:#5f5d53}.load-item span{display:flex;min-width:0;flex-direction:column;gap:3px}.load-item strong{overflow:hidden;font:600 10px Manrope;text-overflow:ellipsis;white-space:nowrap}.load-item small{overflow:hidden;color:#948d7d;font-size:9px;text-overflow:ellipsis;white-space:nowrap}.script-row-actions{display:flex;align-items:center;gap:4px}.script-row-actions button{border:1px solid #e6e1d6;border-radius:5px;background:#faf9f5;color:#637b65;font-size:9px;padding:4px 7px;cursor:pointer}.delete{width:31px;border:0;border-left:1px solid #eeeae1;background:#fff;color:#a08d86;font-size:18px;cursor:pointer}.empty{font-size:10px;color:#8d877a}.message{margin:9px 0 0;font-size:10px}.message.error{color:#a74f42}.message.success{color:#54705c}
</style>
