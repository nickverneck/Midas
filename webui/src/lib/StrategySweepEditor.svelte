<script lang="ts">
	export let sweeps: Array<{ id: string; name: string; sweepId: string; nativeStrategy?: string }> = [];
	export let onCreated: (sweep: { id: string; name: string; sweepId: string; datasetViewId?: string; nativeStrategy?: string }) => void = () => {};
	const nativeStrategies = [
		{ id: 'HmaAngle', label: 'HMA Angle' },
		{ id: 'EmaCross', label: 'EMA Crossover' },
		{ id: 'HmaCross', label: 'HMA Crossover' },
		{ id: 'HeikinAshiColor', label: 'Heikin-Ashi Color' },
		{ id: 'VolumeAdaptiveHmaCross', label: 'Volume-Adaptive HMA' },
		{ id: 'VolumeAdaptiveEmaCross', label: 'Volume-Adaptive EMA' },
		{ id: 'Adx', label: 'ADX Trend Regime' }
	];
	const nativeParameterPrefix: Record<string, string> = { HmaAngle: 'native_hma.', EmaCross: 'native_ema.', HmaCross: 'native_hma_cross.', HeikinAshiColor: '', VolumeAdaptiveHmaCross: 'native_volume_hma_cross.', VolumeAdaptiveEmaCross: 'native_volume_ema_cross.', Adx: 'native_adx.' };
	const commonParameters = [{ path: 'order_qty', label: 'Order quantity' }];
	const nativeParameterOptions: Record<string, Array<{ path: string; label: string }>> = {
		HmaAngle: [{ path: 'native_hma.hma_length', label: 'HMA length' }, { path: 'native_hma.angle_lookback', label: 'Angle lookback' }, { path: 'native_hma.min_angle', label: 'Minimum angle' }, { path: 'native_hma.take_profit_ticks', label: 'Take profit ticks' }, { path: 'native_hma.stop_loss_ticks', label: 'Stop loss ticks' }, ...commonParameters],
		EmaCross: [{ path: 'native_ema.fast_length', label: 'Fast EMA length' }, { path: 'native_ema.slow_length', label: 'Slow EMA length' }, { path: 'native_ema.take_profit_ticks', label: 'Take profit ticks' }, { path: 'native_ema.stop_loss_ticks', label: 'Stop loss ticks' }, ...commonParameters],
		HmaCross: [{ path: 'native_hma_cross.fast_length', label: 'Fast HMA length' }, { path: 'native_hma_cross.slow_length', label: 'Slow HMA length' }, { path: 'native_hma_cross.take_profit_ticks', label: 'Take profit ticks' }, { path: 'native_hma_cross.stop_loss_ticks', label: 'Stop loss ticks' }, ...commonParameters],
		HeikinAshiColor: [...commonParameters],
		VolumeAdaptiveHmaCross: [{ path: 'native_volume_hma_cross.fast_length', label: 'Fast HMA length' }, { path: 'native_volume_hma_cross.slow_length', label: 'Slow HMA length' }, { path: 'native_volume_hma_cross.volume_regime.lookback_bars', label: 'Volume lookback' }, { path: 'native_volume_hma_cross.volume_regime.invert_below_relative_volume', label: 'Relative volume threshold' }, ...commonParameters],
		VolumeAdaptiveEmaCross: [{ path: 'native_volume_ema_cross.fast_length', label: 'Fast EMA length' }, { path: 'native_volume_ema_cross.slow_length', label: 'Slow EMA length' }, { path: 'native_volume_ema_cross.volume_regime.lookback_bars', label: 'Volume lookback' }, { path: 'native_volume_ema_cross.volume_regime.invert_below_relative_volume', label: 'Relative volume threshold' }, ...commonParameters],
		Adx: [{ path: 'native_adx.adx_length', label: 'ADX length' }, { path: 'native_adx.adx_entry_threshold', label: 'ADX entry threshold' }, { path: 'native_adx.adx_exit_threshold', label: 'ADX exit threshold' }, { path: 'native_adx.di_imbalance_threshold', label: 'DI imbalance threshold' }, { path: 'native_adx.breakout_lookback', label: 'Breakout lookback' }, ...commonParameters]
	};
	let sourceSweepId = '';
	let nativeStrategy = 'EmaCross';
	let strategyTouched = false;
	let sweepEnabled = false;
	let search = '';
	let name = '';
	let path = '';
	let singleValueText = '21';
	let rangeStartText = '8';
	let rangeEndText = '21';
	let rangeStepText = '1';
	let parameters: Array<{ path: string; values: Array<string | number | boolean> }> = [];
	let busy = false;
	let error = '';
	let created = '';
	let source: (typeof sweeps)[number] | undefined;
	let strategyLabel = 'EMA Crossover';
	let matches: typeof sweeps = [];
	let firstMatches: typeof sweeps = [];
	let visibleSweeps: typeof sweeps = [];
	let parameterOptions = nativeParameterOptions.EmaCross;
	let availableParameterOptions = parameterOptions;
	let combinationCount = 1;
	$: source = sweeps.find((sweep) => sweep.id === sourceSweepId);
	$: strategyLabel = nativeStrategies.find((strategy) => strategy.id === nativeStrategy)?.label ?? nativeStrategy;
	$: parameterOptions = nativeParameterOptions[nativeStrategy] ?? commonParameters;
	$: availableParameterOptions = parameterOptions.filter((parameter) => !parameters.some((item) => item.path === parameter.path));
	$: if (!availableParameterOptions.some((parameter) => parameter.path === path)) path = availableParameterOptions[0]?.path ?? '';
	$: matches = sweeps.filter((sweep) => `${sweep.name} ${sweep.sweepId}`.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase()));
	$: firstMatches = matches.slice(0, 100);
	$: visibleSweeps = source && !firstMatches.some((sweep) => sweep.id === source.id) ? [source, ...firstMatches] : firstMatches;
	$: combinationCount = parameters.reduce((product, parameter) => product * parameter.values.length, 1);

	function chooseSource() {
		if (!source) return;
		name = `${source.name} — new`;
		if (!strategyTouched && nativeStrategies.some((strategy) => strategy.id === source.nativeStrategy)) nativeStrategy = source.nativeStrategy!;
	}

	function toggleSweep(event: Event) {
		sweepEnabled = (event.currentTarget as HTMLInputElement).checked;
		if (!sweepEnabled) return;
		const defaults: Record<string, [string, string, string]> = { HmaAngle: ['55', '89', '17'], EmaCross: ['8', '21', '1'], HmaCross: ['8', '21', '1'], HeikinAshiColor: ['1', '2', '1'], VolumeAdaptiveHmaCross: ['8', '21', '1'], VolumeAdaptiveEmaCross: ['8', '21', '1'], Adx: ['14', '20', '3'] };
		[rangeStartText, rangeEndText, rangeStepText] = defaults[nativeStrategy] ?? ['8', '21', '1'];
	}

	function choosePath(event: Event) {
		path = (event.currentTarget as HTMLSelectElement).value;
		if (path === 'order_qty') { singleValueText = '1'; [rangeStartText, rangeEndText, rangeStepText] = ['1', '3', '1']; }
		else if (path.includes('relative_volume')) { singleValueText = '0.6'; [rangeStartText, rangeEndText, rangeStepText] = ['0.2', '1', '0.2']; }
		else if (path.includes('di_imbalance')) { singleValueText = '0.1'; [rangeStartText, rangeEndText, rangeStepText] = ['0.05', '0.25', '0.05']; }
		else if (path.includes('min_angle')) { singleValueText = '7'; [rangeStartText, rangeEndText, rangeStepText] = ['3', '15', '3']; }
		else if (path.includes('threshold')) { singleValueText = '25'; [rangeStartText, rangeEndText, rangeStepText] = ['10', '30', '5']; }
		else if (path.endsWith('_ticks')) { singleValueText = '0'; [rangeStartText, rangeEndText, rangeStepText] = ['0', '8', '2']; }
		else { singleValueText = '21'; [rangeStartText, rangeEndText, rangeStepText] = ['8', '21', '1']; }
	}

	function addParameter() {
		error = '';
		try {
			if (!/^[a-z][a-z0-9_.]{0,127}$/.test(path)) throw new Error('Use a dot-separated native scalar path, such as native_ema.fast_length.');
			let values: unknown[];
			if (sweepEnabled) {
				const start = Number(rangeStartText), end = Number(rangeEndText), step = Number(rangeStepText);
				if (![start, end, step].every(Number.isFinite) || step <= 0 || end < start) throw new Error('Enter a finite start, end at or above start, and a positive step.');
				if (Math.floor((end - start) / step) > 15) throw new Error('Each parameter range may contain at most 16 values.');
				values = [];
				for (let index = 0; index <= 15; index++) {
					const value = start + index * step;
					if (value > end + Math.abs(end) * Number.EPSILON * 8) break;
					values.push(Number(value.toPrecision(12)));
				}
			} else values = [JSON.parse(singleValueText)];
			if (!values.length || values.length > 16) throw new Error('Each parameter range may contain 1 to 16 values.');
			if (parameters.some((item) => item.path === path)) throw new Error('That path is already in the parameter list.');
			if (parameters.length >= 8) throw new Error('At most 8 parameter dimensions are allowed.');
			const combinations = parameters.reduce((product, parameter) => product * parameter.values.length, values.length);
			if (combinations > 32) throw new Error('The parameter ranges would create more than 32 combinations. Reduce a range before adding it.');
			const prefix = nativeParameterPrefix[nativeStrategy];
			if (path !== 'order_qty' && (!prefix || !path.startsWith(prefix))) throw new Error(`Use a parameter from the selected ${strategyLabel} strategy.`);
			if (values.some((value) => !(typeof value === 'string' || typeof value === 'boolean' || (typeof value === 'number' && Number.isFinite(value))))) throw new Error('Values must be finite numbers, booleans, or strings.');
			parameters = [...parameters, { path, values: values as Array<string | number | boolean> }];
			path = '';
		} catch (e) { error = e instanceof Error ? e.message : 'Invalid parameter values.'; }
	}

	async function create() {
		error = ''; created = '';
		if (!sourceSweepId) { error = 'Select a replay preset for its dataset and execution settings.'; return; }
		if (!name.trim()) { error = 'Name the strategy.'; return; }
		if (sweepEnabled && !parameters.some((item) => item.values.length > 1)) { error = 'Add at least one parameter with multiple values to run a sweep.'; return; }
		busy = true;
		try {
			const response = await fetch('/api/strategy/specs', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ sourceSweepId, name, parameters, nativeStrategy }) });
			const result = await response.json();
			if (!response.ok) throw new Error(typeof result?.error === 'string' ? result.error : `Request failed (${response.status}).`);
			created = result.sweepId;
			onCreated(result);
		} catch (e) { error = e instanceof Error ? e.message : 'Unable to create native strategy.'; }
		finally { busy = false; }
	}
</script>

<section class="editor" aria-labelledby="sweep-editor-title">
	<div class="head"><div><span class="eyebrow">NATIVE RUST</span><h3 id="sweep-editor-title">Build a strategy</h3></div><span class="limit">{sweepEnabled ? '32 combinations max' : 'Single configuration'}</span></div>
	<p>Start from a replay preset for its dataset, fees and account rules. Choose a TUI strategy family, then optionally compare parameter ranges.</p>
	<label for="native-kind">Strategy family</label>
	<select id="native-kind" bind:value={nativeStrategy} onchange={() => strategyTouched = true}>
		{#each nativeStrategies as strategy}<option value={strategy.id}>{strategy.label}</option>{/each}
	</select>
	<label for="sweep-source">Replay preset</label>
	<input type="search" bind:value={search} aria-label="Search replay presets" placeholder="Search preset name or ID" />
	<small>{matches.length.toLocaleString()} presets{matches.length > 100 ? ' · showing first 100; refine search' : ''}</small>
	<select id="sweep-source" bind:value={sourceSweepId} onchange={chooseSource}>
		<option value="">Select a replay preset</option>
		{#each visibleSweeps as sweep}<option value={sweep.id}>{sweep.name} · {sweep.nativeStrategy ? nativeStrategies.find((strategy) => strategy.id === sweep.nativeStrategy)?.label ?? sweep.nativeStrategy : 'Native'} · {sweep.sweepId}</option>{/each}
	</select>
	<label for="sweep-name">Strategy name</label><input id="sweep-name" bind:value={name} maxlength="100" />
	<label class="toggle"><input type="checkbox" checked={sweepEnabled} onchange={toggleSweep} /><span><strong>Run a parameter sweep</strong><small>Compare up to 32 combinations for this {strategyLabel} strategy.</small></span></label>
	<div class="parameter-head"><strong>{sweepEnabled ? 'Sweep dimensions' : 'Optional parameter values'}</strong><span>{parameters.length} / 8{#if sweepEnabled} · {combinationCount} combinations{/if}</span></div>
	<div class:range={sweepEnabled} class="parameter-inputs"><select aria-label="Native strategy parameter" bind:value={path} onchange={choosePath}>{#if !availableParameterOptions.length}<option value="" disabled>No unassigned parameters</option>{/if}{#each availableParameterOptions as parameter}<option value={parameter.path}>{parameter.label}</option>{/each}</select>{#if sweepEnabled}<input aria-label="Range start" type="number" bind:value={rangeStartText} /><input aria-label="Range end" type="number" bind:value={rangeEndText} /><input aria-label="Range step" type="number" min="0.00000001" bind:value={rangeStepText} />{:else}<input aria-label="Single parameter value as JSON scalar" placeholder="21" bind:value={singleValueText} />{/if}<button type="button" disabled={parameters.length >= 8 || !path} onclick={addParameter}>Add</button></div>
	<small>{sweepEnabled ? 'Each range contains up to 16 values; the end is included when the step lands on it. Sweep size is capped at 32 combinations.' : 'Enter one JSON scalar value, such as 21, true, or "long". Each path is checked by the native validator.'}</small>
	{#if parameters.length}<ul>{#each parameters as parameter, index}<li><code>{parameter.path}</code><span>{JSON.stringify(parameter.values)}</span><button type="button" aria-label={`Remove ${parameter.path}`} onclick={() => parameters = parameters.filter((_, i) => i !== index)}>Remove</button></li>{/each}</ul>{/if}
	<div class="actions"><button class="primary" disabled={busy || !sourceSweepId || !name.trim()} onclick={create}>{busy ? 'Validating…' : sweepEnabled ? 'Create strategy sweep' : 'Create strategy'}</button></div>
	{#if error}<div class="error" role="alert">{error}</div>{/if}
	{#if created}<div class="success" role="status">Created {created} for {strategyLabel}. It is selected in the strategy dock and ready to run.</div>{/if}
</section>

<style>
	.editor{border:1px solid #e7e2d8;border-radius:10px;background:#fbfaf7;padding:13px;margin:12px 0;color:#615e54}.head,.parameter-head{display:flex;align-items:center;justify-content:space-between;gap:8px}.eyebrow{font-size:8px;letter-spacing:.12em;color:#9a895c}.head h3{font:700 14px Manrope;margin:4px 0 0;color:#48483f}.limit,small{font-size:9px;color:#918c80}.editor p{font-size:10px;line-height:1.5;color:#868174;margin:10px 0}.editor label{display:block;font-size:9px;font-weight:600;margin:9px 0 5px}.editor select,.editor input{box-sizing:border-box;min-width:0;border:1px solid #e3dfd5;border-radius:6px;background:#fff;padding:7px;color:#555146;font:10px Manrope}.editor select,.editor>input{width:100%}.parameter-head{margin:12px 0 6px;font-size:10px}.parameter-inputs{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr) auto;gap:6px}.parameter-inputs.range{grid-template-columns:minmax(120px,1.4fr) repeat(3,minmax(58px,.6fr)) auto}.parameter-inputs input:nth-child(2){font-family:ui-monospace,monospace}.parameter-inputs button,.editor li button,.actions button{border:1px solid #e1dccf;border-radius:6px;background:#fff;color:#696355;font-size:9px;padding:6px 8px;cursor:pointer}.editor ul{list-style:none;margin:8px 0;padding:0}.editor li{display:flex;gap:8px;align-items:center;border-top:1px solid #ebe8df;padding:6px 0;font-size:9px}.editor li code{color:#476550}.editor li span{flex:1;overflow-wrap:anywhere}.actions{margin-top:10px}.actions .primary{background:#e9ede7;border-color:#dce4d8;color:#54705c}.editor button:disabled{opacity:.5;cursor:not-allowed}.error,.success{font-size:10px;margin-top:8px}.error{color:#a74f42}.success{color:#54705c}.toggle{display:flex!important;align-items:flex-start;gap:7px;padding:9px;border:1px solid #e7e2d8;border-radius:7px;background:#fff}.toggle input{margin:1px 0 0;accent-color:#71816d}.toggle span{display:flex;flex-direction:column;gap:3px}.toggle strong{font-size:10px}.toggle small{font-size:9px;font-weight:400}.editor code{font-family:ui-monospace,monospace;color:#476550}
</style>
