const maxBars = 50000;
const maxSweepRuns = 32;
const feeKeys = ['commissionPerContract', 'exchangePerContract', 'clearingPerContract', 'regulatoryPerContract', 'miscPerContract'];

function numericInputValue(value) {
	if (!value || typeof value !== 'object') return undefined;
	const raw = value.Int ?? value.Float;
	const number = Number(raw);
	return Number.isFinite(number) ? number : undefined;
}

function publicPineInputs(inputs) {
	return (inputs ?? []).map((input) => ({
		id: input.id,
		kind: input.kind,
		title: input.title || `Input ${input.id}`,
		defaultValue: numericInputValue(input.defval),
		min: numericInputValue(input.constraints?.min),
		max: numericInputValue(input.constraints?.max),
		step: numericInputValue(input.constraints?.step)
	}));
}

function validateFeeSchedule(schedule) {
	if (!schedule || typeof schedule !== 'object' || typeof schedule.name !== 'string' || typeof schedule.currency !== 'string') {
		throw new Error('Select a fee schedule preset before running Pine.');
	}
	const components = Object.fromEntries(feeKeys.map((key) => {
		const value = Number(schedule[key] ?? 0);
		if (!Number.isFinite(value)) throw new Error(`Fee preset has an invalid ${key} value.`);
		return [key, value];
	}));
	return { components, perContractSide: Object.values(components).reduce((sum, value) => sum + value, 0) };
}

function summarizeStrategy(strategy, schedule, bars) {
	const trades = strategy.trades ?? [];
	const { components, perContractSide } = validateFeeSchedule(schedule);
	const closedQty = trades.reduce((sum, trade) => {
		const qty = Number(trade.qty);
		if (!Number.isFinite(qty)) throw new Error('Pine returned a trade with an invalid quantity.');
		return sum + Math.abs(qty);
	}, 0);
	const openQty = Math.abs(Number(strategy.position?.size ?? 0));
	if (!Number.isFinite(openQty)) throw new Error('Pine returned an invalid open position quantity.');
	const tradePnlsAfterFees = trades.map((trade) => {
		const pnl = Number(trade.pnl);
		if (!Number.isFinite(pnl)) throw new Error('Pine returned a trade with invalid P&L.');
		return pnl - Math.abs(Number(trade.qty)) * 2 * perContractSide;
	});
	const winningPnlAfterFees = tradePnlsAfterFees.filter((pnl) => pnl > 0).reduce((sum, pnl) => sum + pnl, 0);
	const losingPnlAfterFees = Math.abs(tradePnlsAfterFees.filter((pnl) => pnl < 0).reduce((sum, pnl) => sum + pnl, 0));
	const closedContractSides = closedQty * 2;
	const openEntryContractSides = openQty;
	const closedFees = perContractSide * closedContractSides;
	const openEntryFees = perContractSide * openEntryContractSides;
	const fees = closedFees + openEntryFees;
	const grossPnl = Number(strategy.netProfit);
	const openProfit = Number(strategy.openProfit ?? 0);
	if (!Number.isFinite(grossPnl) || !Number.isFinite(openProfit)) throw new Error('Pine returned invalid P&L values.');
	const summary = {};
	for (const key of ['grossProfit', 'grossLoss', 'closedTrades', 'openTrades', 'finalPosition']) {
		if (strategy[key] !== undefined) summary[key] = strategy[key];
	}
	if (strategy.maxDrawdown !== undefined) summary.maxDrawdownBeforePresetFees = strategy.maxDrawdown;
	if (strategy.winRate !== undefined) summary.winRateBeforePresetFees = strategy.winRate;
	if (strategy.profitFactor !== undefined) summary.profitFactorBeforePresetFees = strategy.profitFactor;
	const exitComments = trades.map((trade) => trade.comment ?? '');
	const exits = {
		takeProfit: exitComments.filter((comment) => comment === 'take_profit').length,
		stopLoss: exitComments.filter((comment) => comment === 'stop_loss').length,
		other: exitComments.filter((comment) => comment !== 'take_profit' && comment !== 'stop_loss').length
	};
	summary.grossPnlBeforeFees = grossPnl;
	summary.netProfitBeforePresetFees = grossPnl;
	summary.netProfit = grossPnl - closedFees;
	summary.winRateAfterFeesPct = tradePnlsAfterFees.length ? tradePnlsAfterFees.filter((pnl) => pnl > 0).length / tradePnlsAfterFees.length * 100 : 0;
	summary.profitFactorAfterFees = losingPnlAfterFees > 0 ? winningPnlAfterFees / losingPnlAfterFees : null;
	summary.openProfitBeforeFees = openProfit;
	summary.totalPnlAfterFees = grossPnl + openProfit - fees;
	summary.fees = fees;
	summary.closedTradeFees = closedFees;
	summary.openEntryFees = openEntryFees;
	summary.feeBreakdown = Object.fromEntries(Object.entries(components).map(([key, value]) => [key.replace('PerContract', ''), value * (closedContractSides + openEntryContractSides)]));
	summary.feeScheduleName = schedule.name;
	summary.feeCurrency = schedule.currency;
	summary.feePerContractPerSide = perContractSide;
	summary.contractSidesCharged = closedContractSides + openEntryContractSides;
	return { summary, exits, tradeCount: trades.length || strategy.closedTrades || 0, bars };
}

function validateRunResult(result) {
	const errors = (result.diagnostics ?? []).filter((item) => item.severity === 'error');
	if (errors.length || result.runtimeErrors?.length || !result.strategy) {
		throw new Error(errors.length || result.runtimeErrors?.length ? 'Pine compilation or execution failed.' : 'This script did not produce a strategy result. Use strategy(), not indicator().');
	}
}

function cartesianValues(dimensions) {
	let combinations = [[]];
	for (const dimension of dimensions) {
		combinations = combinations.flatMap((prefix) => dimension.values.map((value) => [...prefix, value]));
	}
	return combinations;
}

self.onmessage = async (event) => {
	const { operation, source, bars, feeSchedule, sweepDimensions } = event.data ?? {};
	try {
		if (typeof source !== 'string' || source.length > 262144) throw new Error('Pine source is empty or exceeds 256 KiB.');
		let pinewasm;
		try { pinewasm = await import('./pinewasm.js'); }
		catch { self.postMessage({ ok: false, needsBuild: true, error: 'PineWASM browser files are missing. Run `bun run build:pinewasm` in webui, then retry.' }); return; }
		await pinewasm.default();
		if (operation === 'inspect' || operation === 'validate') {
			const result = pinewasm.compile(source);
			self.postMessage({ ok: result.success, diagnostics: result.diagnostics ?? [], inputs: operation === 'inspect' && result.success ? publicPineInputs(result.program?.inputs) : undefined, error: result.success ? '' : 'Pine compilation failed.' });
			return;
		}
		if (!bars || !Array.isArray(bars.open) || bars.close.length < 2 || bars.close.length > maxBars) throw new Error(`Load between 2 and ${maxBars.toLocaleString()} chart bars before running Pine.`);
		validateFeeSchedule(feeSchedule);
		const executionStartedAt = performance.now();
		if (operation !== 'sweep') {
			const result = pinewasm.compileAndRun(source, bars, null, { strategy: { commissionType: 'cash_per_contract', commissionValue: 0 } });
			validateRunResult(result);
			const executionMs = performance.now() - executionStartedAt;
			self.postMessage({ ok: true, ...summarizeStrategy(result.strategy, feeSchedule, bars.close.length), executionMs });
			return;
		}

		if (!Array.isArray(sweepDimensions) || !sweepDimensions.length || sweepDimensions.length > 8) throw new Error('Choose between 1 and 8 Pine inputs for the sweep.');
		let combinationCount = 1;
		for (const dimension of sweepDimensions) {
			if (!dimension || !Number.isSafeInteger(dimension.id) || !['Int', 'Float'].includes(dimension.kind) || !Array.isArray(dimension.values) || !dimension.values.length || dimension.values.length > 16) throw new Error('Pine sweep inputs need 1 to 16 numeric values each.');
			if (dimension.values.some((value) => !Number.isFinite(value) || dimension.kind === 'Int' && !Number.isInteger(value)) || new Set(dimension.values).size !== dimension.values.length) throw new Error('Pine sweep values must be finite, correctly typed, and unique.');
			combinationCount *= dimension.values.length;
			if (combinationCount > maxSweepRuns) throw new Error(`Pine sweeps are limited to ${maxSweepRuns} combinations.`);
		}
		if (!sweepDimensions.some((dimension) => dimension.values.length > 1)) throw new Error('Add at least one Pine input with multiple values.');
		const compiled = pinewasm.compile(source);
		if (!compiled.success || !compiled.program) throw new Error('Pine compilation failed.');
		const compiledInputs = new Map((compiled.program.inputs ?? []).map((input) => [input.id, input]));
		for (const dimension of sweepDimensions) {
			const input = compiledInputs.get(dimension.id);
			if (!input || input.kind !== dimension.kind) throw new Error('Pine sweep input no longer matches the compiled script. Scan inputs again.');
		}
		const combinations = cartesianValues(sweepDimensions);
		const runs = [];
		for (let index = 0; index < combinations.length; index++) {
			const values = combinations[index];
			const inputs = new Map(sweepDimensions.map((dimension, dimensionIndex) => [dimension.id, { [dimension.kind]: values[dimensionIndex] }]));
			const parameters = Object.fromEntries(sweepDimensions.map((dimension, dimensionIndex) => [dimension.name, values[dimensionIndex]]));
			const runStartedAt = performance.now();
			try {
				const result = pinewasm.runProgram(compiled.program, bars, { inputs, strategy: { commissionType: 'cash_per_contract', commissionValue: 0 } });
				validateRunResult(result);
				runs.push({ index, parameters, ...summarizeStrategy(result.strategy, feeSchedule, bars.close.length), executionMs: performance.now() - runStartedAt });
			} catch (error) {
				runs.push({ index, parameters, status: 'failed', error: error instanceof Error ? error.message : String(error), executionMs: performance.now() - runStartedAt });
			}
			self.postMessage({ ok: true, sweepProgress: true, run: runs[runs.length - 1] });
		}
		self.postMessage({ ok: true, sweep: true, bars: bars.close.length, combinationCount, runs, executionMs: performance.now() - executionStartedAt });
	} catch (error) {
		self.postMessage({ ok: false, error: error instanceof Error ? error.message : String(error) });
	}
};
