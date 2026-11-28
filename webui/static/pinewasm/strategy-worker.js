const maxBars = 50000;

self.onmessage = async (event) => {
	const { operation, source, bars, feeSchedule } = event.data ?? {};
	try {
		if (typeof source !== 'string' || source.length > 262144) throw new Error('Pine source is empty or exceeds 256 KiB.');
		let pinewasm;
		try { pinewasm = await import('./pinewasm.js'); }
		catch { self.postMessage({ ok: false, needsBuild: true, error: 'PineWASM browser files are missing. Run `bun run build:pinewasm` in webui, then retry.' }); return; }
		await pinewasm.default();
		if (operation === 'validate') {
			const result = pinewasm.compile(source);
			self.postMessage({ ok: result.success, diagnostics: result.diagnostics ?? [], error: result.success ? '' : 'Pine compilation failed.' });
			return;
		}
		if (!bars || !Array.isArray(bars.open) || bars.close.length < 2 || bars.close.length > maxBars) throw new Error(`Load between 2 and ${maxBars.toLocaleString()} chart bars before running Pine.`);
		if (!feeSchedule || typeof feeSchedule !== 'object' || typeof feeSchedule.name !== 'string' || typeof feeSchedule.currency !== 'string') {
			throw new Error('Select a fee schedule preset before running Pine.');
		}
		const executionStartedAt = performance.now();
		const result = pinewasm.compileAndRun(source, bars, null, {
			strategy: { commissionType: 'cash_per_contract', commissionValue: 0 }
		});
		const executionMs = performance.now() - executionStartedAt;
		const errors = (result.diagnostics ?? []).filter((item) => item.severity === 'error');
		if (errors.length || result.runtimeErrors?.length || !result.strategy) {
			self.postMessage({ ok: false, diagnostics: result.diagnostics ?? [], runtimeErrors: result.runtimeErrors ?? [], error: errors.length || result.runtimeErrors?.length ? 'Pine compilation or execution failed.' : 'This script did not produce a strategy result. Use strategy(), not indicator().' });
			return;
		}
		const strategy = result.strategy;
		const trades = strategy.trades ?? [];
		const schedule = feeSchedule;
		const feeKeys = ['commissionPerContract', 'exchangePerContract', 'clearingPerContract', 'regulatoryPerContract', 'miscPerContract'];
		const components = Object.fromEntries(feeKeys.map((key) => {
			const value = schedule ? Number(schedule[key] ?? 0) : 0;
			if (!Number.isFinite(value)) throw new Error(`Fee preset has an invalid ${key} value.`);
			return [key, value];
		}));
		const perContractSide = Object.values(components).reduce((sum, value) => sum + value, 0);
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
		const feeBreakdown = Object.fromEntries(Object.entries(components).map(([key, value]) => [key.replace('PerContract', ''), value * (closedContractSides + openEntryContractSides)]));
		const closedFees = perContractSide * closedContractSides;
		const openEntryFees = perContractSide * openEntryContractSides;
		const fees = closedFees + openEntryFees;
		const netProfitBeforePresetFees = Number(strategy.netProfit);
		const openProfit = Number(strategy.openProfit ?? 0);
		if (!Number.isFinite(netProfitBeforePresetFees) || !Number.isFinite(openProfit)) throw new Error('Pine returned invalid P&L values.');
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
		summary.grossPnlBeforeFees = netProfitBeforePresetFees;
		summary.netProfitBeforePresetFees = netProfitBeforePresetFees;
		summary.netProfit = netProfitBeforePresetFees - closedFees;
		summary.winRateAfterFeesPct = tradePnlsAfterFees.length ? tradePnlsAfterFees.filter((pnl) => pnl > 0).length / tradePnlsAfterFees.length * 100 : 0;
		summary.profitFactorAfterFees = losingPnlAfterFees > 0 ? winningPnlAfterFees / losingPnlAfterFees : null;
		summary.openProfitBeforeFees = openProfit;
		summary.totalPnlAfterFees = netProfitBeforePresetFees + openProfit - fees;
		summary.fees = fees;
		summary.closedTradeFees = closedFees;
		summary.openEntryFees = openEntryFees;
		summary.feeBreakdown = feeBreakdown;
		summary.feeScheduleName = schedule.name;
		summary.feeCurrency = schedule.currency;
		summary.feePerContractPerSide = perContractSide;
		summary.contractSidesCharged = closedContractSides + openEntryContractSides;
		self.postMessage({ ok: true, summary, exits, tradeCount: trades.length || strategy.closedTrades || 0, bars: bars.close.length, executionMs });
	} catch (error) {
		self.postMessage({ ok: false, error: error instanceof Error ? error.message : String(error) });
	}
};
