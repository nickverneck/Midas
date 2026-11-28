#!/usr/bin/env node

// Bounded offline smoke pilot: one ADX14 level-gated HMA candidate per range size.
// All bars and minute regime context are derived from each manifest's same raw tape.
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';

const root = path.resolve(import.meta.dirname, '..');
const binary = path.join(root, 'target', 'release', 'trader');
const cache = path.join(root, '.run', 'databento-replay-cache');
const outputRoot = '.run/atr-adx-regime-research';
const stamp = `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
const templatePath = path.join(root, '.run/replay-sweeps/hma210-240-protection-20260820/gc-aug10-tpsl/sweep.json');

const requestedRegimeGate = {
	enabled: true,
	mode: 'permission',
	gate: { indicator: 'adx14_level', minimum: 20 }
};

function readJsonObject(filePath, description) {
	let value;
	try {
		value = JSON.parse(fs.readFileSync(filePath, 'utf8'));
	} catch (error) {
		throw new Error(`could not read valid ${description} at ${filePath}: ${error.message}`);
	}
	if (value === null || typeof value !== 'object' || Array.isArray(value)) {
		throw new Error(`${description} at ${filePath} must be a JSON object`);
	}
	return value;
}

function requireCount(document, field, expected, description) {
	if (!Number.isSafeInteger(document[field]) || document[field] !== expected) {
		throw new Error(`${description}: expected ${field}=${expected}, got ${JSON.stringify(document[field])}`);
	}
}

function sameJson(left, right) {
	if (left === right) return true;
	if (left === null || right === null || typeof left !== 'object' || typeof right !== 'object') return false;
	if (Array.isArray(left) || Array.isArray(right)) {
		return Array.isArray(left) && Array.isArray(right) && left.length === right.length &&
			left.every((value, index) => sameJson(value, right[index]));
	}
	const leftKeys = Object.keys(left).sort();
	const rightKeys = Object.keys(right).sort();
	return leftKeys.length === rightKeys.length &&
		leftKeys.every((key, index) => key === rightKeys[index] && sameJson(left[key], right[key]));
}

function verifyPilotOutput(sweepId, outputDir) {
	let canonicalOutputDir;
	try {
		canonicalOutputDir = fs.realpathSync(outputDir);
	} catch (error) {
		throw new Error(`expected output directory was not created for ${sweepId}: ${outputDir} (${error.message})`);
	}
	const summaryPath = path.join(canonicalOutputDir, 'sweep-summary.json');
	const summary = readJsonObject(summaryPath, 'sweep summary');
	if (summary.sweep_id !== sweepId) {
		throw new Error(`sweep summary ID mismatch: expected ${sweepId}, got ${JSON.stringify(summary.sweep_id)}`);
	}
	if (summary.schema_version !== 1) {
		throw new Error(`unsupported or missing sweep summary schema_version: ${JSON.stringify(summary.schema_version)}`);
	}
	requireCount(summary, 'run_count', 1, 'sweep summary');
	requireCount(summary, 'completed_count', 1, 'sweep summary');
	requireCount(summary, 'failed_count', 0, 'sweep summary');
	requireCount(summary, 'skipped_count', 0, 'sweep summary');
	if (!Array.isArray(summary.runs) || summary.runs.length !== 1) {
		throw new Error(`sweep summary must contain exactly one run row; got ${JSON.stringify(summary.runs)}`);
	}
	const run = summary.runs[0];
	if (run === null || typeof run !== 'object' || Array.isArray(run) || run.status !== 'completed' || run.skipped !== false) {
		throw new Error(`sweep child must be completed and not skipped; got ${JSON.stringify(run)}`);
	}
	if (run.execution_backend !== 'prepared_cpu') {
		throw new Error(`sweep child execution_backend must be prepared_cpu; got ${JSON.stringify(run.execution_backend)}`);
	}
	if (typeof run.run_id !== 'string' || run.run_id.length === 0) {
		throw new Error(`sweep child has no valid run_id: ${JSON.stringify(run.run_id)}`);
	}
	if (typeof run.result_path !== 'string' || run.result_path.length === 0) {
		throw new Error(`completed sweep child has no valid result_path: ${JSON.stringify(run.result_path)}`);
	}

	const unresolvedResultPath = path.isAbsolute(run.result_path)
		? run.result_path
		: path.resolve(root, run.result_path);
	let resultPath;
	try {
		resultPath = fs.realpathSync(unresolvedResultPath);
	} catch (error) {
		throw new Error(`could not resolve emitted child result ${unresolvedResultPath}: ${error.message}`);
	}
	const relativeResultPath = path.relative(canonicalOutputDir, resultPath);
	if (relativeResultPath === '' || relativeResultPath === '..' || relativeResultPath.startsWith(`..${path.sep}`) || path.isAbsolute(relativeResultPath)) {
		throw new Error(`child result resolves outside expected output directory ${canonicalOutputDir}: ${resultPath}`);
	}

	const result = readJsonObject(resultPath, 'child result');
	if (result.status !== 'completed') {
		throw new Error(`child result status must be completed; got ${JSON.stringify(result.status)}`);
	}
	if (result.metadata === null || typeof result.metadata !== 'object' || Array.isArray(result.metadata) || result.metadata.execution_backend !== 'prepared_cpu') {
		throw new Error(`child result metadata.execution_backend must be prepared_cpu; got ${JSON.stringify(result.metadata?.execution_backend)}`);
	}
	if (result.sweep === null || typeof result.sweep !== 'object' || Array.isArray(result.sweep) ||
		!sameJson(result.sweep.replay_regime_gate, requestedRegimeGate)) {
		throw new Error(`child result sweep.replay_regime_gate does not exactly match the requested config: ${JSON.stringify(result.sweep?.replay_regime_gate)}`);
	}
	if (result.sweep.parent_sweep_id !== sweepId || result.sweep.run_id !== run.run_id) {
		throw new Error(`child result identity mismatch: expected sweep ${sweepId} / run ${run.run_id}, got ${JSON.stringify({ sweep_id: result.sweep.parent_sweep_id, run_id: result.sweep.run_id })}`);
	}

	return { summaryPath, resultPath, backend: run.execution_backend };
}

if (!fs.existsSync(binary)) throw new Error(`missing ${binary}; build with cargo build --release --features replay --bin trader`);
if (!fs.existsSync(templatePath)) throw new Error(`missing fee/config template ${templatePath}`);

const template = JSON.parse(fs.readFileSync(templatePath, 'utf8'));
const window = {
	manifest: 'tradovate/sim/GC/GCZ6/2026-08-03/manifest.json',
	start: '2026-08-05T00:00:01Z',
	end: '2026-08-07T20:59:55.632000437Z'
};

for (const range of [1, 10]) {
	const sweepId = `gcz6_aug03_range${range}_hma210_240_adx14level20_${stamp}`;
	const spec = structuredClone(template);
	spec.sweep_id = sweepId;
	spec.name = `GCZ6 Aug 3-7 Range${range} HMA210/240 ADX14 level pilot`;
	spec.notes = 'Bounded offline pilot. Same cached GCZ6 raw-tick tape derives Range bars and 1-minute ADX14 context. ClosedBar, delay=1, no TP/SL/trailing; fixed fee/session/fill model copied from the established GC schedule template. Gate permits entries at ADX14 >= 20 and passes orientation unchanged.';
	spec.base_dataset_view = {
		view_version: 1,
		id: `gcz6_aug03_range${range}_adx_pilot_${stamp}`,
		source: { manifest_id: window.manifest, provider: 'tradovate', env: 'sim', instrument: 'GC', contract: 'GCZ6' },
		evaluation_start: window.start,
		evaluation_end: window.end,
		input_timezone: 'UTC',
		session_preset: 'full_source',
		warmup: { duration_seconds: 172799, trading: 'flat_until_evaluation' }
	};
	spec.bar_type = { kind: 'range', value: range };
	spec.candle_mode = 'standard';
	spec.fill_model = 'raw_bar_open';
	spec.execution_mode = 'prepared_cpu';
	spec.evaluator_mode = 'streaming';
	spec.parallelism = 1;
	spec.output_formats = ['json_summary'];
	spec.output_dir = `${outputRoot}/${sweepId}/results`;
	spec.parameters = [];
	spec.max_runs = 1;
	spec.guardrails.max_combinations = 1;
	spec.guardrails.max_parallel_jobs = 1;
	spec.base_strategy.native_strategy = 'HmaCross';
	spec.base_strategy.native_signal_timing = 'ClosedBar';
	spec.base_strategy.native_signal_delay_bars = 1;
	spec.base_strategy.native_execution_path = 'Guarded';
	spec.base_strategy.native_reversal_mode = 'CloseAllEnter';
	spec.base_strategy.native_hma_cross = {
		...spec.base_strategy.native_hma_cross,
		fast_length: 210,
		slow_length: 240,
		calculation_mode: 'incremental',
		inverted: false,
		take_profit_ticks: 0,
		stop_loss_ticks: 0,
		use_trailing_stop: false
	};
	spec.replay_markov_orientation_gate = { enabled: false };
	spec.replay_regime_gate = structuredClone(requestedRegimeGate);

	const specPath = path.join(root, outputRoot, `${sweepId}.json`);
	fs.mkdirSync(path.dirname(specPath), { recursive: true });
	fs.writeFileSync(specPath, `${JSON.stringify(spec, null, 2)}\n`, { flag: 'wx' });
	for (const args of [
		['--config', path.join(root, '.run/databento-replay-cache.toml'), 'validate-replay-sweep', '--spec', specPath],
		['--config', path.join(root, '.run/databento-replay-cache.toml'), 'run-replay-sweep', '--spec', specPath, '--no-resume', '--allow-large']
	]) {
		const result = spawnSync(binary, args, {
			cwd: root,
			env: { ...process.env, TRADER_DATA_CACHE_DIR: cache },
			stdio: 'inherit'
		});
		if (result.status !== 0) throw new Error(`command failed (${result.status}): ${args.join(' ')}`);
	}
	const outputDir = path.join(root, spec.output_dir);
	const verified = verifyPilotOutput(sweepId, outputDir);
	console.log(`Verified Range${range}: 1 completed, 0 failed, 0 skipped; prepared_cpu; ADX14 level >= 20 persisted. Result: ${verified.resultPath}`);
}

console.log(`Pilot completed: Range1 and Range10, sweep IDs suffixed ${stamp}.`);
console.log('The result schema reports realized/marked PnL, drawdown, trades, and fills; regime eligible/blocked counts are not instrumented and are not inferred.');
