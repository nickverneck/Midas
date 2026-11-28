/** @param {unknown} summary */
export function luaReplayFailureMessage(summary) {
	if (!summary || typeof summary !== 'object') {
		return 'Lua replay exited successfully but did not produce a valid sweep summary.';
	}
	const candidate = /** @type {Record<string, any>} */ (summary);
	if (!Array.isArray(candidate.runs)) return 'Lua replay exited successfully but did not produce a valid sweep summary.';
	const runs = /** @type {any[]} */ (candidate.runs);
	if (!runs.length || runs.length > 32 || candidate.run_count !== runs.length) return 'Lua replay summary has inconsistent run counts; expected 1 to 32 planned runs.';
	const counts = { completed: 0, failed: 0, skipped: 0 };
	for (const run of runs) {
		if (run?.status !== 'completed' && run?.status !== 'failed' && run?.status !== 'skipped') return 'Lua replay summary contains an unsupported candidate status.';
		const status = /** @type {'completed' | 'failed' | 'skipped'} */ (run.status);
		counts[status]++;
		if (run.status !== 'completed') continue;
		if (typeof run.result_path !== 'string' || !run.result_path.trim()) return 'Lua replay completed without a result_path artifact.';
	}
	if (candidate.completed_count !== counts.completed || candidate.failed_count !== counts.failed || candidate.skipped_count !== counts.skipped) return 'Lua replay summary has inconsistent candidate counts.';
	return undefined;
}

/** @param {string} operation */
export function supportsReplayResults(operation) {
	return operation === 'run' || operation === 'lua-run';
}
