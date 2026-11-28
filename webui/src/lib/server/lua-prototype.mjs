export const MAX_LUA_SOURCE_BYTES = 12 * 1024;

/** @param {unknown} source */
export function validateLuaPrototypeSource(source) {
	if (typeof source !== 'string' || !source.trim()) return 'luaSource must contain Lua source text.';
	if (Buffer.byteLength(source, 'utf8') > MAX_LUA_SOURCE_BYTES) return 'Lua source is limited to 12 KiB.';
	return undefined;
}

/**
 * @param {Record<string, any>} selected
 * @param {string} outputDir
 * @param {string} source
 * @param {Record<string, number>} [luaParameters]
 * @param {Array<{name: string, values: number[]}>} [luaSweepParameters]
 */
export function createLuaPrototypeSweep(selected, outputDir, source, luaParameters = {}, luaSweepParameters = []) {
	if (!selected || typeof selected !== 'object' || !selected.base_strategy || typeof selected.base_strategy !== 'object' || Array.isArray(selected.base_strategy)) {
		throw new Error('Selected sweep has no supported base strategy.');
	}
	const parameterNames = Object.keys(luaParameters);
	if (parameterNames.length > 8 || parameterNames.some((name) => !/^[A-Za-z_][A-Za-z0-9_]{0,63}$/.test(name) || !Number.isFinite(luaParameters[name]))) {
		throw new Error('Lua parameter names must be valid identifiers and values must be finite; at most 8 are allowed.');
	}
	if (!Array.isArray(luaSweepParameters) || luaSweepParameters.length > 8) throw new Error('Lua sweeps support at most 8 input dimensions.');
	const seen = new Set();
	let maxRuns = 1;
	const parameters = luaSweepParameters.map(({ name, values }) => {
		if (!/^[A-Za-z_][A-Za-z0-9_]{0,63}$/.test(name) || seen.has(name) || !Object.hasOwn(luaParameters, name) || !Array.isArray(values) || !values.length || values.length > 16 || values.some((value) => !Number.isFinite(value)) || new Set(values).size !== values.length) {
			throw new Error('Lua sweep parameters must name configured Lua inputs and contain 1 to 16 unique finite values each.');
		}
		seen.add(name);
		maxRuns *= values.length;
		if (maxRuns > 32) throw new Error('Lua sweeps are limited to 32 combinations.');
		return { path: `lua.parameters.${name}`, values };
	});
	if (parameters.length && !luaSweepParameters.some((parameter) => parameter.values.length > 1)) throw new Error('Add at least one Lua sweep input with multiple values.');
	return {
		...selected,
		name: `${String(selected.name ?? 'Replay sweep').slice(0, 100)} — Lua prototype`,
		output_dir: outputDir,
		execution_mode: 'isolated_services',
		parameters,
		constraints: [],
		max_runs: maxRuns,
		parallelism: 1,
		guardrails: { ...(selected.guardrails ?? {}), max_combinations: Math.max(Number(selected.guardrails?.max_combinations ?? 1), maxRuns) },
		output_formats: [...new Set(['json_summary', ...(Array.isArray(selected.output_formats) ? selected.output_formats : [])])],
		base_strategy: {
			...selected.base_strategy,
			kind: 'Lua',
			native_signal_timing: 'ClosedBar',
			lua: { ...(selected.base_strategy.lua ?? {}), schema_version: 1, source, parameters: luaParameters, memory_limit_bytes: 8 * 1024 * 1024, instruction_limit: 100_000 }
		}
	};
}
