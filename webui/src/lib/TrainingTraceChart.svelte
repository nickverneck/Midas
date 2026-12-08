<script lang="ts">
	export let title = 'Training history';
	export let subtitle = '';
	export let points: Array<{ label: string; values: Record<string, number | null | undefined> }> = [];
	export let series: Array<{ key: string; label: string; color: string }> = [];

	const width = 720;
	const height = 220;
	const pad = { left: 48, right: 18, top: 18, bottom: 34 };
	$: allValues = points.flatMap((point) => series.map((item) => point.values[item.key])).filter((value): value is number => typeof value === 'number' && Number.isFinite(value));
	$: min = allValues.length ? Math.min(...allValues) : 0;
	$: max = allValues.length ? Math.max(...allValues) : 1;
	$: span = max - min || Math.max(Math.abs(max) * 0.12, 1);
	$: x = (index: number) => pad.left + (points.length <= 1 ? 0.5 : index / (points.length - 1)) * (width - pad.left - pad.right);
	$: y = (value: number) => pad.top + ((max + span * 0.08 - value) / (span * 1.16)) * (height - pad.top - pad.bottom);
	$: grid = [0, 1, 2, 3].map((tick) => ({ y: pad.top + tick * (height - pad.top - pad.bottom) / 3, value: max + span * 0.08 - tick * span * 1.16 / 3 }));
	function pathFor(key: string) {
		let active = false;
		return points.map((point, index) => {
			const value = point.values[key];
			if (typeof value !== 'number' || !Number.isFinite(value)) { active = false; return ''; }
			const command = active ? 'L' : 'M';
			active = true;
			return `${command}${x(index).toFixed(1)},${y(value).toFixed(1)}`;
		}).filter(Boolean).join(' ');
	}
	function format(value: number) { return new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 }).format(value); }
</script>

<section class="trace-card" aria-label={title}>
	<header><div><h3>{title}</h3>{#if subtitle}<p>{subtitle}</p>{/if}</div><div class="legend">{#each series as item (item.key)}<span><i style={`--series:${item.color}`}></i>{item.label}</span>{/each}</div></header>
	{#if points.length && allValues.length}
		<svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={`${title}. ${series.map((item) => item.label).join(' and ')} plotted over ${points.length} steps.`}>
			{#each grid as line, index}<line x1={pad.left} x2={width - pad.right} y1={line.y} y2={line.y} class="grid"/><text x={pad.left - 8} y={line.y + 3} text-anchor="end" class="tick">{format(line.value)}</text>{/each}
			<line x1={pad.left} x2={width-pad.right} y1={height-pad.bottom} y2={height-pad.bottom} class="axis"/>
			{#each series as item (item.key)}
				<path d={pathFor(item.key)} fill="none" stroke={item.color} stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
				{#each points as point, index (item.key + point.label)}
					{#if typeof point.values[item.key] === 'number'}<circle cx={x(index)} cy={y(point.values[item.key] as number)} r="3.2" fill={item.color}><title>{point.label} · {item.label}: {format(point.values[item.key] as number)}</title></circle>{/if}
				{/each}
			{/each}
			{#if points.length}<text x={pad.left} y={height - 10} class="tick">{points[0].label}</text><text x={width-pad.right} y={height-10} text-anchor="end" class="tick">{points.at(-1)?.label}</text>{/if}
		</svg>
	{:else}<div class="empty">No recorded training history for this run.</div>{/if}
</section>

<style>
	.trace-card{min-width:0;border:1px solid #e8e4db;border-radius:11px;background:#fbfaf7;padding:12px;color:#555449}
	header{display:flex;align-items:start;justify-content:space-between;gap:10px;margin-bottom:7px}
	h3{margin:0;color:#48483f;font:700 12px Manrope,system-ui}
	p{margin:4px 0 0;color:#898477;font-size:9px}
	.legend{display:flex;justify-content:flex-end;flex-wrap:wrap;gap:8px 12px;color:#817b6f;font-size:9px}
	.legend span{display:flex;align-items:center;gap:5px;white-space:nowrap}
	.legend i{width:8px;height:8px;border-radius:50%;background:var(--series)}
	svg{display:block;width:100%;height:auto;max-height:220px;overflow:visible}
	.grid{stroke:#e8e4db;stroke-width:1}.axis{stroke:#aaa493;stroke-width:1}.tick{fill:#898477;font:9px Manrope,system-ui}
	.empty{display:grid;min-height:118px;place-items:center;color:#898477;font-size:10px}
	@media(max-width:520px){header{display:grid}.legend{justify-content:flex-start}svg{min-height:155px}}
</style>
