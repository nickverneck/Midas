export type TopologyScalar = string | number | boolean | null;

export type TopologyRun = {
	runIndex: number;
	runId: string;
	status: string;
	skipped: boolean;
	parameters: Record<string, unknown>;
	metrics: {
		grossPnl: number | null;
		netPnl: number | null;
		fees: number | null;
		maxDrawdown: number | null;
		tradeCount: number | null;
		fillCount: number | null;
		fitness?: number | null;
		evalFitness?: number | null;
	};
	error?: string | null;
};

export type TopologySnapshot = {
	sweepId: string;
	status: string;
	axes: Array<{ path: string; values: TopologyScalar[] }>;
	runs: TopologyRun[];
	counts: { planned: number; completed: number; failed: number; skipped: number; pending: number };
};
