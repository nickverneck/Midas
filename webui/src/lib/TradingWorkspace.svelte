<script lang="ts">
 import { fetchStoredCachePage } from '$lib/cache-request.mjs';
 import { onMount, tick } from 'svelte';
 import ReplayResults from '$lib/ReplayResults.svelte';
 import StrategyBuilder from '$lib/StrategyBuilder.svelte';
 import SweepHeatmap from '$lib/SweepHeatmap.svelte';
 import SweepTopology3D from '$lib/SweepTopology3D.svelte';
 import ReplayJobProgress from '$lib/ReplayJobProgress.svelte';
 import StrategyCandidateImport from '$lib/StrategyCandidateImport.svelte';
 import StandaloneMarketSource from '$lib/StandaloneMarketSource.svelte';
 import TrainingWorkspace from '$lib/TrainingWorkspace.svelte';
 import { providerSnapshotBars } from '$lib/provider-snapshot-bars';
 import { RequestEpoch } from '$lib/request-epoch';
 import { createChartEx, defaultHorzScaleBehavior, CandlestickSeries, ColorType, type IChartApi, type UTCTimestamp } from 'lightweight-charts';
 import Papa from 'papaparse';
 import { Activity, BarChart3, Bookmark, ChevronDown, FolderOpen, Play, Plus, Trash2, Upload, RefreshCw } from 'lucide-svelte';
 type Candle={time:UTCTimestamp;open:number;high:number;low:number;close:number;volume?:number}; type Saved={id:number;name:string;symbol:string;timeframe:string;barType:string;strategy:string;ha:boolean;updated:string};
 type Series={input:'server_bars'|'raw_ticks';bar_type:{kind:'minute'|'second'|'tick'|'volume'|'range';value:number};candle_mode:'standard'|'heikin_ashi'};
 type BarKindValue=Series['bar_type']['kind']; type CandleModeValue=Series['candle_mode'];
 type Dataset={id:string;display_name:string;provider:string;environment:string;instrument:{symbol?:string;name?:string;[key:string]:unknown};coverage:Record<string,unknown>;source_status:string;series:Series[]};
 type Catalog={datasets:Dataset[];warnings:string[]}; type CacheBar={timestamp_ns:string;open:number;high:number;low:number;close:number;volume:number|null}; type CachePage={dataset_id:string;series:Series;source_status:string;offset:number;limit:number;total:number;bars:CacheBar[]};
 type FeeSchedule={name:string;currency:string;commissionPerContract:number;exchangePerContract:number;clearingPerContract:number;regulatoryPerContract:number;miscPerContract:number}; type FeePreset={id:string;feeSchedule:FeeSchedule}; type Sweep={id:string;name:string;sweepId:string;datasetViewId?:string;nativeStrategy?:string;feeSchedule?:FeeSchedule}; type ScriptSweepParameter={name:string;kind:'Lua'|'Int'|'Float';inputId?:number;defaultValue:string;start:string;end:string;step:string;enabled:boolean}; type ScriptStrategy={id:string;name:string;mode:'lua'|'pine';source:string;filename:string;contextSweepId:string;updatedAt:string;sweepParameters?:ScriptSweepParameter[]}; type StrategyJob={id:string;operation:'validate'|'run'|'rank'|'lua-validate'|'lua-run';sweepId:string;status:'queued'|'running'|'complete'|'failed'|'cancelled';createdAt:string;updatedAt:string;progress?:unknown;result?:unknown;error?:string;metric?:string;sweepParameterCount?:number}; type StrategyCatalog={sweeps:Sweep[];jobs:StrategyJob[]};
 type TopologySnapshot={sweepId:string;status:string;axes:{path:string;values:(string|number|boolean|null)[]}[];runs:{runIndex:number;runId:string;status:string;skipped:boolean;parameters:Record<string,unknown>;metrics:{grossPnl:number|null;netPnl:number|null;fees:number|null;maxDrawdown:number|null;tradeCount:number|null;fillCount:number|null};error:string|null}[];counts:{planned:number;completed:number;failed:number;skipped:number;pending:number}};
 type PineSweepHistory={id:string;strategyId:string;strategyName:string;source:string;sweepId:string;storedAt:string;status:string;enabledRanges:{name:string;kind:string;start:string;end:string;step:string;values:(number|string)[]}[];snapshot:TopologySnapshot;feeSchedule:FeeSchedule;dataset:{symbol:string;timeframe:string;barKind:string;barCount:number;startTime:string|null;endTime:string|null}};
	 const PINE_HISTORY_KEY='midas-pine-sweep-history'; const PINE_HISTORY_SELECTION_KEY='midas-pine-sweep-history-selection'; const PINE_HISTORY_MAX=8; const PINE_HISTORY_MAX_CHARS=2_000_000;
	type AppView='backtest'|'train';
	let activeView:AppView='backtest';
	let trainMounted=false;
	 let showTools=false; let showAnalysis=false; let showTopology=false; let topologyMounted=false; let showResultsMenu=false; let chartEl:HTMLDivElement; let chart:IChartApi|undefined; let candleSeries:any; let chartSource=''; let raw:Candle[]=[]; let chartTimestampLabels=new Map<number,string>(); let csvName=''; let csvError=''; let symbol='—'; let timeframe='5 min'; let barType='Time bars'; let strategy='EMA crossover'; let source='Upload CSV'; let saved:Saved[]=[]; let configName='Untitled workspace'; let toast=''; let showSaved=false; let heikin=false; let strategyBuilderView:'new'|'load'='new'; let selectedScriptStrategy:ScriptStrategy|undefined; let pineBusy=false; let pineError=''; let pineOutput=''; let pineLastOperation:'validate'|'run'|'sweep'|''='';
 let toolsDialog: HTMLDialogElement | undefined;
 let analysisDialog: HTMLDialogElement | undefined;
 let topologyDialog: HTMLDialogElement | undefined;
	let selectedReplayRunId = '';
 let providerDialog: HTMLDialogElement | undefined;
 let catalog:Dataset[]=[]; let selectedDataset:Dataset|undefined; let catalogWarnings:string[]=[]; let catalogError=''; let catalogRequest=0; let cacheLoading=false; let cacheError=''; let cacheStatus=''; let cacheDatasetId=''; let cacheSeriesKey=''; let rawBarValue=1; let rawBarKind:BarKindValue='minute'; let rawCandleMode:CandleModeValue='standard'; let cachePageCount=0; let cacheTotal=0; let restoredWithoutData=false; let cacheRequest=0;
 let sweeps:Sweep[]=[]; let strategyJobs:StrategyJob[]=[]; let strategyError=''; let strategyLoading=false; let strategySweepId=''; let strategySearch=''; let strategyMetric='robustness'; let selectedRunJobId=''; let selectedHistoryJobId=''; let strategyBusy=false; let strategyActionError=''; let strategyPoll=0; let strategyPollBusy=false;
 let pineProgress:any[]=[]; let pineTopologySnapshot:TopologySnapshot|undefined; let pineSweepId=''; let pineTopologySourceId='';
	let pineSweepHistory:PineSweepHistory[]=[]; let pineHistorySelectionByStrategy:Record<string,string>={}; let pineHistoryNotice=''; let pineSweepContext:{time:number[];feeSchedule:FeeSchedule;dimensions:{parameter:ScriptSweepParameter;values:number[]}[];symbol:string;timeframe:string;barKind:string}|undefined;
 type LiveBar={ts_ns:string;open:number;high:number;low:number;close:number;volume?:number}; type ProviderSnapshot={connection_status:string;chart_freshness:string;contract:string;bar_kind:string;bar_value:number;bars:LiveBar[];fidelity:string;broker_source:string;observed_at:string|null;latest_bar_ts_ns:string|null}; let providerBars:LiveBar[]=[]; let providerError=''; let providerMeta=''; let providerStatus='ended'; let liveBars:LiveBar[]=[]; let liveError=''; let liveStatus='disconnected'; let liveUpdatedAt=0; let liveNow=Date.now(); let livePoll=0; let liveBusy=false; const liveEpoch=new RequestEpoch(); let liveAbort:AbortController|undefined;
 const rankMetrics=['robustness','net-pnl','gross-pnl','fees','max-drawdown','required-account-size','return-required','profit-factor','win-rate','trade-count','average-trade','average-giveback','largest-giveback','mfe-capture'];
 $: activeJob=strategyJobs.find(x=>x.status==='queued'||x.status==='running');
	$: selectedDataset=catalog.find(x=>x.id===cacheDatasetId);
 $: latestJob=[...strategyJobs].sort((a,b)=>b.updatedAt.localeCompare(a.updatedAt))[0];
 $: historyJobs=[...strategyJobs].filter(x=>['validate','run','rank','lua-validate','lua-run'].includes(x.operation)).sort((a,b)=>b.updatedAt.localeCompare(a.updatedAt));
 $: if(historyJobs.length&&!historyJobs.some(x=>x.id===selectedHistoryJobId)) selectedHistoryJobId=historyJobs[0].id;
 $: selectedHistoryJob=historyJobs.find(x=>x.id===selectedHistoryJobId);
 $: selectedSweep=sweeps.find(x=>x.id===strategySweepId);
	$: luaContextSpecId=selectedScriptStrategy?.contextSweepId;
	$: selectedLuaContextSweep=sweeps.find(x=>x.id===luaContextSpecId||x.sweepId===luaContextSpecId);
	$: selectedLuaContextSweepId=selectedLuaContextSweep?.sweepId??luaContextSpecId;
	$: feePresetOptions=Array.from(new Map(sweeps.flatMap(x=>x.feeSchedule?[[feeScheduleKey(x.feeSchedule),x.feeSchedule] as const]:[])).entries()).map(([id,feeSchedule])=>({id,feeSchedule}));
	$: selectedPineFeePreset=selectedScriptStrategy?.mode==='pine'?resolvePineFeePreset(selectedScriptStrategy.contextSweepId):undefined;
	$: selectedScriptSweepPlan=selectedScriptStrategy?buildScriptSweepPlan(selectedScriptStrategy):undefined;
	$: scriptSweepAvailable=!!selectedScriptSweepPlan?.dimensions.length&&!selectedScriptSweepPlan.error;
	$: selectedScriptSweepCount=selectedScriptSweepPlan?.dimensions.reduce((count,x)=>count*x.values.length,1)??0;
	$: pineResult=(()=>{try{return JSON.parse(pineOutput)}catch{return undefined}})();
 $: searchNeedle=strategySearch.trim().toLocaleLowerCase();
 $: filteredSweeps=searchNeedle?sweeps.filter(x=>`${x.name} ${x.sweepId} ${x.datasetViewId??''}`.toLocaleLowerCase().includes(searchNeedle)):sweeps;
 $: visibleMatches=filteredSweeps.slice(0,100);
 $: visibleSweeps=selectedSweep&&!visibleMatches.some(x=>x.id===selectedSweep.id)?[selectedSweep,...visibleMatches]:visibleMatches;
	$: completedRuns=selectedScriptStrategy?[]:strategyJobs.filter(x=>x.operation==='run'&&x.status==='complete'&&x.sweepId===selectedSweep?.sweepId).sort((a,b)=>b.updatedAt.localeCompare(a.updatedAt));
 $: if(completedRuns.length&&!completedRuns.some(x=>x.id===selectedRunJobId)) selectedRunJobId=completedRuns[0].id;
 $: selectedRun=completedRuns.find(x=>x.id===selectedRunJobId)??completedRuns[0];
 $: displayRun=selectedHistoryJob && (selectedHistoryJob.operation==='run'||selectedHistoryJob.operation==='lua-run') && selectedHistoryJob.status==='complete' ? selectedHistoryJob : selectedRun;
	$: activeTopologyJob=activeJob&&(activeJob.operation==='run'||activeJob.operation==='lua-run')?activeJob:undefined;
	$: completedTopologyJob=selectedScriptStrategy?.mode==='lua'?(selectedHistoryJob?.operation==='lua-run'&&selectedHistoryJob.status==='complete'&&selectedHistoryJob.sweepId===selectedLuaContextSweepId?selectedHistoryJob:[...strategyJobs].filter(job=>job.operation==='lua-run'&&job.status==='complete'&&job.sweepId===selectedLuaContextSweepId).sort((a,b)=>b.updatedAt.localeCompare(a.updatedAt))[0]):selectedHistoryJob&&(selectedHistoryJob.operation==='run'||selectedHistoryJob.operation==='lua-run')&&selectedHistoryJob.status==='complete'&&selectedHistoryJob.sweepId===selectedSweep?.sweepId?selectedHistoryJob:selectedRun;
	$: topologyJobId=selectedScriptStrategy?.mode==='pine'?undefined:activeTopologyJob?.id??completedTopologyJob?.id;
	$: selectedPineHistoryId=selectedScriptStrategy?.mode==='pine'?pineHistorySelectionByStrategy[selectedScriptStrategy.id]??'':'';
	$: selectedPineHistory=pineSweepHistory.find(item=>item.strategyId===selectedScriptStrategy?.id&&item.id===selectedPineHistoryId);
	$: displayedPineTopology=selectedScriptStrategy?.mode==='pine'?(selectedPineHistory?.snapshot??(pineTopologySourceId===selectedScriptStrategy.id?pineTopologySnapshot:undefined)):undefined;
	$: topologyAvailable=!!topologyJobId||(selectedScriptStrategy?.mode==='pine'&&!!displayedPineTopology);
 const strategyResultText=(job:StrategyJob)=>{const result=job.result as {output?:unknown}|undefined;return typeof result?.output==='string'?result.output:JSON.stringify(job.result,null,2)};
	function pineOutputSummary(){if(pineLastOperation==='validate')return 'Pine compiled successfully';try{const result=JSON.parse(pineOutput);if(result.sweep){const failed=(result.runs??[]).filter((run:any)=>run.status==='failed').length;return `${result.bars??0} bars · ${result.combinationCount??0} candidates · ${failed} failed · ${Number(result.executionMs??0).toFixed(1)} ms`}const summary=result.summary??{};const parts=[`${result.bars??0} bars`,`${result.tradeCount??0} trades`];if(summary.fees!==undefined)parts.push(`fees ${formatMoney(summary.fees,summary.feeCurrency)}`);if(summary.netProfit!==undefined)parts.push(`realized net ${formatMoney(summary.netProfit,summary.feeCurrency)}`);if(summary.openEntryFees>0&&summary.totalPnlAfterFees!==undefined)parts.push(`incl. open ${formatMoney(summary.totalPnlAfterFees,summary.feeCurrency)}`);if(result.executionMs!=null)parts.push(`${Number(result.executionMs).toFixed(1)} ms`);return parts.join(' · ')}catch{return pineOutput}}
	function pineParameterLabel(run:any){return Object.entries(run.parameters??{}).map(([name,value])=>`${name}=${String(value)}`).join(' · ')}
	function pineRunNet(run:any){const value=run.summary?.totalPnlAfterFees??run.summary?.netProfit;return typeof value==='number'&&Number.isFinite(value)?formatMoney(value,run.summary?.feeCurrency):'—'}
	function formatMoney(value:unknown,currency='USD'){const amount=Number(value);if(!Number.isFinite(amount))return String(value);try{return new Intl.NumberFormat(undefined,{style:'currency',currency,maximumFractionDigits:2}).format(amount)}catch{return `${amount.toFixed(2)} ${currency}`}}
	function feePerContractSide(schedule?:FeeSchedule){return schedule?schedule.commissionPerContract+schedule.exchangePerContract+schedule.clearingPerContract+schedule.regulatoryPerContract+schedule.miscPerContract:0}
	function feeScheduleKey(schedule:FeeSchedule){return JSON.stringify([schedule.name,schedule.currency,schedule.commissionPerContract,schedule.exchangePerContract,schedule.clearingPerContract,schedule.regulatoryPerContract,schedule.miscPerContract])}
	function resolvePineFeePreset(contextId:string){const selected=feePresetOptions.find(x=>x.id===contextId);if(selected)return selected;const legacySchedule=sweeps.find(x=>x.id===contextId)?.feeSchedule;return legacySchedule?feePresetOptions.find(x=>x.id===feeScheduleKey(legacySchedule)):undefined}
	function feePresetLabel(preset:FeePreset){const schedule=preset.feeSchedule;return `${schedule.name} · ${formatMoney(feePerContractSide(schedule),schedule.currency)}/contract/side`}
	function scriptParameterValues(parameter:ScriptSweepParameter){const start=Number(parameter.start),end=Number(parameter.end),step=Math.abs(Number(parameter.step));if(![start,end,step].every(Number.isFinite)||step<=0||(parameter.kind==='Int'&&![start,end,step].every(Number.isInteger)))return undefined;const direction=end>=start?1:-1;const values:number[]=[];for(let value=start,index=0;index<17;value=start+direction*step*++index){if(direction>0?value>end+step*1e-9:value<end-step*1e-9)break;values.push(parameter.kind==='Int'?Math.round(value):Number(value.toPrecision(12)))}return values.length?values:undefined}
	function buildScriptSweepPlan(script:ScriptStrategy){const dimensions=(script.sweepParameters??[]).filter(x=>x.enabled).map(parameter=>({parameter,values:scriptParameterValues(parameter)}));if(!dimensions.some(x=>(x.values?.length??0)>1))return {dimensions:[],error:'Add at least one input with multiple values.'};if(dimensions.some(x=>!x.values||x.values.length>16))return {dimensions:[],error:'Each input range must produce 1 to 16 valid values.'};const count=dimensions.reduce((total,x)=>total*(x.values?.length??0),1);if(count>32)return {dimensions:[],error:'Sweep ranges are limited to 32 combinations.'};return {dimensions:dimensions.map(x=>({parameter:x.parameter,values:x.values!})),error:''}}
	function pineTopologyFromRows(rows:any[],status='running'):TopologySnapshot|undefined{
		const dimensions=selectedScriptSweepPlan?.dimensions.filter(x=>x.parameter.kind!=='Lua')??[];
		if(!dimensions.length||!pineSweepId)return undefined;
		const axes=dimensions.map(({parameter,values})=>({path:parameter.name,values:[...values]}));
		let combinations:(number[])[]=[[]];for(const dimension of dimensions)combinations=combinations.flatMap(prefix=>dimension.values.map(value=>[...prefix,value]));
		const byIndex=new Map<number,any>(rows.map(row=>[Number(row.index),row]));
		const runs=combinations.map((values,runIndex)=>{
			const row=byIndex.get(runIndex);const failed=row?.status==='failed';const summary=row?.summary??{};
			const metric=(value:unknown):number|null=>typeof value==='number'&&Number.isFinite(value)?value:null;
			return {runIndex,runId:`${pineSweepId}:${runIndex}`,status:row?(failed?'failed':'completed'):'pending',skipped:false,parameters:Object.fromEntries(dimensions.map((dimension,index)=>[dimension.parameter.name,values[index]])),metrics:{grossPnl:metric(summary.grossPnlBeforeFees),netPnl:metric(summary.totalPnlAfterFees??summary.netProfit),fees:metric(summary.fees),maxDrawdown:metric(summary.maxDrawdownAfterFees??summary.maxDrawdownBeforePresetFees??summary.maxDrawdown),tradeCount:metric(row?.tradeCount),fillCount:null},error:typeof row?.error==='string'?row.error:null};
		});
		const completed=runs.filter(row=>row.status==='completed').length,failed=runs.filter(row=>row.status==='failed').length;
		return {sweepId:pineSweepId,status,axes,runs,counts:{planned:runs.length,completed,failed,skipped:0,pending:runs.length-completed-failed}};
	}
	function persistPineSweepHistory(record:PineSweepHistory){
		try{
			const next=[record,...pineSweepHistory.filter(item=>item.id!==record.id)].slice(0,PINE_HISTORY_MAX);
			while(next.length&&JSON.stringify(next).length>PINE_HISTORY_MAX_CHARS)next.pop();
			if(!next.some(item=>item.id===record.id)){pineHistoryNotice='Pine sweep summary could not be stored: browser history storage is full.';return}
			localStorage.setItem(PINE_HISTORY_KEY,JSON.stringify(next));pineSweepHistory=next;
			pineHistorySelectionByStrategy={...pineHistorySelectionByStrategy,[record.strategyId]:record.id};try{localStorage.setItem(PINE_HISTORY_SELECTION_KEY,JSON.stringify(pineHistorySelectionByStrategy))}catch{}
			pineHistoryNotice='Pine sweep summary stored in this browser.';
		}catch{pineHistoryNotice='Pine sweep summary could not be stored: browser history storage is full or unavailable.'}
	}
	function savePineSweepHistory(selected:ScriptStrategy,status:string){
		try{
			const snapshot=pineTopologySnapshot,context=pineSweepContext;
			if(!snapshot||!context)return;
			const timestamp=(value:number|undefined)=>{if(value===undefined||!Number.isFinite(value))return null;const date=new Date(value);return Number.isNaN(date.getTime())?String(value):date.toISOString()};
			const enabledRanges=context.dimensions.map(({parameter,values})=>({name:parameter.name,kind:parameter.kind,start:parameter.start,end:parameter.end,step:parameter.step,values:[...values]}));
			const record:PineSweepHistory={id:`${selected.id}:${snapshot.sweepId}`,strategyId:selected.id,strategyName:selected.name,source:selected.source,sweepId:snapshot.sweepId,storedAt:new Date().toISOString(),status,enabledRanges,snapshot,feeSchedule:context.feeSchedule,dataset:{symbol:context.symbol,timeframe:context.timeframe,barKind:context.barKind,barCount:context.time.length,startTime:timestamp(context.time[0]),endTime:timestamp(context.time.at(-1))}};
			persistPineSweepHistory(record);
		}catch{pineHistoryNotice='Pine sweep summary could not be stored: browser history storage is full or unavailable.'}
	}
	const isRecord=(value:unknown):value is Record<string,any>=>!!value&&typeof value==='object'&&!Array.isArray(value);
	const isNonEmptyString=(value:unknown):value is string=>typeof value==='string'&&value.trim().length>0;
	const isFiniteNumber=(value:unknown):value is number=>typeof value==='number'&&Number.isFinite(value);
	const isNullableMetric=(value:unknown)=>value===null||isFiniteNumber(value);
	function isFeeSchedule(value:unknown):value is FeeSchedule{return isRecord(value)&&isNonEmptyString(value.name)&&isNonEmptyString(value.currency)&&['commissionPerContract','exchangePerContract','clearingPerContract','regulatoryPerContract','miscPerContract'].every(key=>isFiniteNumber(value[key])&&value[key]>=0)}
	function isTopologySnapshot(value:unknown):value is TopologySnapshot{
		if(!isRecord(value)||!isNonEmptyString(value.sweepId)||!isNonEmptyString(value.status)||!Array.isArray(value.axes)||!Array.isArray(value.runs)||!isRecord(value.counts))return false;
		const axesValid=value.axes.every((axis:any)=>isRecord(axis)&&isNonEmptyString(axis.path)&&Array.isArray(axis.values)&&axis.values.every((item:unknown)=>item===null||typeof item==='string'||typeof item==='boolean'||isFiniteNumber(item)));
		const metricNames=['grossPnl','netPnl','fees','maxDrawdown','tradeCount','fillCount'];
		const runsValid=value.runs.every((run:any)=>isRecord(run)&&Number.isInteger(run.runIndex)&&run.runIndex>=0&&isNonEmptyString(run.runId)&&isNonEmptyString(run.status)&&typeof run.skipped==='boolean'&&isRecord(run.parameters)&&Object.values(run.parameters).every((item:unknown)=>item===null||typeof item==='string'||typeof item==='boolean'||isFiniteNumber(item))&&isRecord(run.metrics)&&metricNames.every(key=>isNullableMetric(run.metrics[key]))&&['tradeCount','fillCount'].every(key=>run.metrics[key]===null||(Number.isInteger(run.metrics[key])&&run.metrics[key]>=0))&&(run.error===null||typeof run.error==='string'));
		const countNames=['planned','completed','failed','skipped','pending'];
		const countsValid=countNames.every(key=>Number.isInteger(value.counts[key])&&value.counts[key]>=0);
		return axesValid&&runsValid&&countsValid;
	}
	function isPineSweepHistory(value:unknown):value is PineSweepHistory{
		if(!isRecord(value)||!['id','strategyId','strategyName','source','sweepId','storedAt','status'].every(key=>isNonEmptyString(value[key])))return false;
		if(!Array.isArray(value.enabledRanges)||!value.enabledRanges.every((range:any)=>isRecord(range)&&isNonEmptyString(range.name)&&isNonEmptyString(range.kind)&&typeof range.start==='string'&&typeof range.end==='string'&&typeof range.step==='string'&&Array.isArray(range.values)&&range.values.every((item:unknown)=>typeof item==='string'||isFiniteNumber(item))))return false;
		if(!isTopologySnapshot(value.snapshot)||!isFeeSchedule(value.feeSchedule)||!isRecord(value.dataset))return false;
		const dataset=value.dataset;
		return isNonEmptyString(dataset.symbol)&&isNonEmptyString(dataset.timeframe)&&isNonEmptyString(dataset.barKind)&&Number.isInteger(dataset.barCount)&&dataset.barCount>=0&&(dataset.startTime===null||typeof dataset.startTime==='string')&&(dataset.endTime===null||typeof dataset.endTime==='string');
	}
	function loadPineSweepHistory(){
		try{
			const raw=localStorage.getItem(PINE_HISTORY_KEY)||'[]';
			if(raw.length>PINE_HISTORY_MAX_CHARS){pineSweepHistory=[];pineHistoryNotice='Some stored Pine summaries could not be restored because browser history storage is full.'}
			else{
				const value=JSON.parse(raw);const valid=Array.isArray(value)?value.filter(isPineSweepHistory):[];
				pineSweepHistory=[];for(const item of valid.slice(0,PINE_HISTORY_MAX)){const next=[...pineSweepHistory,item];if(JSON.stringify(next).length>PINE_HISTORY_MAX_CHARS){pineHistoryNotice='Some stored Pine summaries could not be restored because browser history storage is full.';break}pineSweepHistory=next}
			}
		}catch{pineSweepHistory=[]}
		try{const selected=JSON.parse(localStorage.getItem(PINE_HISTORY_SELECTION_KEY)||'{}');if(selected&&typeof selected==='object'&&!Array.isArray(selected))pineHistorySelectionByStrategy=Object.fromEntries(Object.entries(selected).filter(([strategyId,id])=>typeof strategyId==='string'&&typeof id==='string'&&pineSweepHistory.some(item=>item.strategyId===strategyId&&item.id===id))) as Record<string,string>}catch{pineHistorySelectionByStrategy={}}
	}
	function scriptDefaultParameters(script:ScriptStrategy){return Object.fromEntries((script.sweepParameters??[]).filter(x=>x.kind==='Lua'&&Number.isFinite(Number(x.defaultValue))).map(x=>[x.name,Number(x.defaultValue)]))}
 const rawTicksKey='raw_ticks';
 const seriesKey=(x:Series)=>`${x.input}:${x.bar_type.kind}:${x.bar_type.value}:${x.candle_mode}`;
 const seriesLabel=(x:Series,value=x.bar_type.value)=>`${x.input==='raw_ticks'?'Raw ticks':'Server bars'} · ${value} ${x.bar_type.kind}${value===1?'':'s'} · ${x.candle_mode==='standard'?'OHLC':'Heikin Ashi'}`;
	const rawCandleFor=(kind:BarKindValue,mode:CandleModeValue):CandleModeValue=>kind==='range'?'standard':mode;
	$: storedSeries=selectedDataset?.series.filter(x=>x.input==='server_bars')??[];
	$: hasRawTicks=selectedDataset?.series.some(x=>x.input==='raw_ticks')??false;
	$: rawTicksSelected=cacheSeriesKey===rawTicksKey;
	$: rawSizeLabel=rawBarKind==='minute'?'Minutes per bar':rawBarKind==='second'?'Seconds per bar':rawBarKind==='tick'?'Ticks per bar':rawBarKind==='volume'?'Volume per bar':'Range per bar';
 const epoch=(v:string):number|null=>{const n=Number(v);if(Number.isFinite(n)&&n>0&&n<1e10)return Math.floor(n);const d=Date.parse(v);return Number.isNaN(d)?null:Math.floor(d/1000)};
 $: candles=source==='Live engine'?liveBars.map((b,i)=>({time:i as UTCTimestamp,open:b.open,high:b.high,low:b.low,close:b.close,volume:b.volume})):source==='Provider snapshot'?providerBars.map((b,i)=>({time:i as UTCTimestamp,open:b.open,high:b.high,low:b.low,close:b.close,volume:b.volume})):heikin?raw.reduce<Candle[]>((out,c)=>{const close=(c.open+c.high+c.low+c.close)/4;const previous=out[out.length-1];const open=previous?(previous.open+previous.close)/2:(c.open+c.close)/2;out.push({time:c.time,open,close,high:Math.max(c.high,open,close),low:Math.min(c.low,open,close),volume:c.volume});return out},[]):raw;
 $: liveStale=!liveUpdatedAt||liveNow-liveUpdatedAt>15_000;
 function nsLabel(value:string){const ns=BigInt(value);if(ns<0n)return value;const seconds=ns/1_000_000_000n;if(seconds>8_640_000_000_000n)return value;return new Date(Number(seconds)*1000).toISOString().slice(0,19)+'.'+String(ns%1_000_000_000n).padStart(9,'0')+'Z'}
 function showProviderSnapshot(event:CustomEvent<ProviderSnapshot>){if(source!=='Provider snapshot')return;const snap=event.detail;providerBars=providerSnapshotBars(snap.bars);const labels=new Map<number,string>();providerBars.forEach((b,i)=>labels.set(i,nsLabel(b.ts_ns)));chartTimestampLabels=labels;providerError='';providerStatus='connected';providerMeta=`${snap.broker_source} · ${snap.fidelity} · freshness unknown${snap.observed_at?` · observed ${snap.observed_at}`:''} · latest ns ${snap.latest_bar_ts_ns??providerBars.at(-1)?.ts_ns??'not reported'}`;symbol=snap.contract;timeframe=`${snap.bar_value} ${snap.bar_kind} · provider stream`;barType=`Provider ${snap.bar_kind} bars`}
 function showProviderState(event:CustomEvent<{status:string;error?:string}>){providerStatus=event.detail.status;providerError=event.detail.error??''}
 function invalidateLive(){liveEpoch.invalidate();liveAbort?.abort();liveAbort=undefined;liveBusy=false}
 async function refreshLive(){if(source!=='Live engine'||liveBusy)return;const generation=liveEpoch.capture();liveBusy=true;const controller=new AbortController();liveAbort=controller;const timeout=window.setTimeout(()=>controller.abort(),3500);try{const response=await fetch('/api/live-market',{cache:'no-store',signal:controller.signal});const body=await response.json();if(!liveEpoch.isCurrent(generation)||source!=='Live engine')return;if(!response.ok)throw new Error(typeof body.error==='string'?body.error:`Live market request failed (${response.status}).`);if(body.source!=='engine_market_snapshot'||!Array.isArray(body.bars))throw new Error('The live market API returned an invalid snapshot.');const next:LiveBar[]=[];const labels=new Map<number,string>();for(const b of body.bars){if(typeof b.ts_ns!=='string'||! /^-?\d+$/.test(b.ts_ns)||![b.open,b.high,b.low,b.close].every(Number.isFinite)||b.high<b.low)throw new Error('The engine snapshot contains an invalid bar.');labels.set(next.length,nsLabel(b.ts_ns));next.push(b)}liveBars=next;chartTimestampLabels=labels;liveStatus='connected';liveError='';liveUpdatedAt=Date.now();liveNow=liveUpdatedAt;symbol=body.contract??'Live engine market';timeframe='Live engine snapshot';barType='Engine market bars'}catch(e){if(liveEpoch.isCurrent(generation)&&source==='Live engine'){liveStatus='disconnected';liveError=e instanceof Error?e.message:'Unable to read live market data.'}}finally{window.clearTimeout(timeout);if(liveEpoch.isCurrent(generation)){if(liveAbort===controller)liveAbort=undefined;liveBusy=false}}}
 function chooseLive(){invalidateLive();cacheRequest++;cacheLoading=false;raw=[];liveBars=[];liveError='';liveUpdatedAt=0;source='Live engine';void refreshLive()}
 function sourceChanged(){if(source!=='Stored cache')catalogRequest++;if(source!=='Provider snapshot')closeProviderDialog();if(source==='Live engine')chooseLive();else if(source==='Stored cache')void selectCacheSource();else if(source==='Provider snapshot'){invalidateLive();cacheRequest++;raw=[];liveBars=[];providerBars=[];providerError='';providerStatus='ended';openProviderDialog()}else{invalidateLive();cacheRequest++;cacheLoading=false;raw=[];liveBars=[];cacheError='';cacheStatus='';restoredWithoutData=false}}
 function openProviderDialog(){if(providerDialog&&!providerDialog.open)providerDialog.showModal()}
 function closeProviderDialog(){if(providerDialog?.open)providerDialog.close()}
 function ingest(file:File){chartTimestampLabels=new Map();cacheRequest++;cacheLoading=false;restoredWithoutData=false;source='Upload CSV';cacheStatus='';cacheError='';csvError='';csvName=file.name;Papa.parse<Record<string,string>>(file,{header:true,skipEmptyLines:true,complete:({data,meta})=>{const hs=meta.fields??[];const col=(names:string[])=>hs.find(x=>names.includes(x.trim().toLowerCase()));const t=col(['time','timestamp','datetime','date']),o=col(['open']),h=col(['high']),l=col(['low']),c=col(['close']),v=col(['volume','vol']);if(!t||!o||!h||!l||!c){csvError='CSV needs timestamp/date plus open, high, low and close columns.';raw=[];return}const rows=new Map<number,Candle>();let duplicates=0;for(const r of data){const time=epoch(r[t]??''),open=Number(r[o]),high=Number(r[h]),low=Number(r[l]),close=Number(r[c]),volume=v?Number(r[v]):undefined;if(time===null||![open,high,low,close].every(Number.isFinite)||high<low)continue;if(rows.has(time)){duplicates++;continue}rows.set(time,{time:time as UTCTimestamp,open,high,low,close,volume:volume!==undefined&&Number.isFinite(volume)?volume:undefined})}raw=[...rows.values()].sort((a,b)=>Number(a.time)-Number(b.time));if(duplicates){raw=[];csvError=`${duplicates} CSV row${duplicates===1?'':'s'} share a chart timestamp. The chart requires unique second-level timestamps, so this file was not charted.`}else if(!raw.length)csvError='No valid OHLC rows found in this file.';else symbol=file.name.replace(/\.[^.]+$/,'').toUpperCase()},error:e=>csvError=e.message})}
 async function readJson<T>(response:Response):Promise<T>{const body=await response.text();let parsed:unknown;try{parsed=JSON.parse(body)}catch{throw new Error('The chart cache bridge returned invalid JSON.')}if(!response.ok){const message=(parsed as {error?:unknown})?.error;throw new Error(typeof message==='string'?message:`Chart cache request failed (${response.status}).`)}return parsed as T}
 async function readStrategyJson<T>(response:Response):Promise<T>{const body=await response.text();let parsed:unknown;try{parsed=JSON.parse(body)}catch{throw new Error('The local strategy API returned invalid JSON.')}if(!response.ok){const message=(parsed as {error?:unknown})?.error;throw new Error(typeof message==='string'?message:`Strategy request failed (${response.status}).`)}return parsed as T}
 async function refreshStrategy(){strategyLoading=true;try{const result=await readStrategyJson<StrategyCatalog>(await fetch('/api/strategy',{cache:'no-store'}));sweeps=result.sweeps??[];strategyJobs=result.jobs??[];if(!sweeps.some(x=>x.id===strategySweepId))strategySweepId='';strategyError=''}catch(e){strategyError=e instanceof Error?e.message:'Unable to read native sweep specs.'}finally{strategyLoading=false}}
 async function submitStrategy(operation:'validate'|'run'|'rank'){strategyActionError='';if(!strategySweepId){strategyActionError='Select an existing native sweep spec first.';return}const source=selectedRun;if(operation==='rank'&&!source){strategyActionError='Ranking requires a completed replay from this sweep.';return}strategyBusy=true;try{const body={operation,sweepId:strategySweepId,...(operation==='rank'?{sourceJobId:source!.id,metric:strategyMetric}:{})};const job=await readStrategyJson<StrategyJob>(await fetch('/api/strategy',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)}));strategyJobs=[job,...strategyJobs.filter(x=>x.id!==job.id)]}catch(e){strategyActionError=e instanceof Error?e.message:'Unable to submit native strategy job.'}finally{strategyBusy=false}}
 async function pollStrategy(){const current=activeJob;if(!current||strategyPollBusy)return;strategyPollBusy=true;try{const job=await readStrategyJson<StrategyJob>(await fetch(`/api/strategy/jobs/${encodeURIComponent(current.id)}`,{cache:'no-store'}));strategyJobs=[job,...strategyJobs.filter(x=>x.id!==job.id)]}catch(e){strategyActionError=e instanceof Error?e.message:'Unable to read strategy job status.'}finally{strategyPollBusy=false}}
 async function cancelStrategy(){const current=activeJob;if(!current)return;strategyBusy=true;strategyActionError='';try{const job=await readStrategyJson<StrategyJob>(await fetch(`/api/strategy/jobs/${encodeURIComponent(current.id)}`,{method:'DELETE'}));strategyJobs=[job,...strategyJobs.filter(x=>x.id!==job.id)]}catch(e){strategyActionError=e instanceof Error?e.message:'Unable to cancel strategy job.'}finally{strategyBusy=false}}
	async function submitLua(operation:'lua-validate'|'lua-run',sweep=false){
		strategyActionError='';const selected=selectedScriptStrategy;
		if(!selected||selected.mode!=='lua'){strategyActionError='Select a saved Lua strategy first.';return}
		if(!selected.contextSweepId){strategyActionError='Choose a Native replay preset as the Lua data and account context.';return}
		const plan=buildScriptSweepPlan(selected);
		if(sweep&&(!plan.dimensions.length||plan.error)){strategyActionError=plan.error||'Configure a Lua sweep first.';return}
		strategyBusy=true;
		try{const body={operation,sweepId:selected.contextSweepId,luaSource:selected.source,luaParameters:scriptDefaultParameters(selected),...(sweep?{luaSweepParameters:plan.dimensions.filter(x=>x.parameter.kind==='Lua').map(x=>({name:x.parameter.name,values:x.values}))}:{})};const job=await readStrategyJson<StrategyJob>(await fetch('/api/strategy/lua',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body)}));strategyJobs=[job,...strategyJobs.filter(x=>x.id!==job.id)]}
		catch(e){strategyActionError=e instanceof Error?e.message:'Unable to submit Lua replay.'}
		finally{strategyBusy=false}
	}
	function selectedPineBars(){
		if(!candles.length)throw new Error('Load chart bars before running Pine.');
		if(candles.length>50000)throw new Error('Pine runs are limited to 50,000 chart bars.');
		let lastTime=-Infinity;
		const time=candles.map((bar)=>{
			const label=chartTimestampLabels.get(Number(bar.time));
			const value=label?Date.parse(label):Number(bar.time)*1000;
			if(!Number.isSafeInteger(value)||value<=lastTime)throw new Error('Pine needs unique, increasing bar timestamps at millisecond precision. Select a time-based series or data with millisecond-separated bars.');
			lastTime=value;return value;
		});
		return {open:candles.map(x=>x.open),high:candles.map(x=>x.high),low:candles.map(x=>x.low),close:candles.map(x=>x.close),volume:candles.map(x=>Number.isFinite(x.volume)?x.volume!:Number.NaN),time};
	}
	async function runPine(operation:'validate'|'run'|'sweep'){
		const selected=selectedScriptStrategy;
		if(!selected||selected.mode!=='pine'){pineError='Select a saved Pine strategy first.';return}
		if((operation==='run'||operation==='sweep')&&!selectedPineFeePreset){pineError='Choose a fee schedule preset before running Pine.';return}
		if(operation==='sweep'&&(!selectedScriptSweepPlan?.dimensions.length||selectedScriptSweepPlan.error)){pineError=selectedScriptSweepPlan?.error||'Configure Pine sweep inputs first.';return}
		pineError='';pineOutput='';pineLastOperation=operation;pineBusy=true;pineProgress=[];
		if(operation==='sweep'){
			pineHistoryNotice='';selectPineHistory('');pineSweepContext=undefined;
			pineSweepId=`pine:${selected.id}:${Date.now()}`;
			pineTopologySourceId=selected.id;
			pineTopologySnapshot=pineTopologyFromRows([], 'running');
			const dimensions=selectedScriptSweepPlan?.dimensions??[];
			pineSweepContext={time:candles.map(bar=>{const label=chartTimestampLabels.get(Number(bar.time));return label?Date.parse(label):Number(bar.time)*1000}),feeSchedule:selectedPineFeePreset!.feeSchedule,dimensions,symbol,timeframe,barKind:barType};
		}
		let worker:Worker|undefined;let timeout=0;
		try{
			const bars=operation==='run'||operation==='sweep'?selectedPineBars():undefined;
			const feeSchedule=operation==='run'||operation==='sweep'?selectedPineFeePreset?.feeSchedule??null:null;
			const sweepDimensions=operation==='sweep'?selectedScriptSweepPlan!.dimensions.filter(x=>x.parameter.kind!=='Lua').map(x=>({id:x.parameter.inputId!,kind:x.parameter.kind,name:x.parameter.name,values:x.values})):undefined;
			worker=new Worker('/pinewasm/strategy-worker.js',{type:'module'});
			const result=await new Promise<any>((resolve,reject)=>{
				timeout=window.setTimeout(()=>{worker?.terminate();reject(new Error('PineWASM exceeded the 30 second worker limit and was stopped.'))},30000);
				worker!.onmessage=(event:MessageEvent)=>{
					const message=event.data;
					if(message?.sweepProgress){
						const row=message.run;
						if(row&&Number.isInteger(row.index)){
							pineProgress=[...pineProgress.filter(item=>item.index!==row.index),row].sort((a,b)=>a.index-b.index);
							pineTopologySnapshot=pineTopologyFromRows(pineProgress,'running');
						}
						return;
					}
					resolve(message);
				};
				worker!.onerror=(event:ErrorEvent)=>reject(new Error(event.message||'PineWASM worker failed to load.'));
				worker!.postMessage({operation,source:selected.source,bars,feeSchedule,sweepDimensions});
			});
			if(!result?.ok){pineError=result?.error||'Pine compilation failed.';if(operation==='sweep'){pineTopologySnapshot=pineTopologyFromRows(pineProgress,'failed');savePineSweepHistory(selected,'failed')}const details={diagnostics:result?.diagnostics,runtimeErrors:result?.runtimeErrors};if(details.diagnostics?.length||details.runtimeErrors?.length)pineOutput=JSON.stringify(details,(_key,value)=>typeof value==='bigint'?value.toString():value,2);return}
			if(operation==='sweep'&&result.sweep){pineProgress=Array.isArray(result.runs)?result.runs:pineProgress;pineTopologySnapshot=pineTopologyFromRows(pineProgress,'complete');savePineSweepHistory(selected,'complete')}
			pineOutput=JSON.stringify(result,(_key,value)=>typeof value==='bigint'?value.toString():value,2);
		}catch(e){pineError=e instanceof Error?e.message:'Unable to run PineWASM strategy.';if(operation==='sweep'){pineTopologySnapshot=pineTopologyFromRows(pineProgress,'failed');savePineSweepHistory(selected,'failed')}}
		finally{window.clearTimeout(timeout);worker?.terminate();pineBusy=false}
	}
	async function openTools(view:'new'|'load'='new'){strategyBuilderView=view;showTools=true;await tick();if(toolsDialog&&!toolsDialog.open)toolsDialog.showModal()}
	function chooseNativeStrategy(sweep:Sweep){if(pineBusy)return;selectedScriptStrategy=undefined;pineError='';pineOutput='';strategySweepId=sweep.id;closeTools()}
	function chooseScriptStrategy(script:ScriptStrategy){if(pineBusy)return;if(selectedScriptStrategy?.id!==script.id){pineProgress=[];pineTopologySnapshot=undefined;pineSweepId='';pineTopologySourceId=''}if(script.mode==='pine'){const storedId=pineHistorySelectionByStrategy[script.id];const valid=storedId&&pineSweepHistory.some(item=>item.strategyId===script.id&&item.id===storedId);if(!valid){const newest=pineSweepHistory.find(item=>item.strategyId===script.id);pineHistorySelectionByStrategy={...pineHistorySelectionByStrategy,[script.id]:newest?.id??''};try{localStorage.setItem(PINE_HISTORY_SELECTION_KEY,JSON.stringify(pineHistorySelectionByStrategy))}catch{}}}selectedScriptStrategy=script;pineError='';pineOutput='';if(script.mode==='lua')strategySweepId=script.contextSweepId;closeTools()}
	async function useCreatedNativeStrategy(sweep:Sweep){await refreshStrategy();selectedScriptStrategy=undefined;strategySweepId=sweep.id;pineError='';pineOutput='';closeTools()}
	function setScriptContext(contextId:string){if(selectedScriptStrategy){const selected=selectedScriptStrategy;const updated={...selected,contextSweepId:contextId};selectedScriptStrategy=updated;try{const key='midas.strategy-scripts.v1';const stored=JSON.parse(localStorage.getItem(key)||'[]');if(Array.isArray(stored))localStorage.setItem(key,JSON.stringify(stored.map((item)=>item?.id===selected.id?updated:item)))}catch{/* The current selection remains usable even when browser storage is unavailable. */}}}
	async function discoverCache(){const requestId=++catalogRequest;catalogError='';try{const response=await fetchStoredCachePage(fetch,'/api/chart-cache',()=>requestId===catalogRequest);if(requestId!==catalogRequest||!response)return;const result=await readJson<Catalog>(response);if(requestId!==catalogRequest)return;catalog=result.datasets??[];catalogWarnings=result.warnings??[];if(!catalog.some(d=>d.id===cacheDatasetId)){cacheDatasetId=catalog[0]?.id??''}syncSeries(cacheDatasetId)}catch(e){if(requestId===catalogRequest){catalog=[];catalogError=e instanceof Error?e.message:'Unable to read stored chart datasets.'}}}
	function rawSeriesFor(d:Dataset|undefined,value=rawBarValue):Series|undefined{const mode=rawCandleFor(rawBarKind,rawCandleMode);if(!d?.series.some(x=>x.input==='raw_ticks'&&x.bar_type.kind===rawBarKind&&x.candle_mode===mode))return undefined;return {input:'raw_ticks',bar_type:{kind:rawBarKind,value},candle_mode:mode}}
	function ensureRawDefaults(d=catalog.find(x=>x.id===cacheDatasetId)){const first=d?.series.find(x=>x.input==='raw_ticks');if(!first)return;if(rawBarKind==='range')rawCandleMode='standard';const mode=rawCandleFor(rawBarKind,rawCandleMode);if(!d!.series.some(x=>x.input==='raw_ticks'&&x.bar_type.kind===rawBarKind&&x.candle_mode===mode)){rawBarKind=first.bar_type.kind;rawCandleMode=first.candle_mode}}
	function syncSeries(datasetId=cacheDatasetId){const d=catalog.find(x=>x.id===datasetId);if(!d){cacheSeriesKey='';return}if(cacheSeriesKey===rawTicksKey&&d.series.some(x=>x.input==='raw_ticks')){ensureRawDefaults(d);return}if(!d.series.some(x=>seriesKey(x)===cacheSeriesKey))cacheSeriesKey=d.series[0]?seriesKey(d.series[0]):''}
	function datasetChanged(event:Event){const datasetId=(event.currentTarget as HTMLSelectElement).value;cacheDatasetId=datasetId;syncSeries(datasetId);const d=catalog.find(x=>x.id===datasetId);if(cacheSeriesKey===rawTicksKey)ensureRawDefaults(d);else{const selected=d?.series.find(x=>seriesKey(x)===cacheSeriesKey);if(selected)rawBarValue=selected.bar_type.value}void loadCache(datasetId,cacheSeriesKey)}
	function seriesChanged(event:Event){const selectedKey=(event.currentTarget as HTMLSelectElement).value;cacheSeriesKey=selectedKey;if(selectedKey===rawTicksKey)ensureRawDefaults();else{const selected=catalog.find(x=>x.id===cacheDatasetId)?.series.find(x=>seriesKey(x)===selectedKey);if(selected)rawBarValue=selected.bar_type.value}void loadCache(cacheDatasetId,selectedKey)}
	function rawValueChanged(event:Event){const value=Number((event.currentTarget as HTMLInputElement).value);rawBarValue=value;void loadCache(cacheDatasetId,cacheSeriesKey,value)}
	function rawKindChanged(event:Event){rawBarKind=(event.currentTarget as HTMLSelectElement).value as BarKindValue;if(rawBarKind==='range')rawCandleMode='standard';void loadCache(cacheDatasetId,rawTicksKey)}
	function rawCandleChanged(event:Event){rawCandleMode=(event.currentTarget as HTMLSelectElement).value as CandleModeValue;if(rawBarKind==='range')rawCandleMode='standard';void loadCache(cacheDatasetId,rawTicksKey)}
 async function selectCacheSource(){invalidateLive();const requestId=++cacheRequest;raw=[];cacheError='';cacheStatus='';restoredWithoutData=false;await discoverCache();if(requestId===cacheRequest&&source==='Stored cache'&&cacheDatasetId)await loadCache()}
	async function loadCache(datasetId=cacheDatasetId,selectedSeriesKey=cacheSeriesKey,rawValue=rawBarValue){const requestId=++cacheRequest;const d=catalog.find(x=>x.id===datasetId);const s=selectedSeriesKey===rawTicksKey?rawSeriesFor(d,rawValue):d?.series.find(x=>seriesKey(x)===selectedSeriesKey);if(!d||!s){raw=[];cacheLoading=false;return}const requestedValue=s.input==='raw_ticks'?rawValue:s.bar_type.value;if(!Number.isInteger(requestedValue)||requestedValue<1||requestedValue>1_000_000){raw=[];cacheError='Raw bar value must be a whole number from 1 to 1,000,000.';cacheLoading=false;return}restoredWithoutData=false;source='Stored cache';cacheLoading=true;cacheError='';csvError='';csvName='';cacheStatus='';raw=[];cachePageCount=0;cacheTotal=0;try{const kind=s.bar_type.kind;const params=new URLSearchParams({input:s.input==='raw_ticks'?'raw-ticks':'server-bars',bar_kind:kind,bar_value:String(requestedValue),chart_mode:s.candle_mode==='standard'?'ohlc':'heikin-ashi',offset:'0',limit:'5000'});let offset=0;const bars:Candle[]=[];const timestampLabels=new Map<number,string>();let lastTimestampNs:bigint|undefined;let expectedTotal:number|undefined;const maxBars=50_000;while(expectedTotal===undefined||offset<expectedTotal){params.set('offset',String(offset));const url=`/api/chart-cache/${encodeURIComponent(d.id)}?${params}`;const response=await fetchStoredCachePage(fetch,url,()=>requestId===cacheRequest);if(requestId!==cacheRequest)return;if(!response) return;const body=await response.text();let page:CachePage;try{page=JSON.parse(body) as CachePage}catch{throw new Error('The chart cache bridge returned invalid JSON.')}if(!response.ok){const message=(page as unknown as {error?:unknown}).error;throw new Error(typeof message==='string'?message:`Chart cache request failed (${response.status}).`)}const responseSeries=page.series;const matchesRequestedSeries=responseSeries?.input===s.input&&responseSeries.bar_type.kind===kind&&responseSeries.bar_type.value===requestedValue&&responseSeries.candle_mode===s.candle_mode;if(page.dataset_id!==d.id||page.source_status!==(s.input==='raw_ticks'?'stored_raw_ticks':'stored_cache')||!matchesRequestedSeries)throw new Error('The response did not confirm the selected stored-cache dataset provenance and requested series.');if(page.total<0||page.bars.length>5000)throw new Error('The chart cache page contains invalid pagination metadata.');if(expectedTotal===undefined){expectedTotal=page.total;if(expectedTotal>maxBars)throw new Error(`This series contains ${expectedTotal.toLocaleString()} bars. Automatic chart loading is limited to ${maxBars.toLocaleString()} bars; choose a smaller series when one is available.`)}if(page.total!==expectedTotal||page.offset!==offset||!page.bars.length&&offset<expectedTotal)throw new Error('The chart cache returned inconsistent pages.');
 for(let i=0;i<page.bars.length;i++){const rawNs=page.bars[i].timestamp_ns;if(typeof rawNs!=='string'||! /^-?\d+$/.test(rawNs))throw new Error('The chart cache returned a timestamp without the exact string contract.');const ns=BigInt(rawNs);const seconds=ns/1_000_000_000n;if(ns<0n||seconds>BigInt(Number.MAX_SAFE_INTEGER)||seconds<BigInt(Number.MIN_SAFE_INTEGER))throw new Error('A stored timestamp is outside the chart’s supported UTC range.');if(lastTimestampNs!==undefined&&ns<lastTimestampNs)throw new Error('Stored bars are not in timestamp order.');lastTimestampNs=ns;const index=bars.length;const {open,high,low,close,volume}=page.bars[i];if(![open,high,low,close].every(Number.isFinite)||high<low)throw new Error('A stored bar contains invalid OHLC values.');const iso=new Date(Number(seconds)*1000).toISOString().slice(0,19)+'.'+String(ns%1_000_000_000n).padStart(9,'0')+'Z';timestampLabels.set(index,iso);bars.push({time:index as UTCTimestamp,open,high,low,close,volume:typeof volume==='number'&&Number.isFinite(volume)?volume:undefined})}offset+=page.bars.length;cachePageCount++;cacheTotal=expectedTotal}
 if(requestId!==cacheRequest)return;chartTimestampLabels=timestampLabels;raw=bars;symbol=d.instrument.symbol??d.display_name;timeframe=`${s.input==='raw_ticks'?'Raw ticks':'Server bars'} · ${requestedValue} ${kind}${requestedValue===1?'':'s'} · ${s.candle_mode==='standard'?'OHLC':'Heikin Ashi'}`;barType=`${kind} bars`;heikin=false;cacheStatus=`${s.input==='raw_ticks'?'Stored raw ticks':'Stored server bars'} · ${d.provider} ${d.environment} · ${cachePageCount} page${cachePageCount===1?'':'s'} · ${bars.length.toLocaleString()} of ${cacheTotal.toLocaleString()} bars · equal spacing by bar sequence; labels show original UTC timestamp`;if(!bars.length)cacheStatus+=' · no bars in this series'}catch(e){if(requestId===cacheRequest){raw=[];cacheError=e instanceof Error?e.message:'Unable to load stored bars.'}}finally{if(requestId===cacheRequest)cacheLoading=false}}
 function draw(){if(!chartEl)return;if(!candles.length){chart?.remove();chart=undefined;candleSeries=undefined;chartSource='';return;}if(chart&&chartSource===source&&candleSeries){candleSeries.setData(candles);return;}chart?.remove();chart=undefined;candleSeries=undefined;chartSource=source;const stored=(source==='Stored cache'||source==='Live engine'||source==='Provider snapshot')&&chartTimestampLabels.size>0;const labels=[...chartTimestampLabels.values()];const years=new Set(labels.map(label=>label.slice(0,4)));const minuteCounts=new Map<string,number>();for(const label of labels){const minute=label.slice(0,16);minuteCounts.set(minute,(minuteCounts.get(minute)??0)+1)}const showYear=years.size>1;const showSeconds=labels.some(label=>label.slice(17,19)!=='00'||label.slice(20,29)!=='000000000')||[...minuteCounts.values()].some(count=>count>1);const axisTimeLabel=(label:string)=>`${showYear?label.slice(0,10):label.slice(5,10)} ${label.slice(11,16)}${showSeconds?`:${label.slice(17,19)}`:''}`;const behavior=new (defaultHorzScaleBehavior())();chart=createChartEx(chartEl,behavior,({autoSize:true,layout:{background:{type:ColorType.Solid,color:'#f8f6f0'},textColor:'#817b6f',fontFamily:'Inter, sans-serif'},grid:{vertLines:{color:'#efede6'},horzLines:{color:'#efede6'}},rightPriceScale:{borderColor:'#e5e1d7'},timeScale:{borderColor:'#e5e1d7',timeVisible:true,tickMarkFormatter:(time:any)=>{if(!stored)return null;const exact=chartTimestampLabels.get(Number(time));return exact?axisTimeLabel(exact):String(time)}},localization:{timeFormatter:(time:any)=>stored?(chartTimestampLabels.get(Number(time))??String(time)):new Date(Number(time)*1000).toISOString()},crosshair:{vertLine:{color:'#bf984b',labelBackgroundColor:'#836629'},horzLine:{color:'#bf984b',labelBackgroundColor:'#836629'}}} as any)) as IChartApi;candleSeries=chart.addSeries(CandlestickSeries,{upColor:'#648471',downColor:'#bc7461',borderUpColor:'#648471',borderDownColor:'#bc7461',wickUpColor:'#648471',wickDownColor:'#bc7461'});candleSeries.setData(candles);chart.timeScale().fitContent()}
 function loadFile(e:Event){const f=(e.currentTarget as HTMLInputElement).files?.[0];if(f)ingest(f)}
 function closeTools(){if(toolsDialog?.open)toolsDialog.close();showTools=false}
 async function openAnalysis(){showAnalysis=true;await tick();if(analysisDialog&&!analysisDialog.open)analysisDialog.showModal()}
 async function openTopology(){topologyMounted=true;showTopology=true;await tick();if(topologyDialog&&!topologyDialog.open)topologyDialog.showModal()}
	async function selectView(view:AppView){if(view==='train')trainMounted=true;if(activeView===view)return;activeView=view;showResultsMenu=false;if(view==='backtest'){await tick();chart?.applyOptions({})}}
	async function toggleResultsPanel(){if(activeView!=='backtest')await selectView('backtest');showResultsMenu=!showResultsMenu}
	function handleAppShortcut(event:KeyboardEvent){if(!(event.metaKey||event.ctrlKey)||!event.altKey||event.shiftKey||event.isComposing||document.querySelector('dialog[open]'))return;const target=event.target;if(target instanceof HTMLElement&&(target.isContentEditable||target.closest('input,textarea,select,[contenteditable]:not([contenteditable="false"]),[role="textbox"]')))return;if(event.code==='Digit1'){event.preventDefault();void selectView('backtest')}else if(event.code==='Digit2'){event.preventDefault();void selectView('train')}}
	function selectPineHistory(value:string){const strategyId=selectedScriptStrategy?.id;if(!strategyId)return;pineHistorySelectionByStrategy={...pineHistorySelectionByStrategy,[strategyId]:value};try{localStorage.setItem(PINE_HISTORY_SELECTION_KEY,JSON.stringify(pineHistorySelectionByStrategy))}catch{}}
 async function openReplayCandidate(jobId:string,runId:string){selectedHistoryJobId=jobId;selectedReplayRunId=runId;showTopology=false;topologyDialog?.close();await openAnalysis()}
 function closeAnalysis(){if(analysisDialog?.open)analysisDialog.close();showAnalysis=false}
 function save(){saved=[{id:Date.now(),name:configName.trim()||'Untitled workspace',symbol,timeframe,barType,strategy,ha:heikin,updated:new Date().toLocaleDateString()},...saved];localStorage.setItem('midas-research-configs',JSON.stringify(saved));toast='Workspace saved on this device';setTimeout(()=>toast='',2200)}
 function restore(x:Saved){invalidateLive();source='Upload CSV';liveBars=[];liveError='';liveUpdatedAt=0;chartTimestampLabels=new Map();cacheRequest++;cacheLoading=false;configName=x.name;symbol=x.symbol;timeframe=x.timeframe;barType=x.barType;strategy=x.strategy;heikin=x.ha;raw=[];csvName='';cacheStatus='';cacheError='';restoredWithoutData=true;toast='Loaded settings; data must be selected again';setTimeout(()=>toast='',2600)}
 function removeSaved(id:number){saved=saved.filter(x=>x.id!==id);localStorage.setItem('midas-research-configs',JSON.stringify(saved))}
	 onMount(()=>{try{saved=JSON.parse(localStorage.getItem('midas-research-configs')||'[]')}catch{saved=[]}loadPineSweepHistory();void discoverCache();void refreshStrategy();strategyPoll=window.setInterval(()=>{if(activeJob)void pollStrategy()},1300);livePoll=window.setInterval(()=>{liveNow=Date.now();if(source==='Live engine')void refreshLive()},2000);const ro=new ResizeObserver(()=>chart?.applyOptions({}));if(chartEl)ro.observe(chartEl);window.addEventListener('keydown',handleAppShortcut);return()=>{window.removeEventListener('keydown',handleAppShortcut);window.clearInterval(strategyPoll);window.clearInterval(livePoll);invalidateLive();ro.disconnect();chart?.remove()}}); $: if(chartEl && candles) draw();
</script>
<div class="shell">
	<aside class="rail" aria-label="Main navigation">
		<a class="brand" href="/" aria-label="Midas home"><span class="brand-mark">M</span><span>MIDAS</span></a>
		<nav class="rail-nav" aria-label="Workspace destinations">
			<button class="rail-link" class:selected={activeView==='backtest'} type="button" aria-label="Backtest" aria-current={activeView==='backtest'?'page':undefined} title="Backtest · Ctrl/Cmd+Alt+1" onclick={()=>void selectView('backtest')}><BarChart3 size={18}/></button>
			<button class="rail-link" class:selected={activeView==='train'} type="button" aria-label="Train model" aria-current={activeView==='train'?'page':undefined} title="Train model · Ctrl/Cmd+Alt+2" onclick={()=>void selectView('train')}><Activity size={18}/></button>
			<button class="rail-link" class:selected={showAnalysis} type="button" aria-label="Open results analysis" aria-pressed={showAnalysis} title="Results" disabled={!displayRun&&!historyJobs.length} onclick={()=>void openAnalysis()}><FolderOpen size={18}/></button>
		</nav>
		<div class="rail-bottom"><button class="rail-results" type="button" aria-label="Open results side menu" aria-expanded={showResultsMenu} title="Results panel" onclick={() => showResultsMenu = !showResultsMenu}><BarChart3 size={16}/></button><div class="avatar">MN</div></div>
	</aside>
	<main class="main" id="workspace">
		<div class="content">
			<section class="train-view app-view" class:is-active={activeView==='train'} aria-hidden={activeView!=='train'} aria-label="Model training">
				{#if trainMounted}<div class="training-host"><TrainingWorkspace active={activeView === 'train'} /></div>{/if}
			</section>
			<div class="backtest-view app-view" class:is-active={activeView==='backtest'} aria-hidden={activeView!=='backtest'}>
			{#if showSaved}<section class="saved"><div class="saved-head"><div><b>Saved workspaces</b><p>Stored in this browser on this device.</p></div><button class="icon" aria-label="Close" onclick={()=>showSaved=false}>×</button></div>{#if !saved.length}<div class="empty-saved">No saved workspaces yet. Save this setup to return later.</div>{:else}{#each saved as x}<div class="saved-item"><button class="saved-name" onclick={()=>restore(x)}><b>{x.name}</b><span>{x.symbol} · {x.timeframe} · {x.strategy}</span></button><small>{x.updated}</small><button class="icon" aria-label="Delete saved workspace" onclick={()=>removeSaved(x.id)}><Trash2 size={15}/></button></div>{/each}{/if}</section>{/if}

		<div class="workspace-layout" class:has-active-job={!!activeJob} class:show-results-menu={showResultsMenu}>
		<div class="grid workspace-grid">
	<section class="panel chart-panel">
		<div class="chart-head">
			<div class="chart-heading">
				<div class="kicker">MARKET VIEW</div>
				<div class="instrument">
					<strong>{symbol === '—' ? 'No instrument selected' : symbol}</strong>
					<span class="pill">{source === 'Live engine' ? (liveBars.length ? `${liveBars.length.toLocaleString()} bars` : liveBusy ? 'Connecting…' : 'Awaiting live data') : source === 'Provider snapshot' ? (providerBars.length ? `${providerBars.length.toLocaleString()} bars` : 'Awaiting provider snapshot') : raw.length ? `${raw.length.toLocaleString()} bars` : cacheLoading ? 'Loading…' : 'Awaiting data'}</span>
				</div>
			</div>
			<div class="chart-tools market-actions">
				<label class="compact-control source-control">
					<span>Source</span>
					<select bind:value={source} aria-label="Market data source" onchange={sourceChanged}>
						<option value="Upload CSV">CSV upload</option>
						<option value="Stored cache">Stored data</option>
						<option value="Live engine">Live engine</option>
						<option value="Provider snapshot">Provider stream</option>
					</select>
				</label>
				{#if source === 'Upload CSV'}
					<label class="btn secondary upload-control"><Upload size={14}/>{csvName || 'Upload CSV'}<input type="file" accept=".csv,text/csv" onchange={loadFile}/></label>
				{:else if source === 'Live engine'}
					<button class="btn secondary" type="button" onclick={() => void refreshLive()} disabled={liveBusy}><RefreshCw size={13}/>Refresh</button>
				{:else if source === 'Provider snapshot'}
					<button class="btn secondary" type="button" onclick={openProviderDialog}>Provider controls</button>
				{/if}
				<button class="btn secondary save-compact" type="button" aria-label="Save current workspace" title="Save current workspace" onclick={save}><Bookmark size={14}/>Save</button>
				<button class="btn secondary saved-trigger" type="button" onclick={() => showSaved = !showSaved}>Saved <span class="count">{saved.length}</span></button>
			</div>
		</div>
		<div class="market-toolbar">
			{#if source === 'Stored cache'}
				<label class="compact-control dataset-control">
					<span>Instrument / dataset</span>
					<select bind:value={cacheDatasetId} aria-label="Stored dataset" disabled={cacheLoading || !catalog.length} onchange={datasetChanged}>
						<option value="">{catalogError ? 'Catalog unavailable' : catalog.length ? 'Choose a dataset' : 'No stored datasets found'}</option>
						{#each catalog as d}
							<option value={d.id}>{d.instrument.symbol ?? d.instrument.name ?? d.display_name} · {d.display_name} · {d.source_status}</option>
						{/each}
					</select>
				</label>
				{#if selectedDataset}
					<label class="compact-control series-control">
						<span>Series</span>
						<select bind:value={cacheSeriesKey} aria-label="Available stored series" disabled={cacheLoading} onchange={seriesChanged}>
							{#each storedSeries as item (seriesKey(item))}
								<option value={seriesKey(item)}>{seriesLabel(item)}</option>
							{/each}
							{#if hasRawTicks}<option value={rawTicksKey}>Raw ticks · aggregate bars</option>{/if}
						</select>
					</label>
				{/if}
				{#if rawTicksSelected}
					<label class="compact-control bar-kind-control">
						<span>Bar type</span>
						<select value={rawBarKind} aria-label="Raw tick bar type" disabled={cacheLoading} onchange={rawKindChanged}>
							<option value="minute">Minute</option>
							<option value="second">Seconds</option>
							<option value="tick">Ticks</option>
							<option value="volume">Volume</option>
							<option value="range">Range</option>
						</select>
					</label>
					<label class="compact-control raw-value-control"><span>{rawSizeLabel}</span><input class="raw-value" type="number" min="1" max="1000000" step="1" bind:value={rawBarValue} aria-label="Raw bar size" disabled={cacheLoading} onchange={rawValueChanged}/></label>
					<label class="compact-control candle-control">
						<span>Candle</span>
						<select value={rawCandleMode} aria-label="Raw tick candle mode" disabled={cacheLoading || rawBarKind === 'range'} onchange={rawCandleChanged}>
							<option value="standard">Standard OHLC</option>
							<option value="heikin_ashi">Heikin Ashi</option>
						</select>
					</label>
				{/if}
				<div class="market-note">{#if cacheLoading}Loading stored bars…{:else if cacheError}<span class="error">{cacheError}</span>{:else if catalogError}<span class="error">{catalogError}</span>{:else if catalogWarnings.length}<span>{catalogWarnings.length} cache catalog warning{catalogWarnings.length === 1 ? '' : 's'}.</span>{:else}<span>{rawTicksSelected ? 'Bars are aggregated from stored raw ticks for the selected type and size.' : 'Choose an instrument and its stored bar series.'}</span>{/if}</div>
			{:else if source === 'Upload CSV'}
				<label class="compact-control symbol-control"><span>Instrument</span><input bind:value={symbol} aria-label="Instrument symbol" placeholder="e.g. ES" maxlength="24" /></label>
				<label class="compact-control transform-control"><span>Price transform</span><select bind:value={heikin} aria-label="Price transform"><option value={false}>Standard OHLC</option><option value={true}>Heikin Ashi</option></select></label>
				{#if csvError}<div class="market-note error" role="status">{csvError}</div>{:else}<div class="market-note">{csvName ? 'CSV bars are loaded locally.' : 'Choose a CSV with timestamp and OHLC columns.'}</div>{/if}
			{:else if source === 'Provider snapshot'}
				<div class="market-note provider-note"><span>{providerStatus === 'connected' ? `${providerBars.length.toLocaleString()} bars · freshness unknown` : `Provider stream · ${providerStatus}`}{providerError ? ` · ${providerError}` : ''}</span></div>
			{:else}
				<div class="market-note engine-note"><Activity size={14}/><span>{liveError || (liveBars.length ? `Engine snapshot · ${liveBars.length.toLocaleString()} bars · broker freshness unknown` : 'Reads the currently subscribed engine chart. It sends no commands and does not simulate data.')}</span></div>
			{/if}
		</div>
		<div class="chart-meta">
			<i class:offline={source === 'Live engine' && liveStatus !== 'connected'}></i>
			<b>{source === 'Live engine' ? `Live engine · ${liveStatus}` : source === 'Provider snapshot' ? `Provider stream · ${providerStatus}` : barType}</b>
			<span>·</span>
			{source === 'Provider snapshot' ? `${providerMeta}${providerError ? ` · ${providerError}` : ''}` : source === 'Live engine' ? `Broker: not reported · Chart freshness: unknown · ${liveUpdatedAt ? `Observer updated ${Math.max(0, Math.floor((liveNow - liveUpdatedAt) / 1000))}s ago${liveStale ? ' · stale' : ''}` : 'No successful observer response'}${liveError ? ` · ${liveError}` : ''}` : source === 'Stored cache' ? cacheStatus || 'Stored cache series' : csvName || 'Upload OHLC data to inspect bars'}
		</div>
		<div class="chart-stage" bind:this={chartEl}>
			{#if source === 'Live engine' ? !liveBars.length : source === 'Provider snapshot' ? !providerBars.length : !raw.length}
				<div class="chart-empty">
					<div class="empty-icon"><BarChart3 size={23}/></div>
					<strong>{source === 'Live engine' ? (liveBusy ? 'Connecting to engine…' : liveError ? 'Live market unavailable' : 'Waiting for engine market snapshot') : source === 'Provider snapshot' ? providerStatus === 'connecting' ? 'Connecting to provider…' : providerError ? 'Provider market unavailable' : 'Start the provider stream' : cacheLoading ? 'Loading stored bars…' : cacheError ? 'Stored bars unavailable' : restoredWithoutData ? 'Workspace settings restored' : 'Your chart will appear here'}</strong>
					<span>{source === 'Provider snapshot' ? 'Use Provider controls above to start the stream. Provider authentication occurs only after that explicit request.' : source === 'Live engine' ? (liveError || 'The observer reads the already subscribed engine market snapshot. It sends no commands and does not simulate data.') : cacheError || csvError || (restoredWithoutData ? 'Saved workspaces keep settings only. Select a data source and dataset or reload the CSV.' : source === 'Stored cache' ? 'Choose an available stored dataset and series above. No sample market data is shown.' : 'Upload your own OHLC data from the chart toolbar. No sample market data is shown.')}</span>
				</div>
			{/if}
		</div>
		<div class="chart-foot"><span><i></i>{source === 'Provider snapshot' ? (providerBars.length ? `Provider stream · ${providerStatus} · freshness unknown` : `Provider stream ${providerStatus}`) : source === 'Live engine' ? (liveBars.length ? `Engine snapshot · ${liveStale ? 'stale' : 'observer current'} · broker freshness unknown` : liveStatus === 'connected' ? 'Engine connected · no bars in snapshot' : 'Engine disconnected') : raw.length ? (source === 'Stored cache' ? 'Stored cache bars' : 'CSV loaded locally') : cacheLoading ? 'Reading stored cache' : cacheError ? 'Stored cache error' : 'No bars loaded'}</span><span><a href="https://www.tradingview.com/" target="_blank" rel="noreferrer">Lightweight Charts™ by TradingView</a></span></div>
	</section>
		<section class="panel setup strategy-dock" aria-label="Strategy">
		<header class="dock-header">
				<div class="dock-title"><div class="kicker">OFFLINE REPLAY</div><h2>Strategy</h2></div>
				<div class="dock-actions"><button class="btn secondary dock-editor" type="button" onclick={() => openTools('new')}><Plus size={13}/><span>New</span></button><button class="btn secondary dock-editor" type="button" onclick={() => openTools('load')}><FolderOpen size={13}/><span>Load</span></button></div>
		</header>
		<div class="dock-body">
			{#if selectedScriptStrategy}
				<div class="strategy-controls script-controls">
					<div class="script-summary"><strong>{selectedScriptStrategy.name}</strong><small>{selectedScriptStrategy.mode === 'lua' ? 'Lua · native replay' : 'Pine · WebAssembly'}</small></div>
					{#if selectedScriptStrategy.mode === 'lua'}
						<select class="strategy-spec" value={selectedScriptStrategy.contextSweepId} aria-label="Lua replay data preset" disabled={strategyLoading || !!activeJob} onchange={(event) => setScriptContext((event.currentTarget as HTMLSelectElement).value)}>
							<option value="">Choose replay preset</option>{#each sweeps as item (item.id)}<option value={item.id}>{item.name} · {item.sweepId}</option>{/each}
						</select>
						{:else}
							<select class="strategy-spec" value={selectedPineFeePreset?.id ?? ''} aria-label="Pine commission fee preset" disabled={strategyLoading || !!activeJob} onchange={(event) => setScriptContext((event.currentTarget as HTMLSelectElement).value)}>
								<option value="">Choose fee schedule preset</option>{#each feePresetOptions as item (item.id)}<option value={item.id}>{feePresetLabel(item)}</option>{/each}
							</select>
						{/if}
						<div class="strategy-actions"><button class="btn secondary" type="button" onclick={() => selectedScriptStrategy?.mode === 'lua' ? submitLua('lua-validate') : runPine('validate')} disabled={strategyBusy || pineBusy || !!activeJob}><Activity size={14}/>{selectedScriptStrategy.mode === 'lua' ? 'Validate' : 'Compile'}</button><button class="btn primary" type="button" onclick={() => selectedScriptStrategy?.mode === 'lua' ? submitLua('lua-run') : runPine('run')} disabled={strategyBusy || pineBusy || !!activeJob || (selectedScriptStrategy.mode === 'lua' ? !selectedScriptStrategy.contextSweepId : !candles.length || !selectedPineFeePreset)}><Play size={14} fill="currentColor"/>{selectedScriptStrategy.mode === 'lua' ? 'Run replay' : 'Run WASM'}</button>{#if scriptSweepAvailable}<button class="btn secondary" type="button" onclick={() => selectedScriptStrategy?.mode === 'lua' ? submitLua('lua-run', true) : runPine('sweep')} disabled={strategyBusy || pineBusy || !!activeJob || (selectedScriptStrategy.mode === 'lua' ? !selectedScriptStrategy.contextSweepId : !candles.length || !selectedPineFeePreset)}>Sweep {selectedScriptSweepCount}</button>{/if}</div>
				</div>
					<div class="dock-context">{selectedScriptStrategy.filename}{#if selectedScriptStrategy.mode === 'pine'} · Chart bars {candles.length.toLocaleString()} · {selectedPineFeePreset ? `Fees: ${feePresetLabel(selectedPineFeePreset)}` : 'Choose a fee preset'}{/if} · <button class="inline-link" type="button" onclick={() => openTools('load')}>Change strategy</button>{pineError ? ` · ${pineError}` : pineOutput ? ` · ${pineOutputSummary()}` : ''}</div>
			{:else if strategySweepId}
				<div class="strategy-controls">
					<input class="strategy-search" type="search" bind:value={strategySearch} placeholder="Search specs…" aria-label="Search native sweep specs" disabled={strategyLoading || !sweeps.length || !!activeJob}/>
					<select class="strategy-spec" bind:value={strategySweepId} aria-label="Existing native sweep spec" disabled={strategyLoading || !sweeps.length || !!activeJob} onchange={() => { selectedScriptStrategy = undefined; }}>
						<option value="">{strategyLoading ? 'Loading native specs…' : searchNeedle && !filteredSweeps.length ? 'No matching specs' : sweeps.length ? 'Select a native sweep spec' : 'No supported native specs found'}</option>
						{#each visibleSweeps as item (item.id)}<option value={item.id}>{item.name} · {item.nativeStrategy ?? 'Native'} · {item.sweepId}{item.id === strategySweepId && !filteredSweeps.some(x => x.id === item.id) && searchNeedle ? ' · current selection' : ''}</option>{/each}
					</select>
					<div class="strategy-actions"><button class="btn secondary" type="button" onclick={() => submitStrategy('validate')} disabled={strategyBusy || !!activeJob || !strategySweepId}><Activity size={14}/>Validate</button><button class="btn primary" type="button" onclick={() => submitStrategy('run')} disabled={strategyBusy || !!activeJob || !strategySweepId}><Play size={14} fill="currentColor"/>Run replay</button></div>
				</div>
				{#if !activeJob && searchNeedle}<div class="dock-context">{filteredSweeps.length.toLocaleString()} matching specs{filteredSweeps.length > 100 ? ' · showing first 100' : ''}{selectedSweep ? ` · Selected: ${selectedSweep.name}` : ''}</div>{:else if !activeJob && selectedSweep}<div class="dock-context">{selectedSweep.name} · dataset view {selectedSweep.datasetViewId ?? 'not reported'} · runs use the spec’s configured dataset.</div>{/if}
			{:else}
				<div class="strategy-empty-state"><p>Start with <strong>New</strong> to build a Native, Lua, or Pine strategy. Choose <strong>Load</strong> for saved scripts or existing native replay specs.</p><small>{strategyLoading ? 'Loading strategy catalog…' : sweeps.length ? `${sweeps.length.toLocaleString()} native replay specs available under Load` : 'No native replay specs found'}</small></div>
			{/if}
				{#if activeJob}<div class="dock-progress"><div class="dock-progress-head"><b>{activeJob.operation === 'run' || activeJob.operation === 'lua-run' ? 'Replay' : activeJob.operation === 'validate' || activeJob.operation === 'lua-validate' ? 'Validation' : 'Ranking'} {activeJob.status}</b><button class="btn danger" type="button" onclick={cancelStrategy} disabled={strategyBusy}>Cancel</button></div><ReplayJobProgress compact progress={activeJob.progress} jobStatus={activeJob.status} jobError={activeJob.error}/></div>{/if}
				{#if strategyError || strategyActionError}<small class="error dock-error">{strategyActionError || strategyError}</small>{/if}
		</div>
	</section>
		</div>
		<aside class="panel results-sidebar" aria-label="Results side menu">
			<header class="results-sidebar-head">
				<div><div class="kicker">BACKTEST OUTPUT</div><h2>Results</h2></div>
				<button class="icon results-close" type="button" aria-label="Close results side menu" onclick={() => showResultsMenu = false}>×</button>
			</header>
			<div class="results-sidebar-body">
				{#if selectedRun}
					<label class="side-label" for="selected-run">Completed run</label>
					<select id="selected-run" class="side-select" bind:value={selectedRunJobId} aria-label="Completed strategy run">{#each completedRuns as run (run.id)}<option value={run.id}>{run.sweepId} · {new Date(run.updatedAt).toLocaleString()} · {run.id.slice(0, 8)}</option>{/each}</select>
					<label class="side-label" for="rank-metric">Ranking metric</label>
					<select id="rank-metric" class="side-select" bind:value={strategyMetric} aria-label="Ranking metric">{#each rankMetrics as metric}<option value={metric}>{metric}</option>{/each}</select>
					<button class="btn secondary side-action" type="button" onclick={() => submitStrategy('rank')} disabled={strategyBusy || !!activeJob}><BarChart3 size={14}/>Rank selected run</button>
				{:else}
					<div class="empty-panel">Completed runs for the selected strategy will appear here.</div>
				{/if}
				{#if selectedScriptStrategy?.mode === 'pine' && (pineOutput || pineError)}<section class="pine-result-panel"><div class="kicker">PINE · WEBASSEMBLY</div>{#if pineError}<p class="error">{pineError}</p>{/if}{#if pineHistoryNotice}<small class="pine-history-notice">{pineHistoryNotice}</small>{/if}{#if pineOutput}{#if pineResult?.sweep}<div class="pine-sweep-table"><table><thead><tr><th>Inputs</th><th>Status</th><th>Net after fees</th><th>Trades</th><th>Time</th></tr></thead><tbody>{#each pineResult.runs as run (run.index)}<tr><td>{pineParameterLabel(run)}</td><td>{run.status ?? 'complete'}{#if run.error}<small>{run.error}</small>{/if}</td><td>{pineRunNet(run)}</td><td>{run.tradeCount ?? '—'}</td><td>{Number(run.executionMs ?? 0).toFixed(1)} ms</td></tr>{/each}</tbody></table></div><details class="pine-json"><summary>Raw candidate data</summary><pre>{pineOutput}</pre></details>{:else}<pre>{pineOutput}</pre>{/if}{/if}</section>{/if}
				{#if strategyActionError}<small class="error">{strategyActionError}</small>{/if}
				{#if activeJob}<div class="side-job"><span>{activeJob.operation === 'run' || activeJob.operation === 'lua-run' ? 'Replay' : activeJob.operation === 'validate' || activeJob.operation === 'lua-validate' ? 'Validation' : 'Ranking'}</span><b>{activeJob.status}</b></div>{/if}
				<button class="btn secondary side-action" type="button" onclick={openTopology} disabled={!topologyAvailable}><BarChart3 size={14}/>Sweep topology</button>
				<button class="btn secondary side-action" type="button" onclick={openAnalysis} disabled={!displayRun && !historyJobs.length}><BarChart3 size={14}/>Job history and analysis{#if historyJobs.length}<span class="count">{historyJobs.length}</span>{/if}</button>
			</div>
		</aside>
		</div>
			</div>
		</div>
	</main>
	<nav class="mobile-nav" aria-label="Main navigation">
		<button class="mobile-nav-link" class:selected={activeView==='backtest'} type="button" aria-label="Backtest" aria-current={activeView==='backtest'?'page':undefined} title="Backtest · Ctrl/Cmd+Alt+1" onclick={()=>void selectView('backtest')}><BarChart3 size={19}/><span>Backtest</span></button>
		<button class="mobile-nav-link" class:selected={activeView==='train'} type="button" aria-label="Train model" aria-current={activeView==='train'?'page':undefined} title="Train model · Ctrl/Cmd+Alt+2" onclick={()=>void selectView('train')}><Activity size={19}/><span>Train</span></button>
		<button class="mobile-nav-link" class:selected={showAnalysis} type="button" aria-label="Results" aria-pressed={showAnalysis} title="Results" disabled={!displayRun&&!historyJobs.length} onclick={()=>void openAnalysis()}><FolderOpen size={19}/><span>Results</span></button>
		<button class="mobile-nav-link" class:selected={showResultsMenu} type="button" aria-label="More replay tools" aria-expanded={showResultsMenu} title="More replay tools" onclick={()=>void toggleResultsPanel()}><ChevronDown size={19}/><span>More</span></button>
	</nav>
	<dialog bind:this={providerDialog} class="modal-card provider-card" aria-labelledby="provider-title">
		<header class="modal-head"><div><div class="kicker">MARKET SOURCE</div><h2 id="provider-title">Provider stream controls</h2></div><button class="icon modal-close" type="button" aria-label="Close provider controls" onclick={closeProviderDialog}>×</button></header>
		<div class="modal-body">{#if source === 'Provider snapshot'}<StandaloneMarketSource on:snapshot={showProviderSnapshot} on:state={showProviderState}/>{/if}</div>
	</dialog>
	<dialog bind:this={topologyDialog} class="modal-card topology-card" aria-labelledby="topology-title" onclose={() => { showTopology = false; topologyMounted = false; }}>
		<header class="modal-head"><div><div class="kicker">SWEEP CANDIDATES</div><h2 id="topology-title">Sweep topology</h2></div><button class="icon modal-close" type="button" aria-label="Close sweep topology" onclick={() => topologyDialog?.close()}>×</button></header>
		{#if topologyMounted}
			{#if selectedScriptStrategy?.mode==='pine'}
				<div class="pine-history-picker"><label for="pine-history-select">Pine sweep view</label><select id="pine-history-select" value={selectedPineHistoryId} onchange={(event)=>selectPineHistory((event.currentTarget as HTMLSelectElement).value)}><option value="">Current / live sweep</option>{#each pineSweepHistory.filter(item=>item.strategyId===selectedScriptStrategy?.id) as item (item.id)}<option value={item.id}>{new Date(item.storedAt).toLocaleString()} · {item.status} · {item.snapshot.counts.planned} candidates</option>{/each}</select>
					{#if selectedPineHistory}<small>{selectedPineHistory.dataset.symbol} · {selectedPineHistory.dataset.timeframe} · {selectedPineHistory.dataset.barKind} · {selectedPineHistory.dataset.barCount.toLocaleString()} bars · {selectedPineHistory.dataset.startTime??'start unavailable'} – {selectedPineHistory.dataset.endTime??'end unavailable'} · Fees: {selectedPineHistory.feeSchedule.name}</small>{:else if pineHistoryNotice}<small>{pineHistoryNotice}</small>{:else}<small>Current view follows the active Pine sweep. Completed summaries are stored in this browser.</small>{/if}
				</div>
			{/if}
			<div class="topology-body"><SweepTopology3D jobId={topologyJobId} snapshot={displayedPineTopology} onOpenReplay={openReplayCandidate}/></div>
		{/if}
	</dialog>
	{#if showTools}
			<dialog bind:this={toolsDialog} class="modal-card tools-card" aria-labelledby="tools-title" onclose={() => showTools = false}>
				<header class="modal-head"><div><div class="kicker">STRATEGY WORKSPACE</div><h2 id="tools-title">Strategy builder</h2></div><button class="icon modal-close" type="button" aria-label="Close strategy builder" onclick={closeTools}>×</button></header>
				<div class="modal-body tools-body"><StrategyBuilder view={strategyBuilderView} {sweeps} onNativeCreated={(created)=>void useCreatedNativeStrategy(created)} onNativeSelected={chooseNativeStrategy} onScriptSelected={chooseScriptStrategy}/><div class="save-row"><input aria-label="Workspace name" bind:value={configName}/><button class="btn secondary" onclick={save}><Bookmark size={14}/> Save workspace</button></div></div>
			</dialog>
	{/if}
	{#if showAnalysis}
			<dialog bind:this={analysisDialog} class="modal-card analysis-card" aria-labelledby="analysis-title" onclose={() => showAnalysis = false}>
				<header class="modal-head"><div><div class="kicker">REPLAY OUTPUT</div><h2 id="analysis-title">Job history and analysis</h2></div><button class="icon modal-close" type="button" aria-label="Close analysis" onclick={closeAnalysis}>×</button></header>
				<div class="modal-body">{#if historyJobs.length}<div class="label">Persisted job history · {historyJobs.length.toLocaleString()} available</div><div class="select-box"><select bind:value={selectedHistoryJobId} onchange={() => selectedReplayRunId = ''} aria-label="Persisted validation, replay or ranking job">{#each historyJobs as job (job.id)}<option value={job.id}>{job.operation} · {job.status} · {job.sweepId} · {new Date(job.updatedAt).toLocaleString()} · {job.id.slice(0,8)}</option>{/each}</select><ChevronDown size={13}/></div>{/if}{#if selectedHistoryJob}<div class="strategy-result"><div class="result-head"><b>{selectedHistoryJob.operation} job</b><span class="job-state {selectedHistoryJob.status}">{selectedHistoryJob.status}</span></div><small>{selectedHistoryJob.sweepId} · {new Date(selectedHistoryJob.updatedAt).toLocaleString()} · {selectedHistoryJob.id}</small>{#if selectedHistoryJob.error}<pre class="job-error">{selectedHistoryJob.error}</pre>{:else if selectedHistoryJob.result}<pre>{strategyResultText(selectedHistoryJob)}</pre>{:else if selectedHistoryJob.progress}<pre>{JSON.stringify(selectedHistoryJob.progress,null,2)}</pre>{/if}</div>{/if}{#if selectedHistoryJob?.operation==='rank' && selectedHistoryJob.status==='complete'}<StrategyCandidateImport jobId={selectedHistoryJob.id}/>{/if}{#if displayRun}<section class="panel replay-results"><div class="kicker">REPLAY ANALYSIS</div><h2>Strategy results</h2><ReplayResults jobId={displayRun.id} initialRunId={selectedReplayRunId}/>{#if displayRun.operation==='run'||(displayRun.operation==='lua-run'&&(displayRun.sweepParameterCount??0)>=1)}<SweepHeatmap jobId={displayRun.id}/>{/if}</section>{/if}</div>
			</dialog>
	{/if}
	{#if toast}<div class="toast">{toast}</div>{/if}
</div>

<style>
:global(:root) { --mobile-nav-row: 58px; --mobile-nav-total: calc(var(--mobile-nav-row) + env(safe-area-inset-bottom, 0px)); }
:global(html), :global(body), :global(#svelte) { width: 100%; height: 100%; overflow: hidden; }
:global(*) { box-sizing: border-box; }
:global(body) { min-width: 320px; margin: 0; background: #f4f2ec; color: #282921; font-family: 'DM Sans', sans-serif; font-size: 13px; }
:global(button), :global(input), :global(select) { font: inherit; }
:global(button) { cursor: pointer; }
.shell { width: 100%; height: 100vh; height: 100dvh; min-height: 0; display: flex; overflow: hidden; }
.rail { width: 58px; flex: 0 0 58px; display: flex; flex-direction: column; align-items: center; gap: 30px; padding: 12px 0; background: #242920; color: #d8d9ce; }
.brand { display: flex; flex-direction: column; align-items: center; gap: 7px; color: #f0eee6; text-decoration: none; font: 700 9px Manrope, sans-serif; letter-spacing: .16em; }
.brand-mark { width: 30px; height: 30px; display: grid; place-items: center; border-radius: 9px; background: #bb984f; color: #242920; font: 800 16px Manrope, sans-serif; }
.rail-nav { width: 100%; display: flex; flex-direction: column; align-items: center; gap: 7px; }
.rail-link { position: relative; width: 38px; height: 38px; display: grid; place-items: center; border: 1px solid transparent; border-radius: 10px; background: transparent; color: #aeb2a6; transition: color .16s ease, background .16s ease, border-color .16s ease, transform .16s ease; }
.rail-link:hover:not(:disabled) { transform: translateY(-1px); color: #f3ead5; background: #33392e; }
.rail-link.selected { border-color: #55594b; background: #383e33; color: #e5c879; box-shadow: inset 3px 0 #bb984f; }
.rail-link:disabled { cursor: not-allowed; opacity: .42; }
.rail-link:focus-visible, .mobile-nav-link:focus-visible { outline: 2px solid #d8bd76; outline-offset: 2px; }
.rail-bottom { display: flex; flex-direction: column; align-items: center; gap: 12px; margin-top: auto; }
.rail-results { display: none; width: 32px; height: 32px; place-items: center; border: 1px solid #55594f; border-radius: 8px; background: transparent; color: #d8d9ce; }
.rail-results:hover, .rail-results[aria-expanded="true"] { border-color: #bb984f; color: #e4c986; }
.avatar { width: 29px; height: 29px; display: grid; place-items: center; border-radius: 50%; background: #d7d1c1; color: #4c4d42; font: 700 10px Manrope, sans-serif; }
.main { min-width: 0; height: 100%; flex: 1; display: flex; flex-direction: column; overflow: hidden; }
.content { position: relative; width: 100%; max-width: none; height: 100%; min-height: 0; flex: 1; margin: 0; padding: 8px; overflow: hidden; }
.app-view:not(.is-active) { display: none; }
.backtest-view.is-active { height: 100%; min-height: 0; animation: view-enter .18s ease both; }
.train-view.is-active { position: absolute; inset: 8px; display: flex; min-width: 0; min-height: 0; overflow: hidden; overscroll-behavior: contain; border: 1px solid #e8e5dc; border-radius: 13px; background: radial-gradient(ellipse at 80% 0%, #fffdf7 0%, #fbfaf7 50%, #f4f2ec 100%); animation: view-enter .18s ease both; }
.training-host { width: 100%; height: 100%; min-width: 0; min-height: 0; padding: 12px; }
.mobile-nav { display: none; }
@keyframes view-enter { from { opacity: 0; transform: translateY(4px); } to { opacity: 1; transform: translateY(0); } }
.grid { display: grid; }
.workspace-layout { position: relative; width: 100%; height: 100%; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) 286px; gap: 8px; overflow: hidden; }
.workspace-grid { width: 100%; height: 100%; min-height: 0; grid-template-columns: minmax(0, 1fr); grid-template-rows: minmax(0, 4fr) minmax(132px, 1fr); gap: 8px; overflow: hidden; }
.workspace-grid > .chart-panel { grid-row: 1; }
.workspace-grid > .strategy-dock { grid-row: 2; }
.workspace-layout.has-active-job .workspace-grid { grid-template-rows: minmax(0, 4fr) minmax(180px, 1fr); }
.panel { min-height: 0; border: 1px solid #e8e5dc; border-radius: 13px; background: #fbfaf7; box-shadow: 0 2px 8px #403b2c08; }
.chart-panel { display: flex; flex: 1; min-width: 0; height: 100%; min-height: 0; flex-direction: column; gap: 6px; overflow: hidden; padding: 12px 14px 10px; }
.chart-head { min-height: 38px; flex: 0 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.chart-heading { min-width: 180px; }
.kicker { display: flex; align-items: center; gap: 6px; color: #97845a; font-size: 8px; font-weight: 700; letter-spacing: .14em; }
.instrument { display: flex; align-items: center; gap: 10px; margin-top: 2px; }
.instrument strong { color: #33342e; font: 700 17px Manrope, sans-serif; letter-spacing: -.02em; }
.pill { padding: 4px 7px; border-radius: 9px; background: #f0eee8; color: #8a8578; font-size: 9px; }
.chart-tools { display: flex; gap: 7px; }
.market-actions { align-items: end; flex-wrap: wrap; justify-content: flex-end; }
.compact-control { display: grid; min-width: 95px; gap: 3px; color: #777164; font-size: 10px; }
.compact-control > span { white-space: nowrap; }
.compact-control select, .compact-control input { height: 30px; min-width: 0; max-width: 100%; padding: 0 8px; border: 1px solid #e8e4da; border-radius: 7px; background: #fff; color: #57564d; font-size: 11px; }
.source-control select { min-width: 125px; }
.symbol-control input { width: 128px; }
.btn { min-height: 34px; display: inline-flex; align-items: center; justify-content: center; gap: 7px; padding: 0 12px; border: 1px solid #e4e0d6; border-radius: 8px; background: #fff; color: #5e5c52; font-size: 10px; font-weight: 600; white-space: nowrap; }
.btn:hover:not(:disabled) { border-color: #c9b57d; color: #574a2d; }
.btn:disabled { cursor: not-allowed; opacity: .48; }
.btn.primary { border-color: #343a30; background: #343a30; color: #f7f5ed; }
.btn.secondary { background: #faf9f5; }
.btn.danger { padding: 0 9px; border: 1px solid #eed3cc; background: #fbefeb; color: #a34b3e; font-size: 10px; }
.upload-control { max-width: 190px; min-height: 30px; overflow: hidden; padding: 0 9px; text-overflow: ellipsis; }
.upload-control input { display: none; }
.save-compact, .saved-trigger { min-height: 30px; padding: 0 8px; }
.count { padding: 2px 6px; border-radius: 10px; background: #ece9df; color: #827a66; font-size: 9px; }
.market-toolbar { min-height: 38px; flex: 0 0 auto; display: flex; align-items: end; flex-wrap: wrap; gap: 7px; padding: 4px 0 6px; border-bottom: 1px solid #eeece5; }
.dataset-control { min-width: min(360px, 38vw); }
.series-control { min-width: min(260px, 30vw); }
.raw-value-control { min-width: 100px; }
.bar-kind-control { min-width: 96px; }
.candle-control { min-width: 130px; }
.transform-control { min-width: 145px; }
.market-note { min-width: 0; max-width: 48%; overflow: hidden; color: #8e887b; font-size: 10px; line-height: 1.35; text-overflow: ellipsis; }
.market-note.error { color: #a74f42; }
.provider-note, .engine-note { display: flex; align-items: center; gap: 8px; }
.engine-note :global(svg) { flex: 0 0 auto; color: #9a895c; }
.chart-meta { min-height: 25px; flex: 0 0 auto; display: flex; align-items: center; gap: 7px; overflow: hidden; padding: 4px 0; border-bottom: 1px solid #eeece5; color: #a19c90; font-size: 10px; text-overflow: ellipsis; white-space: nowrap; }
.chart-meta b { color: #777468; font-weight: 500; }
.chart-meta i, .chart-foot i { width: 6px; height: 6px; flex: 0 0 auto; display: inline-block; border-radius: 50%; background: #709079; }
.chart-meta i.offline { background: #bc7461; }
.chart-stage { position: relative; min-width: 0; min-height: 0; flex: 1 1 auto; }
.chart-empty { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 7px; padding: 20px; color: #918c80; text-align: center; }
.chart-empty strong { color: #59594f; font: 600 12px Manrope, sans-serif; }
.chart-empty span { max-width: 340px; font-size: 10px; line-height: 1.6; }
.empty-icon { width: 43px; height: 43px; display: grid; place-items: center; margin-bottom: 4px; border-radius: 12px; background: #f1efe8; color: #9a895c; }
.chart-foot { flex: 0 0 auto; display: flex; justify-content: space-between; gap: 8px; padding-top: 7px; border-top: 1px solid #eeece5; color: #979285; font-size: 9px; }
.chart-foot > span:first-child { display: flex; align-items: center; gap: 6px; }
.chart-foot a { color: #9a9588; text-decoration: none; }
.results-sidebar { min-width: 0; display: flex; flex-direction: column; gap: 10px; overflow: hidden; padding: 13px; }
.results-sidebar-head { min-height: 36px; flex: 0 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 8px; padding-bottom: 8px; border-bottom: 1px solid #eeece5; }
.results-sidebar-head h2 { margin: 3px 0 0; color: #393a32; font: 700 15px Manrope, sans-serif; }
.results-close { display: none; width: 28px; height: 28px; border-radius: 6px; color: #716e63; font-size: 18px; }
.results-sidebar-body { min-height: 0; flex: 1 1 auto; display: flex; flex-direction: column; gap: 8px; overflow: hidden; }
.side-label { color: #6e6b60; font-size: 10px; font-weight: 600; }
.side-select { width: 100%; min-width: 0; height: 34px; padding: 0 9px; border: 1px solid #e8e4da; border-radius: 7px; background: #fff; color: #57564d; font-size: 10px; }
.side-action { width: 100%; min-height: 34px; }
.results-sidebar-body > .side-action:last-child { margin-top: auto; }
.results-sidebar-body > .empty-panel { flex: 0 0 auto; }
.pine-result-panel { min-height: 0; overflow: hidden; border: 1px solid #e7e2d8; border-radius: 9px; background: #fbfaf7; padding: 9px; }
.pine-result-panel pre { max-height: 34vh; overflow: auto; margin: 7px 0 0; white-space: pre-wrap; overflow-wrap: anywhere; color: #615e54; font: 9px/1.45 ui-monospace, monospace; }
.pine-sweep-table { max-width: 100%; max-height: 38vh; overflow: auto; margin-top: 7px; border: 1px solid #e7e2d8; border-radius: 6px; }
.pine-sweep-table table { min-width: 520px; border-collapse: collapse; font-size: 9px; white-space: nowrap; }
.pine-sweep-table th,.pine-sweep-table td { padding: 6px; border-bottom: 1px solid #e9e5dc; text-align: left; }
.pine-sweep-table th { position: sticky; top: 0; background: #f2f0e9; color: #777468; }
.pine-sweep-table td { color: #57564d; }
.pine-sweep-table td small { display: block; max-width: 180px; overflow: hidden; color: #a74f42; text-overflow: ellipsis; }
.pine-json { margin-top: 7px; color: #777468; font-size: 9px; }
.pine-result-panel p { margin: 6px 0 0; font-size: 10px; }
.pine-history-notice { display: block; margin-top: 5px; color: #648471; font-size: 10px; }
.side-job { display: flex; align-items: center; justify-content: space-between; gap: 8px; padding: 9px 10px; border: 1px solid #ece9e0; border-radius: 8px; color: #827a66; font-size: 10px; text-transform: capitalize; }
.side-job b { color: #55725e; }
.setup { min-width: 0; }
.strategy-dock { display: flex; flex-direction: column; gap: 4px; overflow: hidden; padding: 7px 12px; }
.dock-header { min-height: 30px; flex: 0 0 auto; display: grid; grid-template-columns: minmax(120px, 1fr) auto; align-items: center; gap: 10px; }
.dock-title h2 { margin: 0; color: #393a32; font: 700 14px Manrope, sans-serif; }
.dock-title .kicker { font-size: 8px; }
.dock-editor { justify-self: end; min-height: 28px; padding: 0 8px; font-size: 10px; }
.dock-actions { display: flex; align-items: center; justify-content: flex-end; gap: 5px; }
.dock-body { min-height: 0; flex: 1 1 auto; display: flex; flex-direction: column; justify-content: center; gap: 4px; overflow: hidden; }
.strategy-empty-state { display: flex; min-width: 0; flex-direction: column; gap: 4px; color: #8e887b; }
.strategy-empty-state p { margin: 0; font-size: 10px; line-height: 1.35; }
.strategy-empty-state strong { color: #5e705b; }
.strategy-empty-state small { font-size: 9px; }
.strategy-controls { min-height: 32px; display: grid; grid-template-columns: minmax(150px, .8fr) minmax(220px, 1.5fr) auto; align-items: center; gap: 8px; }
.strategy-search, .strategy-spec, .metric-select { width: 100%; min-width: 0; height: 31px; padding: 0 9px; border: 1px solid #e8e4da; border-radius: 7px; background: #fff; color: #57564d; font-size: 11px; }
.strategy-search::placeholder { color: #aaa497; }
.strategy-actions { display: flex; align-items: center; gap: 6px; margin: 0; }
.strategy-actions .btn { min-height: 31px; padding: 0 9px; font-size: 10px; }
.script-controls { grid-template-columns: minmax(120px, 1fr) minmax(140px, 1fr) auto; }
.script-summary { display: flex; min-width: 0; flex-direction: column; gap: 2px; overflow: hidden; }
.script-summary strong { overflow: hidden; color: #53554c; font-size: 10px; text-overflow: ellipsis; white-space: nowrap; }
.script-summary small { overflow: hidden; color: #999282; font-size: 9px; text-overflow: ellipsis; white-space: nowrap; }
.script-data-label { overflow: hidden; color: #8e887b; font-size: 10px; text-overflow: ellipsis; white-space: nowrap; }
.inline-link { border: 0; padding: 0; background: none; color: #60785f; font: inherit; cursor: pointer; text-decoration: underline; }
.dock-context { overflow: hidden; color: #8e887b; font-size: 10px; line-height: 1.2; text-overflow: ellipsis; white-space: nowrap; }
.dock-progress { min-height: 30px; display: flex; align-items: center; gap: 10px; }
.dock-progress-head { flex: 0 0 auto; display: flex; align-items: center; gap: 8px; color: #716e63; font-size: 10px; }
.dock-progress-head .btn { min-height: 26px; }
.dock-progress :global(*) { min-width: 0; }
.dock-error { margin: 0; font-size: 10px; }
.empty-panel { flex: 1; padding: 7px 10px; border: 1px dashed #ddd8ca; border-radius: 8px; color: #8e887b; font-size: 11px; line-height: 1.45; }
.saved { position: absolute; z-index: 30; top: 52px; right: 12px; width: min(430px, calc(100% - 24px)); max-height: calc(100dvh - 72px); overflow: auto; margin: 0; padding: 14px 17px; border: 1px solid #e8e4da; border-radius: 12px; background: #fff; box-shadow: 0 12px 38px #24292026; }
.saved-head, .saved-item { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
.saved-head b { font: 700 12px Manrope, sans-serif; }
.saved-head p { margin: 3px 0; color: #928d80; font-size: 10px; }
.saved-item { padding: 9px 0; border-top: 1px solid #f0eee8; }
.saved-name { display: flex; flex-direction: column; gap: 3px; border: 0; background: none; color: #44453c; text-align: left; }
.saved-name span, .saved-item small { color: #918c80; font-size: 9px; }
.empty-saved { padding: 14px 0; color: #918c80; font-size: 11px; }
.icon { display: grid; place-items: center; border: 0; background: transparent; color: inherit; }
.toast { position: fixed; z-index: 80; right: 24px; bottom: 22px; padding: 11px 15px; border-radius: 9px; background: #2d332b; color: #fff; font-size: 11px; box-shadow: 0 6px 24px #0002; }
.modal-card { position: fixed; inset: 0; width: min(1040px, calc(100vw - 36px)); max-height: calc(100dvh - 36px); min-height: 0; flex-direction: column; overflow: hidden; margin: auto; padding: 0; border: 1px solid #e8e5dc; border-radius: 14px; background: #fbfaf7; color: inherit; box-shadow: 0 18px 60px #161a1740; }
.tools-card { height: fit-content; }
.tools-body { display: flex; flex: 1 1 auto; flex-direction: column; overflow: hidden; }
.tools-body > :global(.builder) { flex: 1 1 auto; min-height: 0; }
.tools-body > .save-row { flex: 0 0 auto; margin-top: 12px; }
.topology-card { width: min(1180px, calc(100vw - 28px)); height: min(840px, calc(100dvh - 28px)); }
.pine-history-picker { display: grid; grid-template-columns: auto minmax(220px, 1fr); gap: 5px 12px; align-items: center; padding: 10px 14px 0; color: #777468; font-size: 11px; }
.pine-history-picker label { font-weight: 650; }
.pine-history-picker select { min-width: 0; border: 1px solid #ddd8cc; border-radius: 5px; background: #fffefa; padding: 7px 9px; color: #4f4b41; font: inherit; }
.pine-history-picker small { grid-column: 1 / -1; overflow-wrap: anywhere; color: #817b6f; font-size: 10px; line-height: 1.45; }
.topology-body { min-height: 0; flex: 1 1 auto; overflow: auto; padding: 12px; }
.modal-card[open] { display: flex; }
.modal-card::backdrop { background: #24292070; }
.provider-card { width: min(980px, calc(100vw - 36px)); }
.analysis-card { width: min(1200px, calc(100vw - 36px)); }
.modal-head { flex: 0 0 auto; display: flex; align-items: center; justify-content: space-between; gap: 12px; padding: 14px 18px; border-bottom: 1px solid #e8e5dc; }
.modal-head h2 { margin: 4px 0 0; color: #393a32; font: 700 17px Manrope, sans-serif; }
.modal-close { width: 32px; height: 32px; border-radius: 7px; color: #716e63; font-size: 20px; }
.modal-close:hover { background: #f0eee8; }
.modal-body { min-height: 0; overflow: auto; padding: 14px 18px 18px; }
.modal-body > .save-row { margin-top: 18px; }
.modal-body .replay-results { margin: 0 0 12px; padding: 0; border: 0; box-shadow: none; }
.modal-body .replay-results h2 { display: none; }
.label { margin: 10px 0 6px; color: #6e6b60; font-size: 9px; font-weight: 600; }
.select-box { min-height: 34px; display: flex; align-items: center; gap: 8px; padding: 0 9px; border: 1px solid #e8e4da; border-radius: 7px; background: #fff; color: #8f897c; }
.select-box select { width: 100%; min-width: 0; border: 0; outline: 0; appearance: none; background: transparent; color: #57564d; font-size: 10px; }
.save-row { display: flex; gap: 7px; margin-top: 15px; }
.save-row input { min-width: 0; height: 33px; flex: 1; padding: 0 9px; border: 1px solid #e7e3d9; border-radius: 7px; background: #fff; color: #5e5a50; font-size: 10px; }
.strategy-result { min-width: 0; margin: 11px 0; padding: 11px; border: 1px solid #e7e2d8; border-radius: 10px; background: #fbfaf7; }
.result-head { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
.strategy-result pre { max-height: 190px; overflow: auto; margin: 9px 0 0; padding: 9px; border-radius: 7px; background: #f2f0e9; color: #615e54; font: 10px/1.5 ui-monospace, monospace; white-space: pre-wrap; overflow-wrap: anywhere; }
.strategy-result > small { display: block; overflow-wrap: anywhere; margin-top: 5px; color: #8a8579; font-size: 9px; }
.job-error { background: #fbefeb !important; color: #9b4a3c !important; }
.job-state { color: #777; font-size: 9px; letter-spacing: .06em; text-transform: uppercase; }
.job-state.complete { color: #55725e; }
.job-state.failed { color: #a54e3f; }
.job-state.cancelled { color: #92743b; }
.job-state.queued, .job-state.running { color: #8b6c2a; }
.error { display: block; margin: 7px 0; color: #a74f42; font-size: 9px; line-height: 1.5; }

@media (max-width: 920px) {
  .rail { width: 50px; flex-basis: 50px; }
  .workspace-grid { grid-template-columns: minmax(0, 1fr); grid-template-rows: minmax(0, 4fr) minmax(132px, 1fr); }
  .workspace-layout { grid-template-columns: minmax(0, 1fr); }
  .results-sidebar { position: absolute; z-index: 35; top: 0; right: 0; bottom: 0; width: min(320px, calc(100vw - 70px)); display: none; box-shadow: 0 12px 38px #24292026; }
  .workspace-layout.show-results-menu .results-sidebar { display: flex; }
  .rail-results, .results-close { display: grid; }
  .results-sidebar-body { overflow-y: auto; overscroll-behavior: contain; }
  .chart-head { align-items: flex-start; }
  .market-actions { max-width: 68%; }
  .dock-header { grid-template-columns: minmax(100px, 1fr) auto; }
  .saved { right: 10px; }
}
@media (max-width: 640px) {
  .brand-mark { width: 27px; height: 27px; }
  .workspace-grid { grid-template-rows: minmax(0, 4fr) minmax(155px, 1fr); gap: 5px; }
  .chart-panel { padding: 8px; }
  .chart-head { flex-direction: column; gap: 5px; }
  .market-actions { max-width: 100%; justify-content: flex-start; }
  .market-toolbar { align-items: end; gap: 5px; }
  .dataset-control, .series-control { min-width: 140px; flex: 1 1 140px; }
  .bar-kind-control, .raw-value-control, .candle-control { min-width: 110px; flex: 1 1 110px; }
  .market-note { max-width: 100%; flex: 1 1 100%; }
  .chart-heading { min-width: 0; }
  .instrument { flex-wrap: wrap; gap: 6px; }
  .instrument strong { font-size: 14px; }
  .chart-meta { max-height: 42px; min-height: 0; padding: 5px 0; overflow: hidden; line-height: 1.35; }
  .chart-foot { flex-wrap: wrap; gap: 4px; padding-top: 6px; font-size: 9px; }
  .chart-foot a { display: none; }
  .dock-header { grid-template-columns: minmax(0, 1fr) auto; gap: 5px; }
  .dock-title .kicker { display: none; }
  .dock-editor { grid-column: 2; grid-row: 1; width: 28px; min-width: 28px; justify-self: end; padding: 0; }
  .dock-editor span { display: none; }
  .strategy-controls { grid-template-columns: minmax(0, 1fr) auto; grid-template-rows: 29px 29px; gap: 4px; }
  .strategy-search { grid-column: 1; grid-row: 1; height: 29px; }
  .strategy-spec { grid-column: 1; grid-row: 2; height: 29px; }
  .strategy-actions { grid-column: 2; grid-row: 1 / span 2; flex-direction: column; }
  .strategy-actions .btn { min-height: 28px; }
  .results-sidebar { width: min(320px, calc(100vw - 64px)); }
  .saved { top: 6px; right: 6px; width: calc(100% - 12px); max-height: calc(100dvh - 12px); }
  .modal-card { max-height: calc(100dvh - 12px); border-radius: 10px; }
  .topology-card { width: calc(100vw - 12px); height: calc(100dvh - 12px); max-height: calc(100dvh - 12px); }
  .topology-body { padding: 7px; }
  .modal-head { padding: 10px 12px; }
  .modal-body { padding: 10px 12px 14px; }
}
@media (max-width: 760px), (max-height: 520px) and (orientation: landscape) and (pointer: coarse) {
  .rail { display: none; }
  .shell { height: calc(100dvh - var(--mobile-nav-total)); }
  .content { padding: 5px; }
  .train-view.is-active { inset: 5px; }
  .mobile-nav { position: fixed; z-index: 75; right: 0; bottom: 0; left: 0; height: var(--mobile-nav-total); display: flex; align-items: stretch; justify-content: space-around; gap: 6px; padding: 5px 10px calc(5px + env(safe-area-inset-bottom, 0px)); border-top: 1px solid #dedbd2; background: #fbfaf7ee; box-shadow: 0 -5px 18px #2429200b; backdrop-filter: blur(16px); }
  .mobile-nav-link { min-width: 0; min-height: 44px; flex: 1 1 0; display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 3px; border: 1px solid transparent; border-radius: 9px; background: transparent; color: #817d71; font-size: 9px; font-weight: 600; transition: color .16s ease, background .16s ease, border-color .16s ease; }
  .mobile-nav-link.selected, .mobile-nav-link[aria-pressed="true"] { border-color: #e5e0d4; background: #f1efe8; color: #526650; }
  .mobile-nav-link:disabled { cursor: not-allowed; opacity: .4; }
  .rail-results { display: none; }
  .results-sidebar { width: min(360px, calc(100vw - 16px)); }
  .training-host { padding: 8px; }
}
@media (min-width: 641px) and (max-width: 920px) {
  .training-host { padding: 10px; }
}
@media (max-width: 760px) and (max-height: 700px), (max-height: 520px) and (orientation: landscape) and (pointer: coarse) {
  :global(:root) { --mobile-nav-row: 46px; }
  .mobile-nav { gap: 4px; padding: 3px 8px calc(3px + env(safe-area-inset-bottom, 0px)); }
  .mobile-nav-link { min-height: 38px; }
  .mobile-nav-link span { display: none; }
  .workspace-grid { grid-template-rows: minmax(0, 1fr) minmax(132px, .52fr); gap: 4px; }
  .workspace-layout.has-active-job .workspace-grid { grid-template-rows: minmax(0, 1fr) minmax(142px, .58fr); }
  .chart-panel { gap: 3px; padding: 6px; }
  .chart-head { min-height: 30px; flex-direction: row; align-items: center; gap: 5px; }
  .chart-heading { min-width: 0; }
  .chart-heading .kicker, .chart-meta, .chart-foot { display: none; }
  .instrument strong { font-size: 13px; }
  .market-actions { max-width: 68%; }
  .market-toolbar { min-height: 30px; gap: 4px; padding: 2px 0; }
  .market-toolbar .market-note { display: none; }
  .dock-body { overflow-y: auto; overscroll-behavior: contain; }
  .strategy-dock { padding: 5px 8px; }
  .training-host { padding: 6px; }
}
@media (prefers-reduced-motion: reduce) {
  .rail-link, .mobile-nav-link { transition: none; }
  .rail-link:hover:not(:disabled) { transform: none; }
  .backtest-view.is-active, .train-view.is-active { animation: none; }
}
</style>
