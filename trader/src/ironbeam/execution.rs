use super::account::{
    rebuild_account_snapshots, selected_has_live_entry_path, selected_market_entry_price,
    selected_market_position_qty,
};
use super::orders::{dispatch_target_position_order, sync_native_protection};
use super::state::{InternalEventSender, IronbeamSession, OrderDispatchOutcome};
use crate::broker::{
    Bar, InstrumentSessionWindow, LatencySnapshot, ServiceEvent, ServiceEventSender,
};
use crate::strategies::{StrategySignal, side_from_signed_qty};
use crate::strategy::{NativeSignalTiming, NativeStrategyKind, StrategyKind};
use crate::strategy_debug::{StrategyDecisionDebug, format_strategy_decision};
use anyhow::{Context, Result};
use reqwest::Client;

const PENDING_TARGET_WATCHDOG_SECS: u64 = 3;

pub(super) async fn handle_execution_account_sync(
    client: &Client,
    session: &mut IronbeamSession,
    latency: &mut LatencySnapshot,
    internal_tx: InternalEventSender,
) -> Result<()> {
    let actual_qty = selected_market_position_qty(session);
    let actual_entry = selected_market_entry_price(session);
    sync_active_execution_position(session, actual_qty, actual_entry);
    super::orders::refresh_managed_protection(session);

    if let Some(pending) = session.execution_runtime.pending_target_qty {
        if actual_qty == pending {
            session.execution_runtime.clear_pending_target();
            if !continue_staged_reversal(client, session, latency, internal_tx.clone()).await? {
                session.execution_runtime.last_summary =
                    format!("Position confirmed at target {actual_qty}");
            }
        } else if !selected_has_live_entry_path(session) {
            let timed_out = session
                .execution_runtime
                .pending_target_started_at
                .is_some_and(|started_at| {
                    started_at.elapsed().as_secs() >= PENDING_TARGET_WATCHDOG_SECS
                });
            if timed_out {
                session.execution_runtime.clear_pending_target();
                session.execution_runtime.last_closed_bar_ts =
                    latest_strategy_bar_ts(session).map(|last_ts| last_ts.saturating_sub(1));
                session.execution_runtime.last_summary = format!(
                    "Pending target {pending} cleared after Ironbeam order path went idle; re-evaluating."
                );
            }
        }
    }

    if session.execution_runtime.pending_target_qty.is_none() {
        let _ = continue_staged_reversal(client, session, latency, internal_tx.clone()).await?;
    }

    if session.execution_runtime.armed && session.execution_config.kind == StrategyKind::Native {
        sync_execution_protection(client, session, latency, internal_tx, None).await?;
    }

    rebuild_account_snapshots(session);
    Ok(())
}

async fn maybe_handle_daily_window_flatten(
    client: &Client,
    session: &mut IronbeamSession,
    latency: &mut LatencySnapshot,
    internal_tx: InternalEventSender,
    actual_qty: i32,
) -> Result<bool> {
    let window = &session.execution_config.daily_window;
    if !window.enabled || !window.flatten_at_session_end || actual_qty == 0 {
        return Ok(false);
    }
    let Some(window_ts) = strategy_bars(session).last().map(|bar| bar.ts_ns) else {
        return Ok(false);
    };
    let outside = match window.contains_timestamp(window_ts) {
        Ok(inside) => !inside,
        Err(_) => false,
    };
    if !outside {
        return Ok(false);
    }

    let reason = format!(
        "{} daily strategy window ended; flattening before next eligible session",
        active_native_slug(session)
    );
    match dispatch_target_position_order(client, session, latency, internal_tx, 0, true, &reason)
        .await?
    {
        OrderDispatchOutcome::NoOp { message } => {
            session.execution_runtime.last_summary = message;
        }
        OrderDispatchOutcome::Queued { target_qty } => {
            session.execution_runtime.set_pending_target(target_qty);
            session.execution_runtime.last_summary = reason;
        }
    }
    Ok(true)
}

pub(super) async fn maybe_run_execution_strategy(
    client: &Client,
    session: &mut IronbeamSession,
    latency: &mut LatencySnapshot,
    internal_tx: InternalEventSender,
    event_tx: &ServiceEventSender,
) -> Result<()> {
    if !session.execution_runtime.armed || session.execution_config.kind != StrategyKind::Native {
        return Ok(());
    }

    let actual_market_qty = selected_market_position_qty(session);
    let actual_market_entry = selected_market_entry_price(session);
    sync_active_execution_position(session, actual_market_qty, actual_market_entry);

    if session.execution_runtime.pending_target_qty.is_none()
        && continue_staged_reversal(client, session, latency, internal_tx.clone()).await?
    {
        rebuild_account_snapshots(session);
        return Ok(());
    }

    let max_automated_qty = session.execution_config.order_qty.max(1);
    if actual_market_qty.abs() > max_automated_qty {
        if selected_has_live_entry_path(session) {
            session.execution_runtime.last_summary = format!(
                "Waiting for Ironbeam broker sync: temporary position {actual_market_qty} exceeds max {max_automated_qty} while an order path is still active."
            );
        } else {
            disarm_execution_strategy(
                session,
                format!(
                    "Automation disarmed: position drifted to {actual_market_qty}, above configured max {max_automated_qty}."
                ),
            );
        }
        rebuild_account_snapshots(session);
        return Ok(());
    }

    if let Some(pending_target_qty) = session.execution_runtime.pending_target_qty {
        session.execution_runtime.last_summary = format!(
            "Waiting for prior Ironbeam order to settle (actual {actual_market_qty}, pending target {pending_target_qty})."
        );
        rebuild_account_snapshots(session);
        return Ok(());
    }

    if maybe_handle_daily_window_flatten(
        client,
        session,
        latency,
        internal_tx.clone(),
        actual_market_qty,
    )
    .await?
    {
        rebuild_account_snapshots(session);
        return Ok(());
    }

    let Some(last_strategy_ts) = latest_strategy_bar_ts(session) else {
        session.execution_runtime.last_summary = format!(
            "Native {} armed; waiting for first {}.",
            active_native_label(session),
            active_signal_timing_label(session)
        );
        rebuild_account_snapshots(session);
        return Ok(());
    };

    if session.execution_runtime.last_closed_bar_ts.is_none() {
        session.execution_runtime.last_closed_bar_ts = Some(last_strategy_ts);
        session.execution_runtime.last_summary = format!(
            "Native {} anchored to current {}; waiting for next update.",
            active_native_label(session),
            active_signal_timing_label(session)
        );
        rebuild_account_snapshots(session);
        return Ok(());
    }

    if session.execution_config.native_signal_timing == NativeSignalTiming::ClosedBar
        && session.execution_runtime.last_closed_bar_ts == Some(last_strategy_ts)
    {
        let gate_detail = format!(
            "strategy gate | {} | closed-bar timing waiting for next bar | last_bar_ts {} | actual_qty {} | pending_target {:?}",
            active_native_slug(session),
            last_strategy_ts,
            actual_market_qty,
            session.execution_runtime.pending_target_qty
        );
        let _ = event_tx.send(ServiceEvent::DebugLog(format_ironbeam_strategy_decision(
            session,
            IronbeamStrategyDecisionDebug {
                decision: "blocked",
                signal: None,
                bar_ts: Some(last_strategy_ts),
                actual_qty: actual_market_qty,
                effective_qty: effective_market_position_qty(session),
                target_qty: None,
                strategy_detail: "n/a",
                gate_detail,
            },
        )));
        return Ok(());
    }
    session.execution_runtime.last_closed_bar_ts = Some(last_strategy_ts);

    let current_qty = effective_market_position_qty(session);
    let (signal_bar, mut signal, mut summary, debug_summary) = {
        let bars = strategy_bars(session);
        let signal_bar = bars
            .last()
            .cloned()
            .context("latest Ironbeam strategy bar disappeared during evaluation")?;
        let (signal, summary, debug_summary) =
            evaluate_active_execution_strategy(session, bars, current_qty);
        (signal_bar, signal, summary, debug_summary)
    };
    let mut daily_window_flatten = false;
    let mut daily_window_signal_exit = false;
    let window_ts = strategy_bars(session)
        .last()
        .map(|bar| bar.ts_ns)
        .unwrap_or(signal_bar.ts_ns);
    if session.execution_config.daily_window.enabled {
        match session
            .execution_config
            .daily_window
            .contains_timestamp(window_ts)
        {
            Ok(inside) => {
                if !inside && signal != StrategySignal::Hold {
                    let proposed = target_qty_for_signal(
                        signal,
                        current_qty,
                        session.execution_config.order_qty,
                    );
                    match proposed.and_then(|target| {
                        crate::strategy::StrategyDailyWindow::constrain_target_outside_window(
                            current_qty,
                            target,
                        )
                    }) {
                        Some(0) if current_qty != 0 => {
                            daily_window_signal_exit = true;
                            signal = StrategySignal::Hold;
                        }
                        Some(_) => {}
                        None => signal = StrategySignal::Hold,
                    }
                    summary = format!("{summary} | outside strategy daily window");
                }
                daily_window_flatten = !inside
                    && session.execution_config.daily_window.flatten_at_session_end
                    && current_qty != 0;
            }
            Err(error) => {
                if let Some(proposed) =
                    target_qty_for_signal(signal, current_qty, session.execution_config.order_qty)
                {
                    match crate::strategy::StrategyDailyWindow::constrain_target_outside_window(
                        current_qty,
                        proposed,
                    ) {
                        Some(0) if current_qty != 0 && proposed != 0 => {
                            daily_window_signal_exit = true;
                            signal = StrategySignal::Hold;
                        }
                        Some(_) => {}
                        None => signal = StrategySignal::Hold,
                    }
                }
                summary = format!("strategy daily window invalid; entries blocked: {error}");
            }
        }
    }
    let gate_detail = format!(
        "strategy eval | {} | timing {} | bar_ts {} | actual_qty {} | effective_qty {}",
        active_native_slug(session),
        active_signal_timing_label(session),
        signal_bar.ts_ns,
        actual_market_qty,
        current_qty
    );
    let _ = event_tx.send(ServiceEvent::DebugLog(format_ironbeam_strategy_decision(
        session,
        IronbeamStrategyDecisionDebug {
            decision: "evaluated",
            signal: Some(signal),
            bar_ts: Some(signal_bar.ts_ns),
            actual_qty: actual_market_qty,
            effective_qty: current_qty,
            target_qty: None,
            strategy_detail: &debug_summary,
            gate_detail,
        },
    )));

    if session.execution_config.daily_window.enabled
        && !session
            .execution_config
            .daily_window
            .contains_timestamp(window_ts)
            .unwrap_or(false)
    {
        if daily_window_flatten || daily_window_signal_exit {
            match dispatch_target_position_order(
                client,
                session,
                latency,
                internal_tx.clone(),
                0,
                true,
                "Strategy daily window ended; flattening position.",
            )
            .await?
            {
                OrderDispatchOutcome::NoOp { message } => {
                    session.execution_runtime.last_summary = message
                }
                OrderDispatchOutcome::Queued { target_qty } => {
                    session.execution_runtime.set_pending_target(target_qty);
                    session.execution_runtime.last_summary =
                        "Strategy daily window ended; flattening position.".to_string();
                }
            }
        } else {
            session.execution_runtime.last_summary = summary;
            sync_execution_protection(client, session, latency, internal_tx, Some(&signal_bar))
                .await?;
        }
        rebuild_account_snapshots(session);
        return Ok(());
    }

    if let Some(window) = session_window_at(session, window_ts)
        && window.hold_entries
    {
        let gate_detail = format!(
            "strategy gate | {} | session hold blocks entries | signal {} | bar_ts {} | session_open {} | minutes_to_close {} | actual_qty {} | effective_qty {}",
            active_native_slug(session),
            signal.label(),
            signal_bar.ts_ns,
            window.session_open,
            window
                .minutes_to_close
                .map(|minutes| format!("{minutes:.2}"))
                .unwrap_or_else(|| "n/a".to_string()),
            actual_market_qty,
            current_qty
        );
        let _ = event_tx.send(ServiceEvent::DebugLog(format_ironbeam_strategy_decision(
            session,
            IronbeamStrategyDecisionDebug {
                decision: "session hold blocked entries",
                signal: Some(signal),
                bar_ts: Some(signal_bar.ts_ns),
                actual_qty: actual_market_qty,
                effective_qty: current_qty,
                target_qty: target_qty_for_signal(
                    signal,
                    current_qty,
                    session.execution_config.order_qty,
                ),
                strategy_detail: &debug_summary,
                gate_detail,
            },
        )));
        if actual_market_qty != 0 {
            match dispatch_target_position_order(
                client,
                session,
                latency,
                internal_tx.clone(),
                0,
                true,
                &session_hold_reason(session, window, actual_market_qty),
            )
            .await?
            {
                OrderDispatchOutcome::NoOp { message } => {
                    session.execution_runtime.last_summary = message.clone();
                    let _ = event_tx.send(ServiceEvent::Status(message));
                }
                OrderDispatchOutcome::Queued { target_qty } => {
                    session.execution_runtime.set_pending_target(target_qty);
                    session.execution_runtime.last_summary = if window.session_open {
                        format!(
                            "Session hold active; flattening {} {:.0}m before close.",
                            actual_market_qty,
                            window.minutes_to_close.unwrap_or_default()
                        )
                    } else {
                        format!(
                            "Session closed; flattening {} and holding until reopen.",
                            actual_market_qty
                        )
                    };
                }
            }
            rebuild_account_snapshots(session);
            return Ok(());
        }

        sync_execution_protection(client, session, latency, internal_tx, Some(&signal_bar)).await?;
        session.execution_runtime.last_summary = if window.session_open {
            format!(
                "Session hold active; no new entries with {:.0}m to close.",
                window.minutes_to_close.unwrap_or_default()
            )
        } else {
            "Session closed; holding flat until reopen.".to_string()
        };
        rebuild_account_snapshots(session);
        return Ok(());
    }

    session.execution_runtime.last_summary = summary.clone();

    let Some(target_qty) =
        target_qty_for_signal(signal, current_qty, session.execution_config.order_qty)
    else {
        let gate_detail = format!(
            "strategy gate | {} | no target for signal {} | actual_qty {} | effective_qty {} | order_qty {}",
            active_native_slug(session),
            signal.label(),
            actual_market_qty,
            current_qty,
            session.execution_config.order_qty
        );
        let _ = event_tx.send(ServiceEvent::DebugLog(format_ironbeam_strategy_decision(
            session,
            IronbeamStrategyDecisionDebug {
                decision: "no target",
                signal: Some(signal),
                bar_ts: Some(signal_bar.ts_ns),
                actual_qty: actual_market_qty,
                effective_qty: current_qty,
                target_qty: None,
                strategy_detail: &debug_summary,
                gate_detail,
            },
        )));
        sync_execution_protection(client, session, latency, internal_tx, Some(&signal_bar)).await?;
        rebuild_account_snapshots(session);
        return Ok(());
    };

    if target_qty == current_qty {
        let gate_detail = format!(
            "strategy gate | {} | target already current | signal {} | target_qty {} | actual_qty {} | effective_qty {}",
            active_native_slug(session),
            signal.label(),
            target_qty,
            actual_market_qty,
            current_qty
        );
        let _ = event_tx.send(ServiceEvent::DebugLog(format_ironbeam_strategy_decision(
            session,
            IronbeamStrategyDecisionDebug {
                decision: "target already current",
                signal: Some(signal),
                bar_ts: Some(signal_bar.ts_ns),
                actual_qty: actual_market_qty,
                effective_qty: current_qty,
                target_qty: Some(target_qty),
                strategy_detail: &debug_summary,
                gate_detail,
            },
        )));
        sync_execution_protection(client, session, latency, internal_tx, Some(&signal_bar)).await?;
        rebuild_account_snapshots(session);
        return Ok(());
    }

    let _ = event_tx.send(ServiceEvent::Status(format!(
        "Strategy {} signal: {} (qty {} -> {})",
        active_native_slug(session),
        signal.label(),
        current_qty,
        target_qty
    )));

    let reason = format!(
        "{} {} | {}",
        active_native_slug(session),
        signal.label(),
        summary
    );
    match dispatch_target_position_order(
        client,
        session,
        latency,
        internal_tx,
        target_qty,
        true,
        &reason,
    )
    .await?
    {
        OrderDispatchOutcome::NoOp { message } => {
            session.execution_runtime.last_summary = message.clone();
            let gate_detail = format!(
                "strategy dispatch noop | {} | target_qty {} | actual_qty {} | effective_qty {} | message {}",
                active_native_slug(session),
                target_qty,
                actual_market_qty,
                current_qty,
                message
            );
            let _ = event_tx.send(ServiceEvent::DebugLog(format_ironbeam_strategy_decision(
                session,
                IronbeamStrategyDecisionDebug {
                    decision: "dispatch noop",
                    signal: Some(signal),
                    bar_ts: Some(signal_bar.ts_ns),
                    actual_qty: actual_market_qty,
                    effective_qty: current_qty,
                    target_qty: Some(target_qty),
                    strategy_detail: &debug_summary,
                    gate_detail,
                },
            )));
            let _ = event_tx.send(ServiceEvent::Status(message));
        }
        OrderDispatchOutcome::Queued { target_qty } => {
            session.execution_runtime.set_pending_target(target_qty);
        }
    }
    rebuild_account_snapshots(session);
    Ok(())
}

pub(super) fn arm_execution_strategy(session: &mut IronbeamSession) {
    session.execution_runtime.clear_pending_target();
    session.execution_runtime.reset_execution();
    if session.execution_config.kind != StrategyKind::Native {
        session.execution_runtime.armed = false;
        session.execution_runtime.last_closed_bar_ts = None;
        session.execution_runtime.last_summary =
            "Selected strategy is not an armed native runtime.".to_string();
        return;
    }

    session.execution_runtime.armed = true;
    session.execution_runtime.last_closed_bar_ts = latest_strategy_bar_ts(session);
    session.execution_runtime.last_summary =
        if session.execution_runtime.last_closed_bar_ts.is_some() {
            format!(
                "Native {} armed from current {}.",
                active_native_label(session),
                active_signal_timing_label(session)
            )
        } else {
            format!(
                "Native {} armed; waiting for first {}.",
                active_native_label(session),
                active_signal_timing_label(session)
            )
        };
}

pub(super) fn disarm_execution_strategy(session: &mut IronbeamSession, reason: String) {
    if !session.execution_runtime.armed && session.execution_runtime.last_summary == reason {
        return;
    }
    session.execution_runtime.armed = false;
    session.execution_runtime.clear_pending_target();
    session.execution_runtime.last_closed_bar_ts = None;
    session.execution_runtime.reset_execution();
    session.execution_runtime.last_summary = reason;
}

fn session_hold_reason(
    session: &IronbeamSession,
    window: InstrumentSessionWindow,
    actual_market_qty: i32,
) -> String {
    if window.session_open {
        format!(
            "{} session auto-close {:.0}m before {} close (qty {})",
            active_native_slug(session),
            window.minutes_to_close.unwrap_or_default(),
            session
                .market
                .session_profile
                .map(|profile| profile.label())
                .unwrap_or("session"),
            actual_market_qty
        )
    } else {
        format!(
            "{} session hold until {} reopen (qty {})",
            active_native_slug(session),
            session
                .market
                .session_profile
                .map(|profile| profile.label())
                .unwrap_or("session"),
            actual_market_qty
        )
    }
}

async fn continue_staged_reversal(
    client: &Client,
    session: &mut IronbeamSession,
    latency: &mut LatencySnapshot,
    internal_tx: InternalEventSender,
) -> Result<bool> {
    let Some(staged) = session.execution_runtime.pending_reversal_entry.clone() else {
        return Ok(false);
    };

    let actual_qty = selected_market_position_qty(session);
    if actual_qty.signum() == staged.target_qty.signum() && actual_qty != 0 {
        session.execution_runtime.pending_reversal_entry = None;
        session.execution_runtime.last_summary =
            format!("Staged reversal resolved at target {actual_qty}");
        return Ok(true);
    }

    if actual_qty == 0 {
        if selected_has_live_entry_path(session) {
            session.execution_runtime.last_summary = format!(
                "Staged reversal flat; waiting for Ironbeam order path to clear before entering {}.",
                staged.target_qty
            );
            return Ok(true);
        }

        if session.execution_config.daily_window.enabled {
            let window = &session.execution_config.daily_window;
            if !strategy_bars(session)
                .last()
                .map(|bar| bar.ts_ns)
                .and_then(|ts| window.contains_timestamp(ts).ok())
                .unwrap_or(false)
            {
                session.execution_runtime.pending_reversal_entry = None;
                session.execution_runtime.last_summary = "Staged reversal remains flat; strategy daily window is closed or invalid, so the entry was cancelled.".to_string();
                return Ok(true);
            }
        }

        match dispatch_target_position_order(
            client,
            session,
            latency,
            internal_tx,
            staged.target_qty,
            false,
            &staged.reason,
        )
        .await?
        {
            OrderDispatchOutcome::NoOp { message } => {
                session.execution_runtime.pending_reversal_entry = None;
                session.execution_runtime.last_summary = message;
            }
            OrderDispatchOutcome::Queued { target_qty } => {
                session.execution_runtime.set_pending_target(target_qty);
                session.execution_runtime.pending_reversal_entry = None;
                session.execution_runtime.last_summary = format!(
                    "Flat confirmed; submitting staged reversal entry to {}.",
                    staged.target_qty
                );
            }
        }
        return Ok(true);
    }

    match dispatch_target_position_order(
        client,
        session,
        latency,
        internal_tx,
        0,
        false,
        &format!(
            "{} | staged reversal flatten {} -> 0 before {}",
            staged.reason, actual_qty, staged.target_qty
        ),
    )
    .await?
    {
        OrderDispatchOutcome::NoOp { message } => {
            session.execution_runtime.last_summary = message;
        }
        OrderDispatchOutcome::Queued { target_qty } => {
            session.execution_runtime.set_pending_target(target_qty);
            session.execution_runtime.last_summary = format!(
                "Flattening {} before staged reversal to {}.",
                actual_qty, staged.target_qty
            );
        }
    }
    Ok(true)
}

fn closed_bars(session: &IronbeamSession) -> &[Bar] {
    let closed_len = session.market.history_loaded.min(session.market.bars.len());
    &session.market.bars[..closed_len]
}

fn strategy_bars(session: &IronbeamSession) -> &[Bar] {
    if session.execution_config.native_signal_timing == NativeSignalTiming::LiveBar {
        &session.market.bars
    } else {
        closed_bars(session)
    }
}

fn latest_strategy_bar_ts(session: &IronbeamSession) -> Option<i64> {
    strategy_bars(session).last().map(|bar| bar.ts_ns)
}

fn strategy_bar_debug_position(
    session: &IronbeamSession,
    signal_bar_ts: Option<i64>,
) -> (Option<String>, Option<String>) {
    let bars = strategy_bars(session);
    let bar_count = Some(bars.len().to_string());
    let bar_index = signal_bar_ts.and_then(|ts| {
        bars.iter()
            .position(|bar| bar.ts_ns == ts)
            .map(|idx| idx + 1)
    });
    (bar_index.map(|idx| idx.to_string()), bar_count)
}

fn debug_pending_target(session: &IronbeamSession) -> String {
    session
        .execution_runtime
        .pending_target_qty
        .map(|qty| qty.to_string())
        .unwrap_or_else(|| "none".to_string())
}

fn debug_target_qty(target_qty: Option<i32>) -> String {
    target_qty
        .map(|qty| qty.to_string())
        .unwrap_or_else(|| "none".to_string())
}

struct IronbeamStrategyDecisionDebug<'a> {
    decision: &'a str,
    signal: Option<StrategySignal>,
    bar_ts: Option<i64>,
    actual_qty: i32,
    effective_qty: i32,
    target_qty: Option<i32>,
    strategy_detail: &'a str,
    gate_detail: String,
}

fn format_ironbeam_strategy_decision(
    session: &IronbeamSession,
    debug: IronbeamStrategyDecisionDebug<'_>,
) -> String {
    let (bar_index, bar_count) = strategy_bar_debug_position(session, debug.bar_ts);
    format_strategy_decision(&StrategyDecisionDebug {
        strategy: Some(active_native_slug(session).to_string()),
        broker: Some("ironbeam".to_string()),
        path: Some("guarded".to_string()),
        decision: Some(debug.decision.to_string()),
        timing: Some(active_signal_timing_label(session).to_string()),
        signal_delay_bars: Some(
            session
                .execution_config
                .native_signal_delay_bars
                .to_string(),
        ),
        bar_ts: debug.bar_ts.map(|ts| ts.to_string()),
        bar_index,
        bar_count,
        fingerprint: None,
        actual_qty: Some(debug.actual_qty.to_string()),
        effective_qty: Some(debug.effective_qty.to_string()),
        pending_target: Some(debug_pending_target(session)),
        target_qty: Some(debug_target_qty(debug.target_qty)),
        signal: debug.signal.map(|signal| signal.label().to_string()),
        reason: Some(debug.decision.to_string()),
        strategy_detail: Some(debug.strategy_detail.to_string()),
        gate_detail: Some(debug.gate_detail),
    })
}

fn active_native_slug(session: &IronbeamSession) -> &'static str {
    session.execution_config.native_strategy.slug()
}

fn active_native_label(session: &IronbeamSession) -> &'static str {
    session.execution_config.native_strategy.label()
}

fn active_signal_timing_label(session: &IronbeamSession) -> &'static str {
    match session.execution_config.native_signal_timing {
        NativeSignalTiming::ClosedBar => "closed bar",
        NativeSignalTiming::LiveBar => "live bar",
    }
}

fn session_window_at(
    session: &IronbeamSession,
    ts_ns: i64,
) -> Option<crate::broker::InstrumentSessionWindow> {
    if !session.execution_config.blockout_enabled {
        return None;
    }

    session.market.session_profile.map(|profile| {
        profile.evaluate_with_blockout(
            ts_ns,
            session.execution_config.blockout_minutes_before_close,
        )
    })
}

fn evaluate_active_execution_strategy(
    session: &IronbeamSession,
    bars: &[Bar],
    current_qty: i32,
) -> (StrategySignal, String, String) {
    if session.execution_config.kind == crate::strategy::StrategyKind::Lua {
        return (
            StrategySignal::Hold,
            "Lua strategies are unavailable in live execution".to_string(),
            "lua_live_execution_blocked".to_string(),
        );
    }
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => {
            let evaluation = session
                .execution_config
                .native_hma
                .evaluate(bars, side_from_signed_qty(current_qty));
            (
                evaluation.signal,
                evaluation.summary(),
                evaluation.debug_summary(),
            )
        }
        NativeStrategyKind::EmaCross => {
            let evaluation = session
                .execution_config
                .native_ema
                .evaluate(bars, side_from_signed_qty(current_qty));
            (
                evaluation.signal,
                evaluation.summary(),
                evaluation.debug_summary(),
            )
        }
        NativeStrategyKind::HmaCross => {
            let evaluation = session
                .execution_config
                .native_hma_cross
                .evaluate(bars, side_from_signed_qty(current_qty));
            (
                evaluation.signal,
                evaluation.summary(),
                evaluation.debug_summary(),
            )
        }
        NativeStrategyKind::HeikinAshiColor => {
            let evaluation = session
                .execution_config
                .native_heikin_ashi
                .evaluate_from_source_bars(bars, side_from_signed_qty(current_qty));
            (
                evaluation.signal,
                evaluation.summary(),
                evaluation.debug_summary(),
            )
        }
        NativeStrategyKind::VolumeAdaptiveHmaCross => {
            let evaluation = session
                .execution_config
                .native_volume_hma_cross
                .evaluate(bars, side_from_signed_qty(current_qty));
            (
                evaluation.signal(),
                evaluation.summary(),
                evaluation.debug_summary(),
            )
        }
        NativeStrategyKind::VolumeAdaptiveEmaCross => {
            let evaluation = session
                .execution_config
                .native_volume_ema_cross
                .evaluate(bars, side_from_signed_qty(current_qty));
            (
                evaluation.signal(),
                evaluation.summary(),
                evaluation.debug_summary(),
            )
        }
        NativeStrategyKind::Adx => {
            let evaluation = session
                .execution_config
                .native_adx
                .evaluate(bars, side_from_signed_qty(current_qty));
            (
                evaluation.signal,
                evaluation.summary(),
                evaluation.debug_summary(),
            )
        }
    }
}

pub(super) fn target_qty_for_signal(
    signal: StrategySignal,
    current_qty: i32,
    base_qty: i32,
) -> Option<i32> {
    let base_qty = base_qty.max(1);
    match signal {
        StrategySignal::Hold => None,
        StrategySignal::EnterLong => Some(base_qty),
        StrategySignal::EnterShort => Some(-base_qty),
        StrategySignal::ExitPosition => (current_qty != 0).then_some(0),
        StrategySignal::ExitLongOnShortSignal => {
            if current_qty > 0 {
                Some(0)
            } else {
                None
            }
        }
    }
}

fn effective_market_position_qty(session: &IronbeamSession) -> i32 {
    session
        .execution_runtime
        .pending_target_qty
        .unwrap_or_else(|| selected_market_position_qty(session))
}

fn sync_active_execution_position(
    session: &mut IronbeamSession,
    signed_qty: i32,
    entry_price: Option<f64>,
) {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => session.execution_config.native_hma.sync_position(
            &mut session.execution_runtime.hma_execution,
            signed_qty,
            entry_price,
        ),
        NativeStrategyKind::EmaCross => session.execution_config.native_ema.sync_position(
            &mut session.execution_runtime.ema_execution,
            signed_qty,
            entry_price,
        ),
        NativeStrategyKind::HmaCross => session.execution_config.native_hma_cross.sync_position(
            &mut session.execution_runtime.hma_cross_execution,
            signed_qty,
            entry_price,
        ),
        NativeStrategyKind::HeikinAshiColor => {}
        NativeStrategyKind::VolumeAdaptiveHmaCross => session
            .execution_config
            .native_volume_hma_cross
            .sync_position(
                &mut session.execution_runtime.volume_hma_cross_execution,
                signed_qty,
                entry_price,
            ),
        NativeStrategyKind::VolumeAdaptiveEmaCross => session
            .execution_config
            .native_volume_ema_cross
            .sync_position(
                &mut session.execution_runtime.volume_ema_cross_execution,
                signed_qty,
                entry_price,
            ),
        NativeStrategyKind::Adx => session.execution_config.native_adx.sync_position(
            &mut session.execution_runtime.adx_execution,
            signed_qty,
            entry_price,
        ),
    }
}

fn active_native_uses_protection(session: &IronbeamSession) -> bool {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => {
            session.execution_config.native_hma.uses_native_protection()
        }
        NativeStrategyKind::EmaCross => {
            session.execution_config.native_ema.uses_native_protection()
        }
        NativeStrategyKind::HmaCross => session
            .execution_config
            .native_hma_cross
            .uses_native_protection(),
        NativeStrategyKind::HeikinAshiColor => false,
        NativeStrategyKind::VolumeAdaptiveHmaCross => session
            .execution_config
            .native_volume_hma_cross
            .uses_native_protection(),
        NativeStrategyKind::VolumeAdaptiveEmaCross => session
            .execution_config
            .native_volume_ema_cross
            .uses_native_protection(),
        NativeStrategyKind::Adx => session.execution_config.native_adx.uses_native_protection(),
    }
}

fn take_profit_price(session: &IronbeamSession, entry_price: f64, signed_qty: i32) -> Option<f64> {
    let side = side_from_signed_qty(signed_qty)?;
    let offset = match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => session
            .execution_config
            .native_hma
            .take_profit_offset(session.market.tick_size)?,
        NativeStrategyKind::EmaCross => session
            .execution_config
            .native_ema
            .take_profit_offset(session.market.tick_size)?,
        NativeStrategyKind::HmaCross => session
            .execution_config
            .native_hma_cross
            .take_profit_offset(session.market.tick_size)?,
        NativeStrategyKind::HeikinAshiColor => return None,
        NativeStrategyKind::VolumeAdaptiveHmaCross => session
            .execution_config
            .native_volume_hma_cross
            .take_profit_offset(session.market.tick_size)?,
        NativeStrategyKind::VolumeAdaptiveEmaCross => session
            .execution_config
            .native_volume_ema_cross
            .take_profit_offset(session.market.tick_size)?,
        NativeStrategyKind::Adx => session
            .execution_config
            .native_adx
            .take_profit_offset(session.market.tick_size)?,
    };
    Some(match side {
        crate::strategies::PositionSide::Long => entry_price + offset,
        crate::strategies::PositionSide::Short => entry_price - offset,
    })
}

fn combined_stop_price(session: &mut IronbeamSession, trailing_bar: Option<&Bar>) -> Option<f64> {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => {
            if let Some(bar) = trailing_bar {
                let _ = session
                    .execution_config
                    .native_hma
                    .desired_trailing_stop_price(
                        &mut session.execution_runtime.hma_execution,
                        bar,
                        session.market.tick_size,
                    );
            }
            session
                .execution_config
                .native_hma
                .current_effective_stop_price(
                    &session.execution_runtime.hma_execution,
                    session.market.tick_size,
                )
        }
        NativeStrategyKind::EmaCross => {
            if let Some(bar) = trailing_bar {
                let _ = session
                    .execution_config
                    .native_ema
                    .desired_trailing_stop_price(
                        &mut session.execution_runtime.ema_execution,
                        bar,
                        session.market.tick_size,
                    );
            }
            session
                .execution_config
                .native_ema
                .current_effective_stop_price(
                    &session.execution_runtime.ema_execution,
                    session.market.tick_size,
                )
        }
        NativeStrategyKind::HmaCross => {
            if let Some(bar) = trailing_bar {
                let _ = session
                    .execution_config
                    .native_hma_cross
                    .desired_trailing_stop_price(
                        &mut session.execution_runtime.hma_cross_execution,
                        bar,
                        session.market.tick_size,
                    );
            }
            session
                .execution_config
                .native_hma_cross
                .current_effective_stop_price(
                    &session.execution_runtime.hma_cross_execution,
                    session.market.tick_size,
                )
        }
        NativeStrategyKind::HeikinAshiColor => None,
        NativeStrategyKind::VolumeAdaptiveHmaCross => {
            if let Some(bar) = trailing_bar {
                let _ = session
                    .execution_config
                    .native_volume_hma_cross
                    .desired_trailing_stop_price(
                        &mut session.execution_runtime.volume_hma_cross_execution,
                        bar,
                        session.market.tick_size,
                    );
            }
            session
                .execution_config
                .native_volume_hma_cross
                .current_effective_stop_price(
                    &session.execution_runtime.volume_hma_cross_execution,
                    session.market.tick_size,
                )
        }
        NativeStrategyKind::VolumeAdaptiveEmaCross => {
            if let Some(bar) = trailing_bar {
                let _ = session
                    .execution_config
                    .native_volume_ema_cross
                    .desired_trailing_stop_price(
                        &mut session.execution_runtime.volume_ema_cross_execution,
                        bar,
                        session.market.tick_size,
                    );
            }
            session
                .execution_config
                .native_volume_ema_cross
                .current_effective_stop_price(
                    &session.execution_runtime.volume_ema_cross_execution,
                    session.market.tick_size,
                )
        }
        NativeStrategyKind::Adx => {
            if let Some(bar) = trailing_bar {
                let _ = session
                    .execution_config
                    .native_adx
                    .desired_trailing_stop_price(
                        &mut session.execution_runtime.adx_execution,
                        bar,
                        session.market.tick_size,
                    );
            }
            session
                .execution_config
                .native_adx
                .current_effective_stop_price(
                    &session.execution_runtime.adx_execution,
                    session.market.tick_size,
                )
        }
    }
}

async fn sync_execution_protection(
    client: &Client,
    session: &mut IronbeamSession,
    latency: &mut LatencySnapshot,
    internal_tx: InternalEventSender,
    trailing_bar: Option<&Bar>,
) -> Result<()> {
    if !session.execution_runtime.armed || session.execution_config.kind != StrategyKind::Native {
        return Ok(());
    }
    if !active_native_uses_protection(session) {
        return Ok(());
    }
    if session.execution_runtime.pending_target_qty.is_some() {
        return Ok(());
    }

    let signed_qty = selected_market_position_qty(session);
    let entry_price = selected_market_entry_price(session);
    sync_active_execution_position(session, signed_qty, entry_price);

    let (take_profit_price, stop_price) = if signed_qty == 0 {
        (None, None)
    } else if let Some(entry_price) = entry_price {
        (
            take_profit_price(session, entry_price, signed_qty),
            combined_stop_price(session, trailing_bar),
        )
    } else {
        return Ok(());
    };

    sync_native_protection(
        client,
        session,
        latency,
        internal_tx,
        signed_qty,
        take_profit_price,
        stop_price,
        "native execution sync",
    )
    .await
}
