use super::*;

fn current_native_fixed_take_profit_ticks(session: &SessionState) -> f64 {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => session.execution_config.native_hma.take_profit_ticks,
        NativeStrategyKind::EmaCross => session.execution_config.native_ema.take_profit_ticks,
        NativeStrategyKind::HmaCross => session.execution_config.native_hma_cross.take_profit_ticks,
        NativeStrategyKind::HeikinAshiColor => 0.0,
        NativeStrategyKind::VolumeAdaptiveHmaCross => {
            session
                .execution_config
                .native_volume_hma_cross
                .hma_cross
                .take_profit_ticks
        }
        NativeStrategyKind::VolumeAdaptiveEmaCross => {
            session
                .execution_config
                .native_volume_ema_cross
                .ema_cross
                .take_profit_ticks
        }
        NativeStrategyKind::Adx => session.execution_config.native_adx.take_profit_ticks,
    }
}

fn current_native_fixed_take_profit_offset(session: &SessionState) -> Option<f64> {
    price_offset_from_ticks(
        current_native_fixed_take_profit_ticks(session),
        session.market.tick_size,
    )
}

fn current_native_fixed_stop_ticks(session: &SessionState) -> f64 {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => session.execution_config.native_hma.stop_loss_ticks,
        NativeStrategyKind::EmaCross => session.execution_config.native_ema.stop_loss_ticks,
        NativeStrategyKind::HmaCross => session.execution_config.native_hma_cross.stop_loss_ticks,
        NativeStrategyKind::HeikinAshiColor => 0.0,
        NativeStrategyKind::VolumeAdaptiveHmaCross => {
            session
                .execution_config
                .native_volume_hma_cross
                .hma_cross
                .stop_loss_ticks
        }
        NativeStrategyKind::VolumeAdaptiveEmaCross => {
            session
                .execution_config
                .native_volume_ema_cross
                .ema_cross
                .stop_loss_ticks
        }
        NativeStrategyKind::Adx => session.execution_config.native_adx.stop_loss_ticks,
    }
}

#[derive(Debug, Clone, Copy)]
struct NativeAutoTrailOffsets {
    stop_loss: f64,
    trigger: f64,
    freq: f64,
}

fn active_native_uses_trailing_stop(session: &SessionState) -> bool {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => session.execution_config.native_hma.use_trailing_stop,
        NativeStrategyKind::EmaCross => session.execution_config.native_ema.use_trailing_stop,
        NativeStrategyKind::HmaCross => session.execution_config.native_hma_cross.use_trailing_stop,
        NativeStrategyKind::HeikinAshiColor => false,
        NativeStrategyKind::VolumeAdaptiveHmaCross => {
            session
                .execution_config
                .native_volume_hma_cross
                .hma_cross
                .use_trailing_stop
        }
        NativeStrategyKind::VolumeAdaptiveEmaCross => {
            session
                .execution_config
                .native_volume_ema_cross
                .ema_cross
                .use_trailing_stop
        }
        NativeStrategyKind::Adx => session.execution_config.native_adx.use_trailing_stop,
    }
}

fn current_native_trail_trigger_ticks(session: &SessionState) -> f64 {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => session.execution_config.native_hma.trail_trigger_ticks,
        NativeStrategyKind::EmaCross => session.execution_config.native_ema.trail_trigger_ticks,
        NativeStrategyKind::HmaCross => {
            session
                .execution_config
                .native_hma_cross
                .trail_trigger_ticks
        }
        NativeStrategyKind::HeikinAshiColor => 0.0,
        NativeStrategyKind::VolumeAdaptiveHmaCross => {
            session
                .execution_config
                .native_volume_hma_cross
                .hma_cross
                .trail_trigger_ticks
        }
        NativeStrategyKind::VolumeAdaptiveEmaCross => {
            session
                .execution_config
                .native_volume_ema_cross
                .ema_cross
                .trail_trigger_ticks
        }
        NativeStrategyKind::Adx => session.execution_config.native_adx.trail_trigger_ticks,
    }
}

fn current_native_trail_offset_ticks(session: &SessionState) -> f64 {
    match session.execution_config.native_strategy {
        NativeStrategyKind::HmaAngle => session.execution_config.native_hma.trail_offset_ticks,
        NativeStrategyKind::EmaCross => session.execution_config.native_ema.trail_offset_ticks,
        NativeStrategyKind::HmaCross => {
            session.execution_config.native_hma_cross.trail_offset_ticks
        }
        NativeStrategyKind::HeikinAshiColor => 0.0,
        NativeStrategyKind::VolumeAdaptiveHmaCross => {
            session
                .execution_config
                .native_volume_hma_cross
                .hma_cross
                .trail_offset_ticks
        }
        NativeStrategyKind::VolumeAdaptiveEmaCross => {
            session
                .execution_config
                .native_volume_ema_cross
                .ema_cross
                .trail_offset_ticks
        }
        NativeStrategyKind::Adx => session.execution_config.native_adx.trail_offset_ticks,
    }
}

fn current_native_fixed_stop_offset(session: &SessionState) -> Option<f64> {
    price_offset_from_ticks(
        current_native_fixed_stop_ticks(session),
        session.market.tick_size,
    )
}

pub(super) fn price_offset_from_ticks(ticks: f64, tick_size: Option<f64>) -> Option<f64> {
    let tick_size = tick_size.filter(|tick| tick.is_finite() && *tick > 0.0)?;
    if ticks <= 0.0 {
        return None;
    }
    Some(ticks * tick_size)
}

pub(super) fn signed_profit_target_offset(order_action: &str, offset: f64) -> f64 {
    if order_action.eq_ignore_ascii_case("Buy") {
        offset
    } else {
        -offset
    }
}

pub(super) fn signed_stop_loss_offset(order_action: &str, offset: f64) -> f64 {
    if order_action.eq_ignore_ascii_case("Buy") {
        -offset
    } else {
        offset
    }
}

pub(crate) fn native_order_strategy_enabled(session: &SessionState) -> bool {
    let lua_replay = session.execution_config.kind == StrategyKind::Lua
        && session.session_kind == crate::broker::SessionKind::Replay
        && session.replay_enabled
        && !session.hosted_replay_orders
        && session.execution_config.native_execution_path == NativeExecutionPath::Guarded;
    if session.execution_config.kind != StrategyKind::Native && !lua_replay {
        return false;
    }
    active_native_uses_trailing_stop(session)
        || current_native_fixed_take_profit_ticks(session) > 0.0
        || current_native_fixed_stop_ticks(session) > 0.0
}

fn current_native_auto_trail_offsets(
    session: &SessionState,
) -> Result<Option<NativeAutoTrailOffsets>> {
    if !active_native_uses_trailing_stop(session) {
        return Ok(None);
    }

    let trigger_ticks = current_native_trail_trigger_ticks(session);
    let offset_ticks = current_native_trail_offset_ticks(session);
    if trigger_ticks <= 0.0 || offset_ticks <= 0.0 {
        return Ok(None);
    }

    let tick_size = session
        .market
        .tick_size
        .filter(|tick| tick.is_finite() && *tick > 0.0)
        .context("order-strategy auto-trail requires a valid market tick size")?;

    Ok(Some(NativeAutoTrailOffsets {
        stop_loss: offset_ticks * tick_size,
        trigger: trigger_ticks * tick_size,
        freq: tick_size,
    }))
}

pub(super) fn build_order_strategy_request(
    session: &mut SessionState,
    account: &AccountInfo,
    contract: &ContractSuggestion,
    order_action: &str,
    entry_order_qty: i32,
    target_qty: i32,
    reason_suffix: Option<&str>,
    interrupt_order_strategy_id: Option<i64>,
    cancel_order_ids: Vec<i64>,
) -> Result<PendingOrderStrategyTransition> {
    let take_profit_ticks = current_native_fixed_take_profit_ticks(session);
    let stop_loss_ticks = current_native_fixed_stop_ticks(session);
    let auto_trail = current_native_auto_trail_offsets(session)?;
    if take_profit_ticks <= 0.0 && stop_loss_ticks <= 0.0 && auto_trail.is_none() {
        bail!("order-strategy entry requires a fixed take-profit, stop-loss, or auto-trail");
    }
    let take_profit_offset = current_native_fixed_take_profit_offset(session);
    let stop_loss_offset = current_native_fixed_stop_offset(session);
    if (take_profit_ticks > 0.0 && take_profit_offset.is_none())
        || (stop_loss_ticks > 0.0 && stop_loss_offset.is_none())
    {
        bail!("order-strategy entry requires a valid market tick size for TP/SL offsets");
    }
    let bracket_stop_offset = stop_loss_offset
        .or_else(|| auto_trail.map(|auto_trail| auto_trail.trigger + auto_trail.stop_loss));
    let bracket_qty = target_qty.abs().max(1);
    let mut bracket = json!({
        "qty": bracket_qty,
        "trailingStop": false,
    });
    if let Some(offset) = take_profit_offset {
        bracket["profitTarget"] = json!(signed_profit_target_offset(order_action, offset));
    }
    if let Some(offset) = bracket_stop_offset {
        bracket["stopLoss"] = json!(signed_stop_loss_offset(order_action, offset));
    }
    if let Some(auto_trail) = auto_trail {
        bracket["autoTrail"] = json!({
            "stopLoss": auto_trail.stop_loss,
            "trigger": auto_trail.trigger,
            "freq": auto_trail.freq,
        });
    }

    let params = json!({
        "entryVersion": {
            "orderQty": entry_order_qty,
            "orderType": "Market",
            "timeInForce": session.cfg.time_in_force,
        },
        "brackets": [bracket],
    });
    let uuid = next_strategy_cl_ord_id(session, "strategy");
    let key = StrategyProtectionKey {
        account_id: account.id,
        contract_id: contract.id,
    };
    let mut payload = json!({
        "accountSpec": account.name,
        "accountId": account.id,
        "symbol": contract.name,
        "action": order_action,
        "orderStrategyTypeId": 2,
        "params": params.to_string(),
        "uuid": uuid,
    });
    if let Some(custom_tag50) = empty_as_none(&session.cfg.custom_tag50) {
        if let Some(obj) = payload.as_object_mut() {
            obj.insert(
                "customTag50".to_string(),
                Value::String(custom_tag50.to_string()),
            );
        }
    }
    let reference_price = session.market.bars.last().map(|bar| bar.close);
    let take_profit_price = reference_price.and_then(|price| {
        take_profit_offset.map(|offset| price + signed_profit_target_offset(order_action, offset))
    });
    let stop_price = reference_price.and_then(|price| {
        bracket_stop_offset.map(|offset| price + signed_stop_loss_offset(order_action, offset))
    });

    Ok(PendingOrderStrategyTransition {
        simulate: session.replay_enabled && !session.hosted_replay_orders,
        uuid,
        payload,
        interrupt_order_strategy_id,
        cancel_order_ids,
        order_action: order_action.to_string(),
        entry_order_qty,
        target_qty,
        contract_name: contract.name.clone(),
        account_name: account.name.clone(),
        reference_ts_ns: session.market.bars.last().map(|bar| bar.ts_ns),
        reference_price,
        take_profit_price,
        stop_price,
        replay_auto_trail: auto_trail.map(|auto_trail| ReplayAutoTrail {
            trigger_offset: auto_trail.trigger,
            stop_offset: auto_trail.stop_loss,
            frequency: auto_trail.freq,
        }),
        reason_suffix: reason_suffix.map(ToString::to_string),
        key,
    })
}

pub(crate) fn build_market_order_request(
    session: &mut SessionState,
    account: &AccountInfo,
    contract: &ContractSuggestion,
    order_action: &str,
    order_qty: i32,
    action_label: &str,
    automated: bool,
    reason_suffix: Option<&str>,
    target_qty: Option<i32>,
    interrupt_order_strategy_id: Option<i64>,
    cancel_order_ids: Vec<i64>,
) -> PendingMarketOrder {
    let cl_ord_id = if automated {
        next_strategy_cl_ord_id(session, "entry")
    } else {
        next_unattributed_cl_ord_id(session, "entry")
    };
    let current_qty = session
        .user_store
        .contract_position_qty(account.id, contract)
        .unwrap_or(0.0)
        .round() as i32;
    let simulated_next_qty = target_qty.unwrap_or_else(|| {
        current_qty
            + if order_action.eq_ignore_ascii_case("Buy") {
                order_qty
            } else {
                -order_qty
            }
    });
    let payload = with_cl_ord_id(
        json!({
            "accountSpec": account.name,
            "accountId": account.id,
            "action": order_action,
            "symbol": contract.name,
            "orderQty": order_qty,
            "orderType": "Market",
            "timeInForce": session.cfg.time_in_force,
            "isAutomated": automated
        }),
        Some(cl_ord_id.as_str()),
    );

    PendingMarketOrder {
        simulate: session.replay_enabled && !session.hosted_replay_orders,
        cl_ord_id,
        payload,
        account_id: account.id,
        contract_id: contract.id,
        interrupt_order_strategy_id,
        cancel_order_ids,
        action_label: action_label.to_string(),
        order_action: order_action.to_string(),
        order_qty,
        contract_name: contract.name.clone(),
        account_name: account.name.clone(),
        reference_ts_ns: session.market.bars.last().map(|bar| bar.ts_ns),
        reference_price: session.market.bars.last().map(|bar| bar.close),
        simulated_next_qty,
        reason_suffix: reason_suffix.map(ToString::to_string),
        target_qty,
    }
}

pub(super) fn build_liquidation_request(
    session: &mut SessionState,
    account: &AccountInfo,
    contract: &ContractSuggestion,
    automated: bool,
    target_qty: Option<i32>,
    interrupt_order_strategy_id: Option<i64>,
    cancel_order_ids: Vec<i64>,
) -> PendingLiquidation {
    PendingLiquidation {
        simulate: session.replay_enabled && !session.hosted_replay_orders,
        request_id: if automated {
            next_strategy_cl_ord_id(session, "liquidate")
        } else {
            next_unattributed_cl_ord_id(session, "liquidate")
        },
        payload: json!({
            "accountId": account.id,
            "contractId": contract.id,
            "admin": false,
            "isAutomated": automated,
        }),
        account_id: account.id,
        contract_id: contract.id,
        account_name: account.name.clone(),
        contract_name: contract.name.clone(),
        reference_ts_ns: session.market.bars.last().map(|bar| bar.ts_ns),
        reference_price: session.market.bars.last().map(|bar| bar.close),
        target_qty,
        interrupt_order_strategy_id,
        cancel_order_ids,
    }
}
