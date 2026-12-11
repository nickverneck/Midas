//! Small, deterministic OHLC execution model for direct RL policies that choose
//! an exit profile as part of each new long/short signal.

use midas_env::env::{EnvConfig, StepContext};

pub(crate) const ACTION_DIM: usize = 8;
pub(crate) const ACTION_SCHEMA: &str = "target-side-exit-profile-v1";
pub(crate) const EXIT_FILL_POLICY: &str = "stop-first; gap-through-levels-fill-at-open";
pub(crate) const ENTRY_POLICY: &str = "policy-action-fills-at-close; protection-starts-next-bar";
pub(crate) const TERMINAL_POLICY: &str = "process protective exits; flatten any remaining position at the final close with exit costs; skip final-bar target actions";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExitProfile {
    None,
    FixedAtr,
    TrailingAtr,
}

impl ExitProfile {
    pub(crate) fn from_action(action: usize) -> Option<Self> {
        match action {
            0 | 3 => Some(Self::None),
            1 | 4 => Some(Self::FixedAtr),
            2 | 5 => Some(Self::TrailingAtr),
            _ => None,
        }
    }

    pub(crate) fn index(self) -> usize {
        match self {
            Self::None => 0,
            Self::FixedAtr => 1,
            Self::TrailingAtr => 2,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::FixedAtr => "fixed-1atr-stop-1_5atr-target",
            Self::TrailingAtr => "trailing-1atr-stop",
        }
    }
}

pub(crate) fn action_catalog() -> serde_json::Value {
    serde_json::json!({
        "schemaVersion": 1,
        "schema": ACTION_SCHEMA,
        "observationSchema": crate::data::OBSERVATION_SCHEMA_PROTECTED,
        "observationFeatures": ["active_profile_index_normalized", "distance_to_stop_normalized_by_current_atr"],
        "inferenceSupport": "training-only; inspect_rl_policy and web backtest consumers do not support this action schema yet",
        "profileSelection": "chosen on entry or reversal; same-side target actions preserve the active profile; hold preserves position/profile",
        "maxAbsolutePosition": 1,
        "marginMode": "per-contract",
        "actions": [
            { "index": 0, "name": "long", "profile": "none" },
            { "index": 1, "name": "long", "profile": "fixed-1atr-stop-1_5atr-target" },
            { "index": 2, "name": "long", "profile": "trailing-1atr-stop" },
            { "index": 3, "name": "short", "profile": "none" },
            { "index": 4, "name": "short", "profile": "fixed-1atr-stop-1_5atr-target" },
            { "index": 5, "name": "short", "profile": "trailing-1atr-stop" },
            { "index": 6, "name": "hold", "profile": null },
            { "index": 7, "name": "flat", "profile": null }
        ],
        "profiles": [
            {
                "id": 0,
                "name": ExitProfile::None.label(),
                "stopAtr": null,
                "targetAtr": null,
                "trailingDistanceAtr": null
            },
            {
                "id": 1,
                "name": ExitProfile::FixedAtr.label(),
                "stopAtr": 1.0,
                "targetAtr": 1.5,
                "trailingDistanceAtr": null
            },
            {
                "id": 2,
                "name": ExitProfile::TrailingAtr.label(),
                "stopAtr": 1.0,
                "targetAtr": null,
                "trailingDistanceAtr": 1.0
            }
        ],
        "atr": { "period": 14, "method": "Wilder", "priceSource": "execution OHLC" },
        "entryPolicy": ENTRY_POLICY,
        "terminalPositionPolicy": TERMINAL_POLICY,
        "intrabarFillPolicy": EXIT_FILL_POLICY,
        "trailUpdatePolicy": "check prior stop first; update from current bar extremes for next bar",
        "rewardPolicy": "net equity change after commission and fixed slippage; $1000 margin violation penalty; no additional drawdown or hold-duration shaping"
    })
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PortfolioStep {
    pub(crate) reward: f64,
    pub(crate) pnl_change: f64,
    pub(crate) realized_pnl_change: f64,
    pub(crate) commission_paid: f64,
    pub(crate) slippage_paid: f64,
    pub(crate) equity: f64,
    pub(crate) entries: usize,
    pub(crate) exits: usize,
    pub(crate) flips: usize,
    pub(crate) profile_entry: Option<usize>,
    pub(crate) trade_bars: usize,
}

pub(crate) struct ProtectedPortfolio {
    cash: f64,
    position: i32,
    entry_price: f64,
    entry_atr: f64,
    active_profile: ExitProfile,
    stop_price: Option<f64>,
    target_price: Option<f64>,
    best_favorable_price: f64,
    realized_pnl: f64,
    last_close: f64,
    entry_step: Option<usize>,
    commission_round_turn: f64,
    slippage_per_contract: f64,
    contract_multiplier: f64,
    margin_per_contract: f64,
}

impl ProtectedPortfolio {
    pub(crate) fn new(initial_price: f64, initial_balance: f64, cfg: &EnvConfig) -> Self {
        Self {
            cash: initial_balance,
            position: 0,
            entry_price: initial_price,
            entry_atr: 0.0,
            active_profile: ExitProfile::None,
            stop_price: None,
            target_price: None,
            best_favorable_price: initial_price,
            realized_pnl: 0.0,
            last_close: initial_price,
            entry_step: None,
            commission_round_turn: cfg.commission_round_turn,
            slippage_per_contract: cfg.slippage_per_contract,
            contract_multiplier: if cfg.contract_multiplier > 0.0 {
                cfg.contract_multiplier
            } else {
                1.0
            },
            margin_per_contract: cfg.margin_per_contract.max(0.0),
        }
    }

    pub(crate) fn position(&self) -> i32 {
        self.position
    }

    pub(crate) fn equity(&self) -> f64 {
        self.cash
            + (self.last_close - self.entry_price) * self.position as f64 * self.contract_multiplier
    }

    pub(crate) fn unrealized_pnl(&self) -> f64 {
        (self.last_close - self.entry_price) * self.position as f64 * self.contract_multiplier
    }

    pub(crate) fn realized_pnl(&self) -> f64 {
        self.realized_pnl
    }

    pub(crate) fn profile_index(&self) -> usize {
        if self.position == 0 {
            0
        } else {
            self.active_profile.index()
        }
    }

    pub(crate) fn normalized_stop_distance(&self, atr: f64) -> f64 {
        let Some(stop) = self.stop_price else {
            return 0.0;
        };
        if !atr.is_finite() || atr <= 1e-12 {
            return 0.0;
        }
        ((self.last_close - stop).abs() / atr).clamp(0.0, 8.0) / 8.0
    }

    /// Process a completed bar's protective exits, then apply a direct target
    /// side action at its close. Newly opened profiles first see the next bar.
    pub(crate) fn step(
        &mut self,
        action_idx: Option<usize>,
        index: usize,
        open: f64,
        high: f64,
        low: f64,
        close: f64,
        atr: f64,
        ctx: StepContext,
        cfg: &EnvConfig,
    ) -> PortfolioStep {
        let equity_before = self.equity();
        let realized_before = self.realized_pnl;
        let mut commission_paid = 0.0;
        let mut slippage_paid = 0.0;
        let mut entries = 0;
        let mut exits = 0;
        let mut flips = 0;
        let mut trade_bars = 0;
        let mut profile_entry = None;
        let mut violation = false;

        if self.position != 0 {
            if let Some(fill_price) = self.protective_fill(open, high, low) {
                let (commission, slippage) = self.close_at(fill_price);
                commission_paid += commission;
                slippage_paid += slippage;
                exits += 1;
                trade_bars += self.close_trade_at_step(index);
            }
        }

        // The old trail is checked above. Current-bar extremes can only move a
        // trailing stop for the following bar, so the same extreme cannot both
        // activate and trigger the updated stop.
        if self.position != 0 && self.active_profile == ExitProfile::TrailingAtr {
            if self.position > 0 {
                self.best_favorable_price = self.best_favorable_price.max(high);
                let next_stop = self.best_favorable_price - self.entry_atr;
                self.stop_price = Some(self.stop_price.map_or(next_stop, |old| old.max(next_stop)));
            } else {
                self.best_favorable_price = self.best_favorable_price.min(low);
                let next_stop = self.best_favorable_price + self.entry_atr;
                self.stop_price = Some(self.stop_price.map_or(next_stop, |old| old.min(next_stop)));
            }
        }

        self.last_close = close;
        let close_soon = cfg.auto_close_minutes_before_close >= 0.0
            && ctx.minutes_to_close.is_some_and(|minutes| {
                minutes.is_finite()
                    && minutes >= 0.0
                    && minutes <= cfg.auto_close_minutes_before_close
            });
        if self.position != 0 && (close_soon || action_idx.is_none()) {
            let (commission, slippage) = self.close_at(close);
            commission_paid += commission;
            slippage_paid += slippage;
            exits += 1;
            trade_bars += self.close_trade_at_step(index);
        }

        if let Some(action_idx) = action_idx.filter(|_| !close_soon && ctx.session_open) {
            let (target, profile) = decode_action(action_idx, self.position);
            if target != self.position {
                let prior_sign = self.position.signum();
                if self.position != 0 {
                    let (commission, slippage) = self.close_at(close);
                    commission_paid += commission;
                    slippage_paid += slippage;
                    exits += 1;
                    trade_bars += self.close_trade_at_step(index);
                }
                if target != 0 {
                    if cfg.enforce_margin
                        && (!ctx.margin_ok || self.equity() < self.margin_per_contract)
                    {
                        violation = true;
                    } else {
                        let selected_profile = profile.unwrap_or(ExitProfile::None);
                        let selected_atr = if atr.is_finite() && atr > 1e-12 {
                            atr
                        } else {
                            0.0
                        };
                        let selected_profile = if selected_atr > 0.0 {
                            selected_profile
                        } else {
                            ExitProfile::None
                        };
                        self.open_at(
                            target.signum(),
                            close,
                            selected_atr,
                            selected_profile,
                            index,
                        );
                        let (commission, slippage) = self.charge_side_cost();
                        self.cash -= commission + slippage;
                        commission_paid += commission;
                        slippage_paid += slippage;
                        entries += 1;
                        profile_entry = Some(self.active_profile.index());
                    }
                    if prior_sign != 0 && prior_sign != target.signum() && self.position != 0 {
                        flips += 1;
                    }
                }
            }
        }

        let equity = self.equity();
        let mut pnl_change = equity - equity_before;
        let mut reward = pnl_change;
        if violation {
            reward -= 1000.0;
        }
        // Retained for parity with the existing environment contract; profile
        // mode uses equity change as reward and keeps gross realized P&L separate.
        if !reward.is_finite() {
            reward = -1000.0;
            pnl_change = 0.0;
        }
        PortfolioStep {
            reward,
            pnl_change,
            realized_pnl_change: self.realized_pnl - realized_before,
            commission_paid,
            slippage_paid,
            equity,
            entries,
            exits,
            flips,
            profile_entry,
            trade_bars,
        }
    }

    fn protective_fill(&self, open: f64, high: f64, low: f64) -> Option<f64> {
        if self.position > 0 {
            let stop = self.stop_price;
            let target = self.target_price;
            if stop.is_some_and(|price| open <= price) {
                return Some(open);
            }
            if target.is_some_and(|price| open >= price) {
                return Some(open);
            }
            // Conservative OHLC ambiguity policy: stop wins if both levels are
            // touched inside one candle.
            if stop.is_some_and(|price| low <= price) {
                return stop;
            }
            if target.is_some_and(|price| high >= price) {
                return target;
            }
        } else if self.position < 0 {
            let stop = self.stop_price;
            let target = self.target_price;
            if stop.is_some_and(|price| open >= price) {
                return Some(open);
            }
            if target.is_some_and(|price| open <= price) {
                return Some(open);
            }
            if stop.is_some_and(|price| high >= price) {
                return stop;
            }
            if target.is_some_and(|price| low <= price) {
                return target;
            }
        }
        None
    }

    fn open_at(&mut self, side: i32, price: f64, atr: f64, profile: ExitProfile, index: usize) {
        self.position = side;
        self.entry_price = price;
        self.entry_atr = atr;
        self.active_profile = profile;
        self.best_favorable_price = price;
        self.entry_step = Some(index);
        match (side, profile) {
            (1, ExitProfile::FixedAtr) => {
                self.stop_price = Some(price - atr);
                self.target_price = Some(price + 1.5 * atr);
            }
            (-1, ExitProfile::FixedAtr) => {
                self.stop_price = Some(price + atr);
                self.target_price = Some(price - 1.5 * atr);
            }
            (1, ExitProfile::TrailingAtr) => {
                self.stop_price = Some(price - atr);
                self.target_price = None;
            }
            (-1, ExitProfile::TrailingAtr) => {
                self.stop_price = Some(price + atr);
                self.target_price = None;
            }
            _ => {
                self.stop_price = None;
                self.target_price = None;
            }
        }
    }

    fn close_at(&mut self, price: f64) -> (f64, f64) {
        let gross = (price - self.entry_price) * self.position as f64 * self.contract_multiplier;
        self.cash += gross;
        self.realized_pnl += gross;
        let (commission, slippage) = self.charge_side_cost();
        self.cash -= commission + slippage;
        self.position = 0;
        self.active_profile = ExitProfile::None;
        self.stop_price = None;
        self.target_price = None;
        (commission, slippage)
    }

    fn charge_side_cost(&self) -> (f64, f64) {
        (
            self.commission_round_turn.max(0.0) / 2.0,
            self.slippage_per_contract.max(0.0),
        )
    }

    fn close_trade_at_step(&mut self, index: usize) -> usize {
        self.entry_step
            .take()
            .map(|start| index.saturating_sub(start).max(1))
            .unwrap_or(0)
    }
}

fn decode_action(action: usize, current_position: i32) -> (i32, Option<ExitProfile>) {
    match action {
        0..=2 => (1, ExitProfile::from_action(action)),
        3..=5 => (-1, ExitProfile::from_action(action)),
        6 => (current_position, None),
        7 => (0, None),
        _ => (current_position, None),
    }
}
