#[path = "candle/grpo.rs"]
mod grpo;
#[path = "candle/logging.rs"]
mod logging;
#[path = "candle/model.rs"]
mod model;
#[path = "candle/ppo.rs"]
mod ppo;
#[path = "candle/protection.rs"]
mod protection;
#[path = "candle/rollout.rs"]
mod rollout;
#[path = "candle/runtime.rs"]
mod runtime;
#[path = "candle/util.rs"]
mod util;

use anyhow::{Context, bail, ensure};
use candle_core::{DType, Device};
use candle_nn::{AdamW, Optimizer, ParamsAdamW, VarBuilder, VarMap};
use midas_env::bars::BarSelection;
use midas_env::env::{EnvConfig, MarginMode};
use midas_env::ml;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng, seq::SliceRandom};
use std::time::Instant;

use crate::args::Args;
use crate::common;
use grpo::{GrpoConfig, average_grpo_losses, grpo_update};
use logging::{format_duration, write_rl_log_row};
use model::build_value;
use ppo::{PpoConfig, average_losses, ppo_update};
pub(crate) use protection::ACTION_DIM as PROTECTED_ACTION_DIM;
use protection::action_catalog;
use rollout::{
    PROTECTED_MIN_WINDOW_BARS, RolloutConfig, average_metrics, compute_grpo_advantages, rollout,
    rollout_group, summarize_batch, summarize_group,
};
use runtime::{print_device, resolve_device, runtime_from_device};

#[allow(unused_imports)]
pub(crate) use model::{Mlp, build_policy, load_checkpoint};

pub fn run(args: Args, mut stack: ml::ResolvedTrainingStack) -> anyhow::Result<()> {
    ensure!(
        !args.slow_ema_context || args.learn_exit_profiles,
        "--slow-ema-context requires --learn-exit-profiles"
    );
    if args.learn_exit_profiles {
        ensure!(
            args.initial_balance.is_finite() && args.initial_balance > 0.0,
            "protected RL requires a finite positive --initial-balance"
        );
    }
    std::fs::create_dir_all(&args.outdir)?;
    println!("info: run directory {}", args.outdir.display());

    if args.learn_exit_profiles && args.load_checkpoint.is_some() {
        bail!(
            "--learn-exit-profiles cannot resume a checkpoint until its action schema is explicitly matched."
        );
    }

    if !(0.0..1.0).contains(&args.dropout) {
        bail!("--dropout must be in [0, 1), got {}", args.dropout);
    }

    let device = resolve_device(stack.requested_runtime)?;
    stack.effective_runtime = runtime_from_device(&device);
    let observation_schema = if args.slow_ema_context {
        crate::data::OBSERVATION_SCHEMA_PROTECTED_SLOW_EMA
    } else if args.learn_exit_profiles {
        crate::data::OBSERVATION_SCHEMA_PROTECTED
    } else {
        crate::data::OBSERVATION_SCHEMA_NORMALIZED
    };
    ml::write_run_metadata(
        &args.outdir.join("training_stack.json"),
        &stack,
        Some(&args.algorithm),
        Some(observation_schema),
    )?;
    println!(
        "info: effective runtime resolved to {}",
        stack.effective_runtime
    );
    print_device(&device);

    let seed = args.seed.unwrap_or_else(|| rand::thread_rng().r#gen());
    if matches!(device, Device::Cpu) && args.dropout > 0.0 {
        bail!(
            "Candle CPU deterministic mode requires --dropout 0 because the CPU dropout RNG is not seedable"
        );
    }
    if matches!(device, Device::Cpu) {
        println!("info: candle CPU uses host-seeded model initialization and StdRng rollouts");
    } else if let Err(err) = device.set_seed(seed) {
        println!("info: candle device seeding unavailable: {err}");
    }
    let mut rng = StdRng::seed_from_u64(seed);

    let (train_path, val_path, test_path) = common::resolve_paths(&args)?;
    let train_symbol = crate::data::read_symbol(&train_path)
        .with_context(|| format!("read symbol from {}", train_path.display()))?;
    let (margin_cfg, session_cfg) = common::load_symbol_config(&args.symbol_config, &train_symbol)?;
    let use_globex = if let Some(session) = session_cfg {
        match session.as_str() {
            "rth" => false,
            "globex" => true,
            _ => !args.rth,
        }
    } else {
        !args.rth
    };
    let bar_selection = BarSelection {
        bar_kind: args.bar_kind,
        volume_bar_size: args.volume_bar_size,
        price_source: args.price_source,
    };
    let load_dataset = |path: &std::path::Path| {
        if args.learn_exit_profiles {
            crate::data::load_protected_dataset(
                path,
                use_globex,
                bar_selection,
                args.slow_ema_context,
            )
        } else {
            crate::data::load_dataset_with_schema_and_bars(
                path,
                use_globex,
                crate::data::ObservationSchema::NormalizedV2,
                bar_selection,
            )
        }
    };
    let train = load_dataset(&train_path)?;
    let val = load_dataset(&val_path)?;
    let test = load_dataset(&test_path)?;

    let margin_mode = if args.learn_exit_profiles {
        MarginMode::PerContract
    } else {
        match args.margin_mode.as_str() {
            "per-contract" => MarginMode::PerContract,
            "price" => MarginMode::Price,
            _ => common::infer_margin_mode(&train_symbol, margin_cfg),
        }
    };
    let contract_multiplier = if args.learn_exit_profiles {
        args.protection_contract_multiplier
            .filter(|value| value.is_finite() && *value > 0.0)
            .context(
                "protected RL requires an explicit positive --protection-contract-multiplier",
            )?
    } else if args.contract_multiplier > 0.0 {
        args.contract_multiplier
    } else {
        1.0
    };
    let margin_per_contract = if args.learn_exit_profiles {
        args.protection_margin_per_contract
            .filter(|value| value.is_finite() && *value > 0.0)
            .context(
                "protected RL requires an explicit positive --protection-margin-per-contract",
            )?
    } else {
        args.margin_per_contract
            .or(margin_cfg)
            .unwrap_or_else(|| common::infer_margin(&train_symbol))
    };

    let train = train.with_session(use_globex);
    let val = val.with_session(use_globex);
    let test = test.with_session(use_globex);

    let full_file = if args.parquet.is_some() {
        args.full_file
    } else {
        args.full_file || !args.windowed
    };
    if args.learn_exit_profiles && args.parquet.is_none() {
        verify_protected_chronology(&train, &val, &test)?;
    }
    let raw_windows_train = if full_file {
        vec![(0, train.close.len())]
    } else {
        midas_env::sampler::windows(train.close.len(), args.window, args.step)
    };
    let raw_windows_val = if full_file {
        vec![(0, val.close.len())]
    } else {
        midas_env::sampler::windows(val.close.len(), args.window, args.step)
    };
    let raw_windows_test = if full_file {
        vec![(0, test.close.len())]
    } else {
        midas_env::sampler::windows(test.close.len(), args.window, args.step)
    };

    let feature_warmup = midas_env::features::feature_warmup_bars().max(if args.slow_ema_context {
        crate::data::SLOW_EMA_CONTEXT_WARMUP_BARS
    } else {
        0
    });
    let min_window_start = feature_warmup.saturating_sub(1);
    let adjust_windows = |label: &str, windows: Vec<(usize, usize)>| {
        let before = windows.len();
        let adjusted = midas_env::sampler::enforce_min_start(&windows, min_window_start);
        let warmup_dropped = before.saturating_sub(adjusted.len());
        if warmup_dropped > 0 {
            println!(
                "info: dropped {} {} window(s) before feature warmup ({} bars)",
                warmup_dropped, label, feature_warmup
            );
        }
        let mut adjusted = adjusted;
        if args.learn_exit_profiles {
            let before_minimum = adjusted.len();
            adjusted.retain(|(start, end)| end.saturating_sub(*start) >= PROTECTED_MIN_WINDOW_BARS);
            let too_short = before_minimum.saturating_sub(adjusted.len());
            if too_short > 0 {
                println!(
                    "info: dropped {} protected {} window(s) shorter than {} bars",
                    too_short, label, PROTECTED_MIN_WINDOW_BARS
                );
            }
        }
        adjusted
    };

    let mut train_windows = adjust_windows("train", raw_windows_train);
    let windows_val = adjust_windows("val", raw_windows_val);
    let windows_test = adjust_windows("test", raw_windows_test);

    if train_windows.is_empty() {
        anyhow::bail!(
            "no training windows available after applying feature warmup ({} bars)",
            feature_warmup
        );
    }
    if args.learn_exit_profiles {
        ensure!(
            !windows_val.is_empty() && !windows_test.is_empty(),
            "protected RL requires at least one validation and one test window after warmup"
        );
    }

    let env_cfg = EnvConfig {
        max_position: if args.learn_exit_profiles {
            1
        } else {
            args.max_position
        },
        margin_mode,
        contract_multiplier,
        margin_per_contract,
        enforce_margin: !args.disable_margin,
        drawdown_penalty: args.drawdown_penalty,
        drawdown_penalty_growth: args.drawdown_penalty_growth,
        session_close_penalty: args.session_close_penalty,
        auto_close_minutes_before_close: args.auto_close_minutes_before_close,
        max_hold_bars_positive: args.max_hold_bars_positive,
        max_hold_bars_drawdown: args.max_hold_bars_drawdown,
        hold_duration_penalty: args.hold_duration_penalty,
        hold_duration_penalty_growth: args.hold_duration_penalty_growth,
        hold_duration_penalty_positive_scale: args.hold_duration_penalty_positive_scale,
        hold_duration_penalty_negative_scale: args.hold_duration_penalty_negative_scale,
        min_hold_bars: args.min_hold_bars,
        early_exit_penalty: args.early_exit_penalty,
        early_flip_penalty: args.early_flip_penalty,
        invalid_revert_penalty: args.invalid_revert_penalty,
        invalid_revert_penalty_growth: args.invalid_revert_penalty_growth,
        flat_hold_penalty: args.flat_hold_penalty,
        flat_hold_penalty_growth: args.flat_hold_penalty_growth,
        max_flat_hold_bars: args.max_flat_hold_bars,
        ..EnvConfig::default()
    };

    let mut protection_catalog = if args.learn_exit_profiles {
        let mut catalog = action_catalog();
        catalog["positionSizing"] =
            serde_json::json!("one contract maximum; actions target long, short, hold, or flat");
        catalog["contractMultiplier"] = serde_json::json!(env_cfg.contract_multiplier);
        catalog["marginPerContract"] = serde_json::json!(env_cfg.margin_per_contract);
        catalog["startingBalance"] = serde_json::json!(args.initial_balance);
        catalog["observationSchema"] = serde_json::json!(observation_schema);
        catalog["slowEmaContext"] = serde_json::json!({
            "enabled": args.slow_ema_context,
            "periods": if args.slow_ema_context { vec![560, 612] } else { Vec::<usize>::new() },
            "warmupBars": if args.slow_ema_context { crate::data::SLOW_EMA_CONTEXT_WARMUP_BARS } else { 0 },
            "features": if args.slow_ema_context {
                crate::data::SLOW_EMA_CONTEXT_FEATURE_NAMES.to_vec()
            } else {
                Vec::<&str>::new()
            },
        });
        catalog["commissionRoundTurn"] = serde_json::json!(env_cfg.commission_round_turn);
        catalog["slippagePerContractPerSide"] = serde_json::json!(env_cfg.slippage_per_contract);
        std::fs::write(
            args.outdir.join("protection_profiles.json"),
            format!("{}\n", serde_json::to_string_pretty(&catalog)?),
        )?;
        let stack_path = args.outdir.join("training_stack.json");
        let mut stack_metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&stack_path)?)?;
        stack_metadata["actionSchema"] = serde_json::json!(protection::ACTION_SCHEMA);
        stack_metadata["protectionProfiles"] = serde_json::json!("protection_profiles.json");
        std::fs::write(
            stack_path,
            format!("{}\n", serde_json::to_string_pretty(&stack_metadata)?),
        )?;
        Some(catalog)
    } else {
        None
    };

    let obs_dim = train.obs_dim + if args.learn_exit_profiles { 2 } else { 0 };
    let action_dim = if args.learn_exit_profiles {
        PROTECTED_ACTION_DIM
    } else {
        4usize
    };
    let use_grpo = args.algorithm == "grpo";

    let mut varmap = VarMap::new();
    model::initialize_seeded_mlp(
        &mut varmap,
        "policy",
        obs_dim,
        args.hidden,
        args.layers,
        action_dim,
        &mut rng,
        &device,
    )?;
    if !use_grpo {
        model::initialize_seeded_mlp(
            &mut varmap,
            "value",
            obs_dim,
            args.hidden,
            args.layers,
            1,
            &mut rng,
            &device,
        )?;
    }
    let var_builder = VarBuilder::from_varmap(&varmap, DType::F32, &device);
    let policy = build_policy(
        var_builder.pp("policy"),
        obs_dim,
        args.hidden,
        args.layers,
        action_dim,
        args.dropout,
    )?;
    let value = if use_grpo {
        None
    } else {
        Some(build_value(
            var_builder.pp("value"),
            obs_dim,
            args.hidden,
            args.layers,
            args.dropout,
        )?)
    };

    if args.dropout > 0.0 {
        println!(
            "info: candle dropout set to {:.3} on hidden layers during training; eval/test disable dropout",
            args.dropout
        );
    }

    if let Some(path) = &args.load_checkpoint {
        load_checkpoint(&mut varmap, path)?;
        println!("info: loaded checkpoint {}", path.display());
    }

    let mut opt = AdamW::new(
        varmap.all_vars(),
        ParamsAdamW {
            lr: args.lr,
            ..Default::default()
        },
    )
    .context("build candle optimizer")?;

    let log_path = args.outdir.join("rl_log.csv");
    common::ensure_csv_header(&log_path, common::RL_LOG_HEADER_V2)?;
    let mut best_eval_fitness = f64::NEG_INFINITY;
    let mut best_eval_epoch = None;

    let rollout_cfg = RolloutConfig {
        gamma: args.gamma,
        lam: args.lam,
        initial_balance: args.initial_balance,
        ignore_session: args.ignore_session,
        learn_exit_profiles: args.learn_exit_profiles,
    };
    let ppo_cfg = PpoConfig {
        clip: args.clip,
        vf_coef: args.vf_coef,
        ent_coef: args.ent_coef,
        ppo_epochs: args.ppo_epochs,
    };
    let grpo_cfg = GrpoConfig {
        group_size: args.group_size,
        clip: args.clip,
        ent_coef: args.ent_coef,
        grpo_epochs: args.grpo_epochs,
    };

    let training_start = Instant::now();
    for epoch in 0..args.epochs {
        let epoch_start = Instant::now();
        train_windows.shuffle(&mut rng);
        let train_count = if args.train_windows == 0 {
            train_windows.len()
        } else {
            args.train_windows.min(train_windows.len())
        };

        let mut train_metrics = Vec::with_capacity(train_count);
        let mut loss_stats_ppo = Vec::with_capacity(train_count);
        let mut loss_stats_grpo = Vec::with_capacity(train_count);

        if use_grpo {
            // Train on distinct shuffled windows each epoch; each GRPO group
            // replays the same market segment with fresh stochastic actions.
            for window in train_windows.iter().take(train_count) {
                let group = rollout_group(
                    &train,
                    &[*window],
                    &policy,
                    &env_cfg,
                    &rollout_cfg,
                    true,
                    grpo_cfg.group_size,
                    &device,
                    &mut rng,
                    false,
                )?;
                let advantages = compute_grpo_advantages(&group);
                let losses =
                    grpo_update(&policy, &varmap, &mut opt, &group, &advantages, &grpo_cfg)?;
                let metrics = summarize_group(&group, args.sortino_annualization);
                train_metrics.push(metrics);
                loss_stats_grpo.push(losses);
            }
        } else {
            for window in train_windows.iter().take(train_count) {
                let batch = rollout(
                    &train,
                    *window,
                    &policy,
                    value.as_ref().expect("value network"),
                    &env_cfg,
                    &rollout_cfg,
                    true,
                    &device,
                    &mut rng,
                    false,
                )?;
                let metrics = summarize_batch(&batch, args.sortino_annualization);
                let losses = ppo_update(
                    &policy,
                    value.as_ref().expect("value network"),
                    &varmap,
                    &mut opt,
                    &batch,
                    &device,
                    &ppo_cfg,
                )?;
                train_metrics.push(metrics);
                loss_stats_ppo.push(losses);
            }
        }

        let train_summary = average_metrics(&train_metrics);

        let eval_count = if args.eval_windows == 0 {
            windows_val.len()
        } else {
            args.eval_windows.min(windows_val.len())
        };
        let mut eval_metrics = Vec::with_capacity(eval_count);
        for window in windows_val.iter().take(eval_count) {
            if use_grpo {
                let group = rollout_group(
                    &val,
                    &[*window],
                    &policy,
                    &env_cfg,
                    &rollout_cfg,
                    false,
                    1,
                    &device,
                    &mut rng,
                    true,
                )?;
                eval_metrics.push(summarize_group(&group, args.sortino_annualization));
            } else {
                let batch = rollout(
                    &val,
                    *window,
                    &policy,
                    value.as_ref().expect("value network"),
                    &env_cfg,
                    &rollout_cfg,
                    false,
                    &device,
                    &mut rng,
                    true,
                )?;
                eval_metrics.push(summarize_batch(&batch, args.sortino_annualization));
            }
        }
        let eval_summary = average_metrics(&eval_metrics);

        let probe_summary = if args.log_interval > 0 && epoch % args.log_interval == 0 {
            windows_val
                .first()
                .map(|window| {
                    if use_grpo {
                        rollout_group(
                            &val,
                            &[*window],
                            &policy,
                            &env_cfg,
                            &rollout_cfg,
                            false,
                            1,
                            &device,
                            &mut rng,
                            true,
                        )
                        .map(|group| summarize_group(&group, args.sortino_annualization))
                    } else {
                        rollout(
                            &val,
                            *window,
                            &policy,
                            value.as_ref().expect("value network"),
                            &env_cfg,
                            &rollout_cfg,
                            false,
                            &device,
                            &mut rng,
                            true,
                        )
                        .map(|batch| summarize_batch(&batch, args.sortino_annualization))
                    }
                })
                .transpose()?
        } else {
            None
        };

        let eval_fitness = (args.w_pnl * eval_summary.pnl)
            + (args.w_sortino * eval_summary.sortino)
            - (args.w_mdd * eval_summary.drawdown);
        let fitness_source = if args.fitness_use_eval {
            eval_summary
        } else {
            train_summary
        };
        let fitness = (args.w_pnl * fitness_source.pnl) + (args.w_sortino * fitness_source.sortino)
            - (args.w_mdd * fitness_source.drawdown);

        if eval_fitness > best_eval_fitness {
            best_eval_fitness = eval_fitness;
            best_eval_epoch = Some(epoch);
            let best_path = args.outdir.join("best_validation.safetensors");
            varmap.save(&best_path).with_context(|| {
                format!("save best validation checkpoint {}", best_path.display())
            })?;
            let metadata = serde_json::json!({
                "epoch": epoch,
                "eval_fitness": eval_fitness,
                "eval_pnl": eval_summary.pnl,
                "eval_sortino": eval_summary.sortino,
                "eval_drawdown": eval_summary.drawdown,
                "seed": seed,
                "action_schema": if args.learn_exit_profiles { protection::ACTION_SCHEMA } else { "legacy-incremental-v1" },
                "profile_entry_counts": eval_summary.profile_entry_counts,
            });
            if let Some(catalog) = &mut protection_catalog {
                catalog["validationAverageProfileEntriesPerWindow"] =
                    serde_json::json!(eval_summary.profile_entry_counts);
                catalog["validationActionFractions"] = serde_json::json!({
                    "long": eval_summary.buy_frac,
                    "short": eval_summary.sell_frac,
                    "hold": eval_summary.hold_frac,
                    "flat": eval_summary.revert_frac,
                });
                catalog["validationRunUsesSameDataset"] = serde_json::json!(args.parquet.is_some());
                std::fs::write(
                    args.outdir.join("protection_profiles.json"),
                    format!("{}\n", serde_json::to_string_pretty(catalog)?),
                )?;
            }
            std::fs::write(
                args.outdir.join("best_validation.json"),
                format!("{}\n", serde_json::to_string_pretty(&metadata)?),
            )?;
            println!(
                "info: new best validation checkpoint epoch {} | eval fitness {:.4} | pnl {:.2}",
                epoch, eval_fitness, eval_summary.pnl
            );
        }

        println!(
            "epoch {} | train ret {:.4} | train pnl {:.4} | eval pnl {:.4} | eval sortino {:.4} | eval mdd {:.4} | eval conf {:.3} | eval fitness {:.4} | fitness {:.4} | time {}",
            epoch,
            train_summary.ret_mean,
            train_summary.pnl,
            eval_summary.pnl,
            eval_summary.sortino,
            eval_summary.drawdown,
            eval_summary.mean_max_prob,
            eval_fitness,
            fitness,
            format_duration(epoch_start.elapsed())
        );

        if args.log_interval > 0 && epoch % args.log_interval == 0 {
            let mut file = std::fs::OpenOptions::new().append(true).open(&log_path)?;
            if use_grpo {
                let loss_summary = average_grpo_losses(&loss_stats_grpo);
                write_rl_log_row(
                    &mut file,
                    epoch,
                    "grpo",
                    &train_summary,
                    &eval_summary,
                    probe_summary.as_ref(),
                    fitness,
                    loss_summary.policy_loss,
                    None,
                    loss_summary.entropy,
                    loss_summary.total_loss,
                    loss_summary.policy_grad_norm,
                    None,
                    None,
                    Some(loss_summary.kl_div),
                    loss_summary.clip_frac,
                )?;
            } else {
                let loss_summary = average_losses(&loss_stats_ppo);
                write_rl_log_row(
                    &mut file,
                    epoch,
                    "ppo",
                    &train_summary,
                    &eval_summary,
                    probe_summary.as_ref(),
                    fitness,
                    loss_summary.policy_loss,
                    Some(loss_summary.value_loss),
                    loss_summary.entropy,
                    loss_summary.total_loss,
                    loss_summary.policy_grad_norm,
                    Some(loss_summary.value_grad_norm),
                    Some(loss_summary.approx_kl),
                    None,
                    loss_summary.clip_frac,
                )?;
            }
        }

        if args.checkpoint_every > 0 && epoch % args.checkpoint_every == 0 {
            let ckpt_path = args
                .outdir
                .join(format!("checkpoint_epoch{}.safetensors", epoch));
            varmap
                .save(&ckpt_path)
                .with_context(|| format!("save checkpoint {}", ckpt_path.display()))?;
        }
    }

    if best_eval_epoch.is_some() {
        let best_path = args.outdir.join("best_validation.safetensors");
        load_checkpoint(&mut varmap, &best_path).with_context(|| {
            format!(
                "reload best Candle validation checkpoint before test {}",
                best_path.display()
            )
        })?;
        println!(
            "info: reloaded best validation checkpoint before test/final save ({})",
            best_path.display()
        );
    }

    let eval_count = if args.eval_windows == 0 {
        windows_test.len()
    } else {
        args.eval_windows.min(windows_test.len())
    };
    let mut test_metrics = Vec::with_capacity(eval_count);
    for window in windows_test.iter().take(eval_count) {
        if use_grpo {
            let group = rollout_group(
                &test,
                &[*window],
                &policy,
                &env_cfg,
                &rollout_cfg,
                false,
                1,
                &device,
                &mut rng,
                true,
            )?;
            test_metrics.push(summarize_group(&group, args.sortino_annualization));
        } else {
            let batch = rollout(
                &test,
                *window,
                &policy,
                value.as_ref().expect("value network"),
                &env_cfg,
                &rollout_cfg,
                false,
                &device,
                &mut rng,
                true,
            )?;
            test_metrics.push(summarize_batch(&batch, args.sortino_annualization));
        }
    }
    let test_summary = average_metrics(&test_metrics);
    let evaluated_test_windows = windows_test
        .iter()
        .take(eval_count)
        .copied()
        .collect::<Vec<_>>();
    let overlapping_windows = evaluated_test_windows
        .windows(2)
        .any(|pair| pair[0].1 > pair[1].0);
    let test_time_range = evaluated_test_windows
        .first()
        .and_then(|(start, _)| {
            let end = evaluated_test_windows.last()?.1.saturating_sub(1);
            test.datetime_ns.as_ref().and_then(|timestamps| {
                timestamps
                    .get(*start)
                    .zip(timestamps.get(end))
                    .map(|(from, to)| {
                        serde_json::json!({
                            "kind": "evaluated-windows",
                            "start": timestamp_rfc3339(*from),
                            "end": timestamp_rfc3339(*to),
                        })
                    })
            })
        })
        .or_else(|| {
            test.datetime_ns.as_ref().and_then(|timestamps| {
                timestamps.first().zip(timestamps.last()).map(|(from, to)| {
                    serde_json::json!({
                        "kind": "source-test-split",
                        "start": timestamp_rfc3339(*from),
                        "end": timestamp_rfc3339(*to),
                    })
                })
            })
        });
    println!(
        "test | ret {:.4} | pnl {:.4} | sortino {:.4} | mdd {:.4}",
        test_summary.ret_mean, test_summary.pnl, test_summary.sortino, test_summary.drawdown
    );
    let test_report = serde_json::json!({
        "schemaVersion": 1,
        "evaluationDataset": "test",
        "sameDatasetAsTraining": args.parquet.is_some(),
        "evaluationWindowCount": test_metrics.len(),
        "availableWindowCount": windows_test.len(),
        "evaluatedAllEligibleWindows": test_metrics.len() == windows_test.len(),
        "windowBars": evaluated_test_windows.first().map(|(start, end)| end.saturating_sub(*start)),
        "configuredWindowBars": if full_file { None } else { Some(args.window) },
        "stepBars": if full_file { None } else { Some(args.step) },
        "overlappingWindows": overlapping_windows,
        "timeRange": test_time_range,
        "actionMode": if args.learn_exit_profiles { "direct" } else { "legacy-incremental" },
        "pnl": test_summary.pnl,
        "realizedPnl": test_summary.realized_pnl,
        "sortino": test_summary.sortino,
        "maxDrawdown": test_summary.drawdown,
        "commission": test_summary.commission,
        "slippage": test_summary.slippage,
        "entries": test_summary.entries,
        "exits": test_summary.exits,
        "flips": test_summary.flips,
        "averageHoldBars": test_summary.avg_hold,
        "actionFractions": {
            "long": test_summary.buy_frac,
            "short": test_summary.sell_frac,
            "hold": test_summary.hold_frac,
            "flat": test_summary.revert_frac,
        },
        "averageProfileEntryCounts": test_summary.profile_entry_counts,
    });
    std::fs::write(
        args.outdir.join("test_summary.json"),
        format!("{}\n", serde_json::to_string_pretty(&test_report)?),
    )?;
    if let Some(epoch) = best_eval_epoch {
        println!(
            "best validation checkpoint: epoch {} | eval fitness {:.4}",
            epoch, best_eval_fitness
        );
    }
    println!(
        "total training time: {}",
        format_duration(training_start.elapsed())
    );

    let final_path = if use_grpo {
        args.outdir.join("grpo_final.safetensors")
    } else {
        args.outdir.join("ppo_final.safetensors")
    };
    varmap
        .save(&final_path)
        .with_context(|| format!("save final checkpoint {}", final_path.display()))?;
    let algo_name = if use_grpo { "GRPO" } else { "PPO" };
    println!(
        "Saved final {} checkpoint to {}",
        algo_name,
        final_path.display()
    );

    Ok(())
}

fn timestamp_rfc3339(timestamp_ns: i64) -> String {
    chrono::DateTime::<chrono::Utc>::from_timestamp_nanos(timestamp_ns)
        .to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)
}

fn verify_protected_chronology(
    train: &crate::data::DataSet,
    validation: &crate::data::DataSet,
    test: &crate::data::DataSet,
) -> anyhow::Result<()> {
    fn bounds(name: &str, data: &crate::data::DataSet) -> anyhow::Result<(i64, i64)> {
        let timestamps = data
            .datetime_ns
            .as_ref()
            .with_context(|| format!("protected RL requires timestamps in the {name} split"))?;
        ensure!(
            timestamps.len() == data.close.len() && !timestamps.is_empty(),
            "protected RL requires one timestamp per {name} bar"
        );
        ensure!(
            timestamps.windows(2).all(|pair| pair[0] < pair[1]),
            "protected RL requires strictly increasing timestamps in the {name} split"
        );
        Ok((
            timestamps[0],
            *timestamps.last().expect("nonempty timestamps"),
        ))
    }

    let train_bounds = bounds("train", train)?;
    let validation_bounds = bounds("validation", validation)?;
    let test_bounds = bounds("test", test)?;
    ensure!(
        train_bounds.1 < validation_bounds.0,
        "protected RL train and validation splits overlap or are out of chronological order"
    );
    ensure!(
        validation_bounds.1 < test_bounds.0,
        "protected RL validation and test splits overlap or are out of chronological order"
    );
    println!(
        "info: chronological split confirmed (train {}..{}, validation {}..{}, test {}..{})",
        train_bounds.0,
        train_bounds.1,
        validation_bounds.0,
        validation_bounds.1,
        test_bounds.0,
        test_bounds.1
    );
    Ok(())
}
