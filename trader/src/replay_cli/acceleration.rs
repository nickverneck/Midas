use crate::cli::ProbeReplayAccelerationArgs;
use crate::config::AppConfig;
use anyhow::{Result, bail};

pub(crate) fn probe_replay_acceleration(
    config: &AppConfig,
    args: ProbeReplayAccelerationArgs,
) -> Result<()> {
    #[cfg(not(feature = "replay"))]
    {
        let _ = (config, args);
        bail!("replay acceleration probing requires `--features replay`");
    }

    #[cfg(all(feature = "replay", not(feature = "tradovate")))]
    {
        let _ = (config, args);
        bail!("replay acceleration probing requires the Tradovate replay module in this build");
    }

    #[cfg(all(feature = "replay", feature = "tradovate"))]
    {
        let _ = config;
        let requested = args
            .acceleration
            .parse::<crate::tradovate::ReplayAcceleration>()
            .map_err(anyhow::Error::msg)?;
        let status = crate::tradovate::probe_acceleration(requested);
        if matches!(
            requested,
            crate::tradovate::ReplayAcceleration::CandleCuda
                | crate::tradovate::ReplayAcceleration::CandleMetal
        ) && (!status.device_available
            || status.selected == crate::tradovate::ReplayAccelerationDevice::Cpu)
        {
            bail!("{} requested but unavailable: {}", requested, status.reason);
        }
        println!("Requested backend: {}", status.requested);
        println!("Selected backend: {}", status.selected.label());
        println!("Candle compiled: {}", status.candle_compiled);
        println!("Accelerator available: {}", status.device_available);
        println!("Indicator values exact: {}", status.exact);
        println!("Status: {}", status.reason);
        println!(
            "Scope: indicator pre-computation only; replay fills, protection, and account transitions remain ordered on CPU."
        );

        let mut values = args.values;
        if let Some(path) = args.values_file {
            let contents = std::fs::read_to_string(&path)
                .map_err(|error| anyhow::anyhow!("read {}: {error}", path.display()))?;
            values.extend(parse_acceleration_values(&contents)?);
        }
        if values.is_empty() {
            values = (0..64).map(|index| 100.0 + index as f64).collect();
            println!(
                "Input: generated 64-row smoke-test series (pass --values-file for real data)"
            );
        } else {
            println!("Input: {} close values", values.len());
        }
        let result = crate::tradovate::ema_last_batch(&values, &args.periods, requested)?;
        println!("EMA backend: {}", result.backend.label());
        println!("EMA exact: {}", result.exact);
        println!("EMA note: {}", result.note);
        for value in result.values {
            println!(
                "EMA period {}: previous={} current={}",
                value.period,
                value
                    .previous
                    .map(|number| format!("{number:.12}"))
                    .unwrap_or_else(|| "n/a".to_string()),
                value
                    .current
                    .map(|number| format!("{number:.12}"))
                    .unwrap_or_else(|| "n/a".to_string()),
            );
        }
        Ok(())
    }
}

#[cfg(all(feature = "replay", feature = "tradovate"))]
fn parse_acceleration_values(contents: &str) -> Result<Vec<f64>> {
    contents
        .split(|character: char| character == ',' || character.is_ascii_whitespace())
        .filter(|token| !token.trim().is_empty())
        .map(|token| {
            token
                .trim()
                .parse::<f64>()
                .map_err(|error| anyhow::anyhow!("invalid close value `{token}`: {error}"))
        })
        .collect()
}
