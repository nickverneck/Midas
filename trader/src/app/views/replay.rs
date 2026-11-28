use super::super::*;
use crate::broker::{ReplayEngineMode, ReplayFillModel};
use std::path::{Path, PathBuf};

mod controls;
mod dataset;

fn replay_dataset_file_metadata(path: &Path) -> Option<(PathBuf, u64)> {
    replay_dataset_candidates(path)
        .into_iter()
        .find_map(|candidate| {
            let metadata = std::fs::metadata(&candidate).ok()?;
            metadata.is_file().then_some((candidate, metadata.len()))
        })
}

fn replay_dataset_candidates(path: &Path) -> Vec<PathBuf> {
    if path.is_absolute() {
        return vec![path.to_path_buf()];
    }

    let mut candidates = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        push_unique_path(&mut candidates, cwd.join(path));
    }
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    push_unique_path(&mut candidates, manifest_dir.join(path));
    if let Some(workspace_root) = manifest_dir.parent() {
        push_unique_path(&mut candidates, workspace_root.join(path));
    }
    candidates
}

fn push_unique_path(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.iter().any(|existing| existing == &path) {
        paths.push(path);
    }
}

fn replay_metadata_line(label: impl Into<String>, value: impl Into<String>) -> Line<'static> {
    Line::from(vec![
        Span::styled(
            format!("{}: ", label.into()),
            Style::default().fg(Color::Gray),
        ),
        Span::styled(value.into(), Style::default().fg(Color::White)),
    ])
}

fn replay_edit_line(
    label: impl Into<String>,
    value: impl Into<String>,
    focused: bool,
) -> Line<'static> {
    let value_style = if focused {
        Style::default()
            .fg(Color::Black)
            .bg(Color::Cyan)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::Cyan)
    };
    Line::from(vec![
        Span::styled(
            format!("{}: ", label.into()),
            Style::default().fg(Color::Gray),
        ),
        Span::styled(value.into(), value_style),
    ])
}

fn replay_action_line(text: impl Into<String>, focused: bool) -> Line<'static> {
    let style = if focused {
        Style::default()
            .fg(Color::Black)
            .bg(Color::Cyan)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD)
    };
    Line::from(Span::styled(text.into(), style))
}

fn replay_hint_line(text: impl Into<String>) -> Line<'static> {
    Line::from(Span::styled(
        text.into(),
        Style::default().fg(Color::DarkGray),
    ))
}

fn display_path_name(path: &Path) -> String {
    path.file_name()
        .and_then(|value| value.to_str())
        .unwrap_or_else(|| path.to_str().unwrap_or("-"))
        .to_string()
}
