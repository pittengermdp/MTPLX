//! `mtplx-rs remove` and `mtplx-rs models delete|rm`: delete one cached model
//! pack from the primary model root, as `mtplx remove` and `mtplx models
//! delete` do.
//!
//! ```text
//! mtplx-rs remove MODEL [--model-dir DIR] [--model-search-dir DIR]...
//!                       [--missing-ok] [-y] [--dry-run] [--json]
//! mtplx-rs models delete|rm MODEL [...]    the same, labelled `mtplx models delete`
//! ```
//!
//! The ref is resolved to a folder directly inside the primary root (a ref
//! with a path separator or `..` is refused), checked against a containment
//! fence, confirmed (`--yes`, or a `y` at the prompt on a terminal), removed
//! (a symlink is only unlinked, never followed), and the app's
//! `settings.json` is cleaned of the pack's hidden and order entries.
//! Output, exit codes and JSON match Python's (`mtplx/commands/public.py`).

use std::io::{self, IsTerminal as _, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::Result;
use mtplx_api::request::py_repr;
use mtplx_models::app_settings::{model_settings_hits, remove_model_from_settings};
use mtplx_models::library::{
    CachedModel, ModelIdentity, SelectorError, directory_size_bytes, is_another_build,
    list_cached_models, model_library_roots, model_row_identity, remove_cached_model,
    resolve_cached_model_target, resolve_lenient, resolve_model_selector,
};
use serde_json::{Map, Value, json};

use crate::listing::{format_bytes, print_json, say, selector_error_payload};

#[derive(clap::Args, Clone)]
pub struct RemoveArgs {
    /// A Hugging Face repo id, URL, model id or cached folder name.
    model: String,
    /// The download folder to remove from; defaults to `MTPLX_MODEL_DIR`,
    /// else `~/.mtplx/models`. Named alone, it is the only folder searched.
    #[arg(long = "model-dir", alias = "cache-dir")]
    cache_dir: Option<PathBuf>,
    /// Another folder to search for packs, read only (repeatable).
    #[arg(long = "model-search-dir", value_name = "DIR")]
    model_search_dirs: Vec<PathBuf>,
    /// Exit 0 when the model is already absent.
    #[arg(long)]
    missing_ok: bool,
    /// Print one JSON document.
    #[arg(long)]
    json: bool,
    #[command(flatten)]
    safety: Safety,
}

/// The flags that decide whether anything is removed.
#[derive(clap::Args, Clone)]
struct Safety {
    /// Skip the confirmation prompt (required without a terminal).
    #[arg(short = 'y', long)]
    yes: bool,
    /// Show what would be removed, and change nothing.
    #[arg(long)]
    dry_run: bool,
}

impl RemoveArgs {
    /// These flags with the ones given before the `models` subcommand
    /// beneath them: the folder when none is given here, the search folders
    /// unless some are given here, and `--json` from either.
    pub(crate) fn merged_over(
        &self,
        cache_dir: Option<PathBuf>,
        search_dirs: Vec<PathBuf>,
        json: bool,
    ) -> Self {
        let mut merged = self.clone();
        if merged.cache_dir.is_none() {
            merged.cache_dir = cache_dir;
        }
        if merged.model_search_dirs.is_empty() {
            merged.model_search_dirs = search_dirs;
        }
        merged.json |= json;
        merged
    }

    /// `explicit_root`: a folder was named and no search folders, so that
    /// folder alone is the answer. (The port has no config-file defaults yet,
    /// so a folder is always one that was typed.)
    fn explicit_root(&self) -> bool {
        self.cache_dir.is_some() && self.model_search_dirs.is_empty()
    }

    fn cache_dir(&self) -> Option<&Path> {
        self.cache_dir.as_deref()
    }

    /// `_load_cached_model_rows`.
    fn rows(&self) -> Vec<Map<String, Value>> {
        list_cached_models(self.cache_dir(), &self.model_search_dirs)
            .iter()
            .map(CachedModel::to_dict)
            .collect()
    }
}

/// `mtplx-rs remove`: `cmd_remove_public`.
///
/// # Errors
///
/// Writing to stdout failed (a closed pipe). Everything else is printed and
/// sets the exit code.
pub fn remove_run(args: &RemoveArgs) -> Result<ExitCode> {
    delete_cached_model(args, "mtplx remove")
}

/// `_cmd_delete_cached_model`: `command_label` heads the error lines and
/// picks the heading of a missing model.
///
/// # Errors
///
/// Writing to stdout failed (a closed pipe). Everything else is printed and
/// sets the exit code.
pub fn delete_cached_model(args: &RemoveArgs, command_label: &str) -> Result<ExitCode> {
    let code = Deletion::new(args, command_label).run()?;
    Ok(code)
}

/// What the ref resolved to.
struct Target {
    repo_id: String,
    path: PathBuf,
    /// The ref that resolved it: the one typed, or the folder name a
    /// selector matched.
    resolved_ref: String,
    /// The name of a folder that carries the pack's name but holds another
    /// build. It is not the pack, so the pack is not there; the folder is
    /// offered by its name.
    other_build: Option<String>,
}

impl Target {
    fn exists(&self) -> bool {
        self.other_build.is_none() && (self.path.exists() || is_symlink(&self.path))
    }
}

fn is_symlink(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

/// A Python list of strings, as `print` shows it.
fn py_list(items: &[String]) -> String {
    let parts: Vec<String> = items.iter().map(|item| py_repr(item)).collect();
    format!("[{}]", parts.join(", "))
}

fn bytes_text(size: u64) -> String {
    format_bytes(Some(&Value::from(size)))
}

struct Deletion<'a> {
    args: &'a RemoveArgs,
    label: &'a str,
    raw_ref: String,
}

impl<'a> Deletion<'a> {
    fn new(args: &'a RemoveArgs, label: &'a str) -> Self {
        Self {
            args,
            label,
            raw_ref: mtplx_models::app_settings::py_strip(&args.model).to_owned(),
        }
    }

    fn resolve(&self, model_ref: &str) -> Result<(String, PathBuf), String> {
        resolve_cached_model_target(
            model_ref,
            self.args.cache_dir(),
            &self.args.model_search_dirs,
            self.args.explicit_root(),
        )
    }

    /// A refusal: `{"error": "remove failed", ...}` and exit 2 as JSON, else
    /// `<label>: <detail>` on stderr and exit 1.
    fn refuse(&self, detail: &str) -> io::Result<ExitCode> {
        if self.args.json {
            print_json(&json!({
                "error": "remove failed",
                "model": self.args.model,
                "detail": detail,
            }))?;
            return Ok(ExitCode::from(2));
        }
        eprintln!("{}: {detail}", self.label);
        Ok(ExitCode::from(1))
    }

    fn run(&self) -> io::Result<ExitCode> {
        let target = match self.find_target() {
            Ok(target) => target,
            Err(detail) => return self.refuse(&detail),
        };
        if let Err(detail) = self.check_fence(&target.path) {
            return self.refuse(&detail);
        }
        let identity = model_row_identity(&Map::from_iter([
            ("repo_id".to_owned(), Value::from(target.repo_id.clone())),
            ("path".to_owned(), Value::from(path_text(&target.path))),
        ]));
        let mut cleanup_ids = identity.cleanup_identifiers().to_vec();
        cleanup_ids.push(self.raw_ref.clone());
        cleanup_ids.push(target.resolved_ref.clone());
        if !target.exists() {
            return self.missing(&target, &identity);
        }
        let size_bytes = if is_symlink(&target.path) {
            0
        } else {
            directory_size_bytes(&target.path)
        };
        if self.args.safety.dry_run {
            return self.dry_run(&target, &identity, size_bytes, &cleanup_ids);
        }
        if !self.args.safety.yes
            && let Some(code) = self.confirm(&target, &identity, size_bytes)?
        {
            return Ok(code);
        }
        self.remove(&target, &identity, &cleanup_ids)
    }

    /// The folder the ref names: directly, else by a selector (catalog id,
    /// repo id, slug or basename of a listed pack) that is then resolved
    /// again through the same fence.
    fn find_target(&self) -> Result<Target, String> {
        let (repo_id, path) = self.resolve(&self.raw_ref)?;
        let mut direct = Target {
            other_build: self.other_build(&repo_id, &path),
            repo_id,
            path,
            resolved_ref: self.raw_ref.clone(),
        };
        if direct.exists() {
            return Ok(direct);
        }
        let mut rows = self.args.rows();
        if self.args.explicit_root() {
            rows.retain(|row| row.get("is_primary") == Some(&Value::Bool(true)));
        }
        let Ok(matched) = resolve_model_selector(&self.raw_ref, &rows, false, &[]) else {
            return Ok(direct);
        };
        if matched.dir_name.is_empty() {
            return Ok(direct);
        }
        let (repo_id, path) = self.resolve(&matched.dir_name)?;
        let other_build = self.other_build(&direct.repo_id, &path);
        if other_build.is_some() {
            direct.other_build = other_build;
            return Ok(direct);
        }
        Ok(Target {
            repo_id,
            path,
            resolved_ref: matched.dir_name,
            other_build: None,
        })
    }

    /// The name of the folder at `path` when it holds another build of
    /// `repo_id`, the pack the typed ref asks for.
    fn other_build(&self, repo_id: &str, path: &Path) -> Option<String> {
        is_another_build(&self.raw_ref, repo_id, path)
            .then(|| path.file_name())
            .flatten()
            .map(|name| name.to_string_lossy().into_owned())
    }

    /// The defence-in-depth fence: the target sits strictly inside the
    /// primary root.
    fn check_fence(&self, target: &Path) -> Result<(), String> {
        let roots = model_library_roots(self.args.cache_dir(), &self.args.model_search_dirs);
        let Some(primary) = roots.first() else {
            return Err("no model folder is configured".to_owned());
        };
        let primary_root = resolve_lenient(primary);
        if is_contained(&primary_root, target) {
            Ok(())
        } else {
            Err(format!(
                "refusing to remove {}: target is outside models directory {}",
                path_text(target),
                path_text(&primary_root)
            ))
        }
    }

    /// The pack is not there: `removed: false`, with the installed ids a
    /// selector would have offered, or the folder that holds another build.
    fn missing(&self, target: &Target, identity: &ModelIdentity) -> io::Result<ExitCode> {
        let suggestions = if let Some(folder) = &target.other_build {
            vec![folder.clone()]
        } else {
            match resolve_model_selector(&self.raw_ref, &self.args.rows(), false, &[]) {
                Err(error) => suggestions_of(&error),
                Ok(_) => Vec::new(),
            }
        };
        let mut payload = Map::new();
        payload.insert("id".into(), Value::from(identity.id.clone()));
        payload.insert("repo_id".into(), Value::from(target.repo_id.clone()));
        payload.insert("path".into(), Value::from(path_text(&target.path)));
        payload.insert("removed".into(), Value::Bool(false));
        payload.insert("size_bytes_removed".into(), Value::from(0));
        if self.args.safety.dry_run {
            payload.insert("dry_run".into(), Value::Bool(true));
            payload.insert("would_remove".into(), Value::Bool(false));
        }
        if !suggestions.is_empty() {
            payload.insert("suggestions".into(), Value::from(suggestions.clone()));
        }
        if self.args.json {
            print_json(&Value::Object(payload))?;
        } else {
            let heading = if self.label.contains("models") {
                "MTPLX models delete"
            } else {
                "MTPLX remove"
            };
            say!("{heading}")?;
            say!("model: {}", target.repo_id)?;
            say!("path: {}", path_text(&target.path))?;
            say!("removed: false")?;
            if !suggestions.is_empty() {
                say!("did you mean: {}", suggestions.join(", "))?;
            }
        }
        Ok(self.missing_code())
    }

    fn missing_code(&self) -> ExitCode {
        if self.args.missing_ok {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        }
    }

    /// `--dry-run`: what would go, and which `settings.json` entries.
    fn dry_run(
        &self,
        target: &Target,
        identity: &ModelIdentity,
        size_bytes: u64,
        cleanup_ids: &[String],
    ) -> io::Result<ExitCode> {
        let (hidden, order) = model_settings_hits(cleanup_ids);
        let would_update = !hidden.is_empty() || !order.is_empty();
        if self.args.json {
            print_json(&json!({
                "action": "delete",
                "dry_run": true,
                "id": identity.id,
                "repo_id": target.repo_id,
                "path": path_text(&target.path),
                "size_bytes": size_bytes,
                "would_remove": true,
                "removed": false,
                "size_bytes_removed": 0,
                "settings_cleanup": {
                    "would_update": would_update,
                    "would_remove_from_hidden": hidden,
                    "would_remove_from_order": order,
                },
            }))?;
            return Ok(ExitCode::SUCCESS);
        }
        say!("MTPLX models delete (dry run)")?;
        say!("model: {} ({})", target.repo_id, identity.id)?;
        say!("path: {}", path_text(&target.path))?;
        say!("would remove: {}", bytes_text(size_bytes))?;
        if would_update {
            say!(
                "would clean settings.json: hidden={}, order={}",
                py_list(&hidden),
                py_list(&order)
            )?;
        }
        Ok(ExitCode::SUCCESS)
    }

    /// Without `--yes`: refuse when there is no terminal, else ask. `None`
    /// means go ahead; a code means stop with it.
    fn confirm(
        &self,
        target: &Target,
        identity: &ModelIdentity,
        size_bytes: u64,
    ) -> io::Result<Option<ExitCode>> {
        let size = bytes_text(size_bytes);
        let path = path_text(&target.path);
        if !io::stdin().is_terminal() {
            let detail = format!(
                "refusing to delete {path} ({size}) without confirmation; pass --yes to remove it non-interactively"
            );
            if self.args.json {
                print_json(&json!({
                    "error": "confirmation_required",
                    "detail": detail,
                    "id": identity.id,
                    "repo_id": target.repo_id,
                    "path": path,
                    "size_bytes": size_bytes,
                    "removed": false,
                }))?;
            } else {
                eprintln!("{}: {detail}", self.label);
            }
            return Ok(Some(ExitCode::from(1)));
        }
        say!("MTPLX remove")?;
        say!("model: {}", target.repo_id)?;
        say!("path: {path}")?;
        say!("size: {size}")?;
        if confirmed(&mut io::stdin().lock())? {
            return Ok(None);
        }
        if self.args.json {
            print_json(&json!({
                "aborted": true,
                "id": identity.id,
                "repo_id": target.repo_id,
                "path": path,
                "removed": false,
                "size_bytes_removed": 0,
            }))?;
        } else {
            say!("aborted: nothing was removed")?;
        }
        Ok(Some(ExitCode::from(1)))
    }

    /// The removal and the `settings.json` clean-up (whose failure is a
    /// `warning`, not an error).
    fn remove(
        &self,
        target: &Target,
        identity: &ModelIdentity,
        cleanup_ids: &[String],
    ) -> io::Result<ExitCode> {
        let result = match remove_cached_model(
            &target.resolved_ref,
            self.args.cache_dir(),
            &self.args.model_search_dirs,
            self.args.explicit_root(),
        ) {
            Ok(result) => result,
            Err(detail) => {
                if self.args.json {
                    print_json(&json!({
                        "error": "remove failed",
                        "model": self.args.model,
                        "detail": detail,
                    }))?;
                } else {
                    eprintln!("error: remove failed: {detail}");
                }
                return Ok(ExitCode::from(2));
            }
        };
        let removed = result.get("removed") == Some(&Value::Bool(true));
        let mut settings_cleanup = no_cleanup();
        if removed {
            match remove_model_from_settings(cleanup_ids) {
                Ok(done) => settings_cleanup = done,
                Err(error) => {
                    settings_cleanup.insert("warning".into(), Value::from(error.to_string()));
                }
            }
        }
        if self.args.json {
            let mut payload = result;
            payload.insert("id".into(), Value::from(identity.id.clone()));
            payload.insert("settings_cleanup".into(), Value::Object(settings_cleanup));
            print_json(&Value::Object(payload))?;
        } else {
            say!("MTPLX remove")?;
            say!("model: {}", text_of(&result, "repo_id"))?;
            say!("path: {}", text_of(&result, "path"))?;
            if removed {
                say!(
                    "removed: {}",
                    format_bytes(result.get("size_bytes_removed"))
                )?;
                if settings_cleanup.get("updated") == Some(&Value::Bool(true)) {
                    say!("cleaned references from settings.json")?;
                }
            } else {
                say!("removed: false")?;
            }
        }
        if removed || self.args.missing_ok {
            Ok(ExitCode::SUCCESS)
        } else {
            Ok(ExitCode::from(1))
        }
    }
}

fn text_of(map: &Map<String, Value>, key: &str) -> String {
    map.get(key)
        .and_then(Value::as_str)
        .unwrap_or("None")
        .to_owned()
}

fn no_cleanup() -> Map<String, Value> {
    let mut cleanup = Map::new();
    cleanup.insert("updated".into(), Value::Bool(false));
    cleanup.insert("removed_from_hidden".into(), Value::Array(Vec::new()));
    cleanup.insert("removed_from_order".into(), Value::Array(Vec::new()));
    cleanup
}

/// The `suggestions` of a selector's error.
fn suggestions_of(error: &SelectorError) -> Vec<String> {
    selector_error_payload(error)
        .get("suggestions")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

/// `input("Delete this cached model? [y/N] ")`, answered `y` or `yes` (any
/// case, trimmed). The prompt goes to stdout. A closed input (Python raises
/// `EOFError` there) is a no.
fn confirmed(input: &mut impl io::BufRead) -> io::Result<bool> {
    let mut stdout = io::stdout().lock();
    write!(stdout, "Delete this cached model? [y/N] ")?;
    stdout.flush()?;
    let mut answer = String::new();
    input.read_line(&mut answer)?;
    let answer = mtplx_models::app_settings::py_strip(&answer).to_lowercase();
    Ok(answer == "y" || answer == "yes")
}

/// The containment fence: `target` is not the primary root itself, its
/// parent is the root, and (unless it is a symlink, which is only ever
/// unlinked) it resolves to somewhere inside the root.
fn is_contained(primary_root: &Path, target: &Path) -> bool {
    let parent_is_root = target
        .parent()
        .is_some_and(|parent| resolve_lenient(parent) == primary_root);
    if target == primary_root || !parent_is_root {
        return false;
    }
    is_symlink(target) || resolve_lenient(target).starts_with(primary_root)
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{confirmed, is_contained, py_list};

    #[test]
    fn python_lists_quote_their_strings() {
        assert_eq!(py_list(&[]), "[]");
        assert_eq!(
            py_list(&["Owner/Complete".to_owned(), "it's".to_owned()]),
            "['Owner/Complete', \"it's\"]"
        );
    }

    #[test]
    fn only_y_and_yes_confirm() {
        for (typed, expected) in [
            ("y\n", true),
            ("  YES \n", true),
            ("Y", true),
            ("n\n", false),
            ("\n", false),
            ("yep\n", false),
            ("", false),
        ] {
            assert_eq!(
                confirmed(&mut typed.as_bytes()).expect("read the answer"),
                expected,
                "{typed:?}"
            );
        }
    }

    /// The fence refuses the root itself, anything not directly under it,
    /// and a real folder that resolves out of it; a link is let through to
    /// be unlinked (it is never followed).
    #[test]
    fn the_fence_keeps_the_target_inside_the_root() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let tmp = dir.path().canonicalize().expect("canonicalize");
        let root = tmp.join("models");
        std::fs::create_dir_all(root.join("pack")).expect("create the pack");
        std::fs::create_dir_all(tmp.join("outside").join("elsewhere")).expect("create outside");
        std::os::unix::fs::symlink("../outside", root.join("link")).expect("link out");
        assert!(is_contained(&root, &root.join("pack")));
        assert!(is_contained(&root, &root.join("missing")));
        assert!(
            is_contained(&root, &root.join("link")),
            "a link is unlinked only"
        );
        assert!(!is_contained(&root, &root));
        assert!(!is_contained(&root, &tmp.join("outside")));
        assert!(!is_contained(&root, &root.join("pack").join("inner")));
        assert!(!is_contained(&root, Path::new("/")));
        // A folder reached through the link is not directly under the root.
        assert!(!is_contained(&root, &root.join("link").join("elsewhere")));
    }
}
