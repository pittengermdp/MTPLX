//! The API key a command sends, resolved as Python's `resolve_api_key`
//! (`mtplx/runtime_options.py`) resolves it.

use std::path::{Path, PathBuf};

/// `path` with a leading `~` or `~/` made the home directory, as Python's
/// `Path.expanduser` does for those two forms.
pub fn expand_user(path: &Path) -> PathBuf {
    let Some(text) = path.to_str() else {
        return path.to_path_buf();
    };
    let home = || std::env::var_os("HOME").map(PathBuf::from);
    if text == "~" {
        return home().unwrap_or_else(|| path.to_path_buf());
    }
    match (text.strip_prefix("~/"), home()) {
        (Some(rest), Some(home)) => home.join(rest),
        _ => path.to_path_buf(),
    }
}

fn clean(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned)
}

/// The key, in Python's order: the `--api-key` flag, the `--api-key-file`
/// file, `MTPLX_API_KEY`, then `MTPLX_AUTH`, each trimmed, a blank one
/// skipped. An empty file is an error, as is one that cannot be read; an
/// empty `--api-key-file` path counts as absent. `env` reads a variable.
pub fn resolve_api_key(
    flag: Option<&str>,
    file: Option<&Path>,
    env: &dyn Fn(&str) -> Option<String>,
) -> Result<Option<String>, String> {
    if let Some(key) = clean(flag) {
        return Ok(Some(key));
    }
    if let Some(file) = file.filter(|f| !f.as_os_str().is_empty()) {
        let path = expand_user(file);
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("cannot read API key file {}: {e}", path.display()))?;
        return clean(Some(&text))
            .map(Some)
            .ok_or_else(|| format!("API key file is empty: {}", path.display()));
    }
    Ok(clean(env("MTPLX_API_KEY").as_deref()).or_else(|| clean(env("MTPLX_AUTH").as_deref())))
}

/// [`resolve_api_key`] over the process environment.
pub fn resolve_from_env(flag: Option<&str>, file: Option<&Path>) -> Result<Option<String>, String> {
    resolve_api_key(flag, file, &|name| std::env::var(name).ok())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::Path;

    use super::resolve_api_key;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        move |name| map.get(name).cloned()
    }

    /// Python's `resolve_api_key` on the same inputs (measured).
    #[test]
    fn the_key_resolves_in_pythons_order() {
        let dir = std::env::temp_dir().join(format!("mtplx-key-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let key_file = dir.join("k");
        std::fs::write(&key_file, "  sk-1 \n").unwrap();
        let empty = dir.join("e");
        std::fs::write(&empty, " \n").unwrap();

        let both = env(&[("MTPLX_API_KEY", "b")]);
        assert_eq!(
            resolve_api_key(Some(" a "), Some(&key_file), &both),
            Ok(Some("a".into()))
        );
        assert_eq!(
            resolve_api_key(Some("  "), Some(&key_file), &env(&[])),
            Ok(Some("sk-1".into()))
        );
        assert_eq!(
            resolve_api_key(None, Some(&empty), &both),
            Err(format!("API key file is empty: {}", empty.display()))
        );
        assert_eq!(
            resolve_api_key(None, Some(Path::new("")), &env(&[("MTPLX_API_KEY", " b ")])),
            Ok(Some("b".into()))
        );
        assert_eq!(
            resolve_api_key(
                None,
                None,
                &env(&[("MTPLX_API_KEY", " "), ("MTPLX_AUTH", "c")])
            ),
            Ok(Some("c".into()))
        );
        assert_eq!(resolve_api_key(None, None, &env(&[])), Ok(None));
        let missing = resolve_api_key(None, Some(&dir.join("missing")), &env(&[]));
        assert!(
            missing
                .as_ref()
                .is_err_and(|e| e.starts_with("cannot read API key file ")),
            "{missing:?}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
