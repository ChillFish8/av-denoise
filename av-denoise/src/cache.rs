//! Where av-denoise keeps the data it persists
//!
//! Everything av-denoise writes to disk lives under [cache_root], which is [default_cache_dir] or
//! the directory named by the `AV_DENOISE_CACHE` environment variable. That covers pipeline caches
//! and tuning results. Setting `AV_DENOISE_CACHE` to `off` disables both caches.

use std::ffi::OsStr;
use std::path::PathBuf;

use av_denoise_core::{GpuApi, OpenOptions};
use etcetera::base_strategy::{BaseStrategy, choose_base_strategy};

/// The environment variable that overrides where av-denoise keeps its data, or turns caching off.
pub const CACHE_ENV: &str = "AV_DENOISE_CACHE";

const CACHE_DIR_NAME: &str = "av-denoise";
const TUNE_DIR_NAME: &str = "tune";
const PIPELINE_DIR_NAME: &str = "pipelines";

/// The values of [CACHE_ENV] that turn caching off, compared without regard to case.
const DISABLE_WORDS: [&str; 4] = ["off", "0", "false", "none"];

/// Where persisted cache data goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CacheLocation {
    Disabled,
    Dir(PathBuf),
}

/// The directory av-denoise caches data in when nothing overrides it.
pub fn default_cache_dir() -> PathBuf {
    let platform_cache = choose_base_strategy().ok().map(|strategy| strategy.cache_dir());
    if platform_cache.is_none() {
        tracing::warn!("no platform cache directory available, falling back to the temporary directory");
    }

    let temp_dir = std::env::temp_dir();
    resolve_default_dir(platform_cache, temp_dir)
}

fn resolve_default_dir(platform_cache: Option<PathBuf>, temp_dir: PathBuf) -> PathBuf {
    platform_cache.unwrap_or(temp_dir).join(CACHE_DIR_NAME)
}

/// The directory av-denoise keeps all of its persisted data in.
///
/// This is the directory [CACHE_ENV] names, or [default_cache_dir] when it is unset or disabled.
pub fn cache_root() -> PathBuf {
    let location = current_location();
    root_of(location)
}

/// The directory tuning results are stored in, `None` when caching is off.
pub fn tune_store_dir() -> Option<PathBuf> {
    let CacheLocation::Dir(root) = current_location() else {
        return None;
    };

    Some(root.join(TUNE_DIR_NAME))
}

/// The directory compiled GPU pipelines are cached in, `None` when caching is off.
pub fn pipeline_cache_dir() -> Option<PathBuf> {
    let CacheLocation::Dir(root) = current_location() else {
        return None;
    };

    Some(root.join(PIPELINE_DIR_NAME))
}

/// Opens options for `api` wired to the current [CACHE_ENV] setting.
pub(crate) fn open_options(api: GpuApi) -> OpenOptions {
    let (disable_pipeline_cache, pipeline_cache_dir) = match current_location() {
        CacheLocation::Disabled => (true, None),
        CacheLocation::Dir(root) => (false, Some(root.join(PIPELINE_DIR_NAME))),
    };

    OpenOptions {
        api: Some(api),
        disable_pipeline_cache,
        pipeline_cache_dir,
        app_name: Some("av-denoise".to_string()),
        ..OpenOptions::default()
    }
}

fn current_location() -> CacheLocation {
    let env_override = std::env::var_os(CACHE_ENV);
    resolve_cache_location(env_override.as_deref(), default_cache_dir)
}

fn root_of(location: CacheLocation) -> PathBuf {
    match location {
        CacheLocation::Dir(root) => root,
        CacheLocation::Disabled => default_cache_dir(),
    }
}

/// Decides where cached data goes from a default and the environment override alone.
pub(crate) fn resolve_cache_location(
    env: Option<&OsStr>,
    default: impl FnOnce() -> PathBuf,
) -> CacheLocation {
    if let Some(raw) = env {
        let text = raw.to_string_lossy();
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            if DISABLE_WORDS
                .iter()
                .any(|word| trimmed.eq_ignore_ascii_case(word))
            {
                return CacheLocation::Disabled;
            }

            let dir = match raw.to_str() {
                Some(utf8) => PathBuf::from(utf8.trim()),
                None => PathBuf::from(raw),
            };

            return CacheLocation::Dir(dir);
        }
    }

    let dir = default();
    CacheLocation::Dir(dir)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use super::*;

    fn os(text: &str) -> OsString {
        OsString::from(text)
    }

    fn resolve(env: Option<&str>, default: &str) -> CacheLocation {
        let env = env.map(os);
        let default = PathBuf::from(default);
        resolve_cache_location(env.as_deref(), || default)
    }

    #[test]
    fn with_nothing_set_the_default_wins() {
        let location = resolve(None, "/home/u/.cache/av-denoise");

        assert_eq!(
            location,
            CacheLocation::Dir(PathBuf::from("/home/u/.cache/av-denoise")),
        );
    }

    #[test]
    fn an_explicit_path_overrides_the_default() {
        let location = resolve(Some("/mnt/cache"), "/home/u/.cache/av-denoise");

        assert_eq!(location, CacheLocation::Dir(PathBuf::from("/mnt/cache")));
    }

    #[test]
    fn the_disable_words_turn_caching_off() {
        for word in ["off", "OFF", "Off", "0", "false", "FALSE", "none", " off "] {
            let location = resolve(Some(word), "/home/u/.cache/av-denoise");
            assert_eq!(location, CacheLocation::Disabled, "{word} should disable caching");
        }
    }

    #[test]
    fn a_path_containing_a_disable_word_is_still_a_path() {
        let location = resolve(Some("/tmp/offsite"), "/home/u/.cache/av-denoise");

        assert_eq!(location, CacheLocation::Dir(PathBuf::from("/tmp/offsite")));
    }

    #[test]
    fn an_empty_variable_takes_the_default() {
        let empty = resolve(Some(""), "/home/u/.cache/av-denoise");
        let blank = resolve(Some("   "), "/home/u/.cache/av-denoise");

        assert_eq!(
            empty,
            CacheLocation::Dir(PathBuf::from("/home/u/.cache/av-denoise")),
        );
        assert_eq!(
            blank,
            CacheLocation::Dir(PathBuf::from("/home/u/.cache/av-denoise")),
        );
    }

    #[test]
    fn a_padded_explicit_path_is_trimmed() {
        let location = resolve(Some(" /mnt/cache "), "/home/u/.cache/av-denoise");

        assert_eq!(location, CacheLocation::Dir(PathBuf::from("/mnt/cache")));
    }

    #[cfg(unix)]
    #[test]
    fn a_non_utf8_override_is_carried_through_untrimmed() {
        use std::os::unix::ffi::OsStringExt;

        let bytes = vec![b'/', b'm', b'n', b't', b'/', 0xFF, b'x'];
        let env = OsString::from_vec(bytes.clone());
        let expected_os = OsString::from_vec(bytes);
        let expected = PathBuf::from(expected_os);

        let location = resolve_cache_location(Some(&env), || PathBuf::from("/home/u/.cache/av-denoise"));

        assert_eq!(location, CacheLocation::Dir(expected));
    }

    #[test]
    fn the_data_root_is_the_override_when_one_is_set() {
        let location = CacheLocation::Dir(PathBuf::from("/mnt/cache"));

        let root = root_of(location);

        assert_eq!(root, PathBuf::from("/mnt/cache"));
    }

    #[test]
    fn the_data_root_falls_back_to_the_default_when_caching_is_off() {
        let root = root_of(CacheLocation::Disabled);

        assert_eq!(root, default_cache_dir());
    }

    #[test]
    fn resolve_default_dir_joins_the_platform_cache_directory() {
        let platform_cache = Some(PathBuf::from("/home/u/.cache"));
        let temp_dir = PathBuf::from("/tmp");

        let resolved = resolve_default_dir(platform_cache, temp_dir);

        assert_eq!(resolved, PathBuf::from("/home/u/.cache/av-denoise"));
    }

    #[test]
    fn resolve_default_dir_falls_back_to_the_temporary_directory() {
        let temp_dir = PathBuf::from("/tmp");

        let resolved = resolve_default_dir(None, temp_dir);

        assert_eq!(resolved, PathBuf::from("/tmp/av-denoise"));
    }
}
