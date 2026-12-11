use std::path::PathBuf;

use crate::cache::tune_store_dir;

/// The directory tuning results are stored in, `None` when caching is off.
pub fn default_store_dir() -> Option<PathBuf> {
    tune_store_dir()
}
