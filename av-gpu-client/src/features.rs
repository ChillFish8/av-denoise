/// Default application name used when [OpenOptions::app_name](crate::OpenOptions::app_name) is
/// unset or invalid.
#[cfg(any(feature = "vulkan", feature = "metal", test))]
pub(crate) const DEFAULT_APP_NAME: &str = "av-gpu-client";

/// Optional and required GPU shader capabilities that a client can request on device open.
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct GpuFeatures {
    /// 16-bit floating-point arithmetic and 16-bit storage buffer access.
    pub f16: bool,
    /// 8-bit integer arithmetic and 8-bit storage buffer access.
    pub int8: bool,
    /// 16-bit integer arithmetic and 16-bit storage buffer access.
    pub int16: bool,
    /// 64-bit integer arithmetic in shaders.
    pub int64: bool,
    /// 64-bit floating-point arithmetic in shaders.
    pub float64: bool,
    /// Atomic `f32` addition on storage buffers.
    pub atomic_f32_add: bool,
    /// Atomic `f32` addition on workgroup shared memory.
    pub atomic_f32_shared_add: bool,
    /// Subgroup or workgroup cooperative matrix multiply-accumulate operations.
    pub cooperative_matrix: bool,
}

impl GpuFeatures {
    /// Returns a feature set with every feature disabled.
    pub const fn none() -> Self {
        Self {
            f16: false,
            int8: false,
            int16: false,
            int64: false,
            float64: false,
            atomic_f32_add: false,
            atomic_f32_shared_add: false,
            cooperative_matrix: false,
        }
    }

    /// Returns the default optional feature set, enabling `f16` when available.
    pub const fn default_optional() -> Self {
        Self {
            f16: true,
            ..Self::none()
        }
    }

    /// Returns a feature set with every feature enabled.
    pub const fn all() -> Self {
        Self {
            f16: true,
            int8: true,
            int16: true,
            int64: true,
            float64: true,
            atomic_f32_add: true,
            atomic_f32_shared_add: true,
            cooperative_matrix: true,
        }
    }

    /// Returns the bitwise union of `self` and `other`.
    pub const fn union(self, other: Self) -> Self {
        Self {
            f16: self.f16 || other.f16,
            int8: self.int8 || other.int8,
            int16: self.int16 || other.int16,
            int64: self.int64 || other.int64,
            float64: self.float64 || other.float64,
            atomic_f32_add: self.atomic_f32_add || other.atomic_f32_add,
            atomic_f32_shared_add: self.atomic_f32_shared_add || other.atomic_f32_shared_add,
            cooperative_matrix: self.cooperative_matrix || other.cooperative_matrix,
        }
    }

    /// Returns the bitwise intersection of `self` and `other`.
    pub const fn intersect(self, other: Self) -> Self {
        Self {
            f16: self.f16 && other.f16,
            int8: self.int8 && other.int8,
            int16: self.int16 && other.int16,
            int64: self.int64 && other.int64,
            float64: self.float64 && other.float64,
            atomic_f32_add: self.atomic_f32_add && other.atomic_f32_add,
            atomic_f32_shared_add: self.atomic_f32_shared_add && other.atomic_f32_shared_add,
            cooperative_matrix: self.cooperative_matrix && other.cooperative_matrix,
        }
    }

    /// Returns `true` when every feature enabled in `required` is also enabled in `self`.
    pub const fn contains(self, required: Self) -> bool {
        (!required.f16 || self.f16)
            && (!required.int8 || self.int8)
            && (!required.int16 || self.int16)
            && (!required.int64 || self.int64)
            && (!required.float64 || self.float64)
            && (!required.atomic_f32_add || self.atomic_f32_add)
            && (!required.atomic_f32_shared_add || self.atomic_f32_shared_add)
            && (!required.cooperative_matrix || self.cooperative_matrix)
    }

    /// Returns the names of features requested in `required` that are missing from `self`.
    pub fn missing_names(self, required: Self) -> Vec<&'static str> {
        let pairs = [
            (required.f16, self.f16, "f16"),
            (required.int8, self.int8, "int8"),
            (required.int16, self.int16, "int16"),
            (required.int64, self.int64, "int64"),
            (required.float64, self.float64, "float64"),
            (required.atomic_f32_add, self.atomic_f32_add, "atomic_f32_add"),
            (
                required.atomic_f32_shared_add,
                self.atomic_f32_shared_add,
                "atomic_f32_shared_add",
            ),
            (
                required.cooperative_matrix,
                self.cooperative_matrix,
                "cooperative_matrix",
            ),
        ];

        let mut missing = Vec::new();
        for (needed, available, name) in pairs {
            if needed && !available {
                missing.push(name);
            }
        }

        missing
    }
}

/// Element component type for a cooperative matrix multiply-accumulate operation.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CooperativeMatrixType {
    F16,
    F32,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
}

/// Execution scope of a cooperative matrix operation.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CooperativeMatrixScope {
    Subgroup,
    Workgroup,
    Device,
    QueueFamily,
}

/// One supported cooperative matrix shape and element type combination.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct CooperativeMatrixProperties {
    pub m_size: u32,
    pub n_size: u32,
    pub k_size: u32,
    pub a_type: CooperativeMatrixType,
    pub b_type: CooperativeMatrixType,
    pub c_type: CooperativeMatrixType,
    pub result_type: CooperativeMatrixType,
    pub saturating_accumulation: bool,
    pub scope: CooperativeMatrixScope,
}

/// Returns `app_name` when non-empty and free of interior NUL bytes, or [DEFAULT_APP_NAME].
#[cfg(any(feature = "vulkan", feature = "metal", test))]
pub(crate) fn sanitize_app_name(app_name: Option<&str>) -> &str {
    match app_name {
        Some(name) if !name.is_empty() && !name.contains('\0') => name,
        _ => DEFAULT_APP_NAME,
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_APP_NAME, GpuFeatures, sanitize_app_name};

    #[test]
    fn gpu_features_presets_have_expected_flags() {
        let none = GpuFeatures::none();
        assert_eq!(none, GpuFeatures::default());
        assert!(!none.f16);
        assert!(!none.cooperative_matrix);

        let default_opt = GpuFeatures::default_optional();
        assert!(default_opt.f16);
        assert!(!default_opt.int8);
        assert!(!default_opt.cooperative_matrix);

        let all = GpuFeatures::all();
        assert!(all.f16);
        assert!(all.int8);
        assert!(all.int16);
        assert!(all.int64);
        assert!(all.float64);
        assert!(all.atomic_f32_add);
        assert!(all.atomic_f32_shared_add);
        assert!(all.cooperative_matrix);
    }

    #[test]
    fn gpu_features_union_and_intersect_combine_flags() {
        let left = GpuFeatures {
            f16: true,
            int8: true,
            ..GpuFeatures::none()
        };
        let right = GpuFeatures {
            int8: true,
            cooperative_matrix: true,
            ..GpuFeatures::none()
        };

        let union = left.union(right);
        assert!(union.f16);
        assert!(union.int8);
        assert!(union.cooperative_matrix);
        assert!(!union.float64);

        let intersection = left.intersect(right);
        assert!(!intersection.f16);
        assert!(intersection.int8);
        assert!(!intersection.cooperative_matrix);
    }

    #[test]
    fn gpu_features_contains_and_missing_names_report_gaps() {
        let supported = GpuFeatures {
            f16: true,
            int16: true,
            ..GpuFeatures::none()
        };
        let required = GpuFeatures {
            f16: true,
            int8: true,
            cooperative_matrix: true,
            ..GpuFeatures::none()
        };

        assert!(supported.contains(GpuFeatures::default_optional()));
        assert!(!supported.contains(required));

        let missing = supported.missing_names(required);
        assert_eq!(missing, vec!["int8", "cooperative_matrix"]);
        assert!(GpuFeatures::all().missing_names(required).is_empty());
    }

    #[test]
    fn sanitize_app_name_falls_back_on_none_empty_or_nul() {
        assert_eq!(sanitize_app_name(None), DEFAULT_APP_NAME);
        assert_eq!(sanitize_app_name(Some("")), DEFAULT_APP_NAME);
        assert_eq!(sanitize_app_name(Some("bad\0name")), DEFAULT_APP_NAME);
        assert_eq!(sanitize_app_name(Some("av-denoise")), "av-denoise");
    }
}
