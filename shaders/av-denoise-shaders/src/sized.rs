/// Emits one compute entry point per row, each calling a kernel body with that row's const generics.
///
/// The first argument is the body function and the parameter list every entry takes, `#[spirv]`
/// attributes included. Each row is `(suffix, threads, consts...)`, where `suffix` is an
/// identifier or an integer. `threads` is either one size or a parenthesised list of up to three
/// sizes. The entry for a row is named `<kernel>_<suffix>`, and it passes its parameters through to
/// the body in order. Attributes written before the body function go on every entry.
///
/// ```ignore
/// fn scale_body<const FACTOR: u32>(global_id: UVec3, values: &mut [u32]) {
///     let index = global_id.x as usize;
///     values[index] *= FACTOR;
/// }
///
/// sized_entries!(
///     scale_body(
///         #[spirv(global_invocation_id)] global_id: UVec3,
///         #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [u32],
///     ),
///     [(double, 64, 2), (triple, (16, 4), 3)],
/// );
/// ```
///
/// This emits `scale_body_double` on 64 threads and `scale_body_triple` on 16 by 4 threads.
macro_rules! sized_entries {
    (
        @rows $attrs:tt $kernel:ident $params:tt
        [$(($suffix:tt, $threads:tt $(, $value:tt)* $(,)?)),* $(,)?]
    ) => {
        $(
            sized_entries!(@entry $attrs $kernel $params $suffix $threads [$($value)*]);
        )*
    };
    (@entry [$($attr:tt)*] $kernel:ident $params:tt $suffix:ident ($($size:tt),+) [$($value:tt)*]) => {
        $($attr)*
        #[spirv(compute(threads($($size),+)))]
        pub fn ${concat($kernel, _, $suffix)} $params {
            sized_entries!(@call $kernel [$($value)*] $params);
        }
    };
    (@entry [$($attr:tt)*] $kernel:ident $params:tt $suffix:literal ($($size:tt),+) [$($value:tt)*]) => {
        $($attr)*
        #[spirv(compute(threads($($size),+)))]
        pub fn ${concat($kernel, _, $suffix)} $params {
            sized_entries!(@call $kernel [$($value)*] $params);
        }
    };
    (@entry $attrs:tt $kernel:ident $params:tt $suffix:tt $size:tt [$($value:tt)*]) => {
        sized_entries!(@entry $attrs $kernel $params $suffix ($size) [$($value)*]);
    };
    (@call $kernel:ident [$($value:tt)*] ($($(#[$($attr:tt)*])* $arg:ident: $ty:ty),* $(,)?)) => {
        $kernel::<$($value),*>($($arg),*)
    };
    ($(#[$meta:meta])* $kernel:ident $params:tt, $rows:tt $(,)?) => {
        sized_entries!(@rows [$(#[$meta])*] $kernel $params $rows);
    };
}

pub(crate) use sized_entries;
