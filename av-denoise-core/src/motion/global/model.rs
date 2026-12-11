/// The `f32` words of one pair model, `a, b, tx, ty, valid`.
///
/// The model maps a luma position in the older frame to the newer one with
/// `x' = a*x - b*y + tx` and `y' = b*x + a*y + ty`. A zero `valid` word means no motion.
pub const MODEL_WORDS: u32 = 5;
