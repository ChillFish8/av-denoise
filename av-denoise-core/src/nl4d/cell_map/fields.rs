/// The lags a cell reads against, in the order of [LAG_OFFSETS].
pub(crate) const LAG_COUNT: u32 = 4;

/// The frame offset of each lag from the centre.
pub(crate) const LAG_OFFSETS: [i32; LAG_COUNT as usize] = [-2, -1, 1, 2];

/// The lag index of offset -1.
pub(crate) const LAG_PREVIOUS: u32 = 1;

/// The lag index of offset +1.
pub(crate) const LAG_NEXT: u32 = 2;

/// The bits of one lag's neighbour index in a packed lag table.
pub(crate) const LAG_BITS: u32 = 8;

/// The neighbour index a packed lag table holds for a lag with no frame.
pub(crate) const NO_NEIGHBOUR: u32 = (1 << LAG_BITS) - 1;

/// The noise variance of each lag in codes squared, NaN when the lag has no frame.
pub(crate) const CELL_E: u32 = 0;

/// 1 when a lag passes its mean gate, else 0.
pub(crate) const CELL_OK: u32 = CELL_E + LAG_COUNT;

/// The mean of the valid -1 and +1 lag variances, NaN when neither is valid.
pub(crate) const CELL_V: u32 = CELL_OK + LAG_COUNT;

/// The blended noise level in codes.
pub(crate) const CELL_W: u32 = CELL_V + 1;

/// The mean plane-fit variance of the centre and every aligned lag frame.
pub(crate) const CELL_APOOL: u32 = CELL_W + 1;

/// The texture left in the -1 and +1 pair means once their noise is taken out.
pub(crate) const CELL_TEX: u32 = CELL_APOOL + 1;

/// The -1 lag variance, or the +1 lag variance without a -1 frame.
pub(crate) const CELL_EFIRST: u32 = CELL_TEX + 1;

/// 1 when the cell is flat and steady enough to calibrate against and has at least three valid
/// lags, all above 0, else 0.
pub(crate) const CELL_CC: u32 = CELL_EFIRST + 1;

/// The centre cell's mean luma in codes.
pub(crate) const CELL_LUMA: u32 = CELL_CC + 1;

/// The colour block's mean Cb, centred on 0, or 0 with the colour gains off.
pub(crate) const CELL_CB: u32 = CELL_LUMA + 1;

/// The colour block's mean Cr, centred on 0, or 0 with the colour gains off.
pub(crate) const CELL_CR: u32 = CELL_CB + 1;

/// The texture guard's cap in codes, NaN with the guard off or no texture to keep.
pub(crate) const CELL_CAP: u32 = CELL_CR + 1;

/// The pooled variance of each lag, NaN until it is pooled.
pub(crate) const CELL_P: u32 = CELL_CAP + 1;

/// The words of one cell.
pub(crate) const CELL_FIELDS: u32 = CELL_P + LAG_COUNT;

/// The select tag of the calm cells' ratio of their reading to their pooled plane-fit variance.
pub(crate) const SPATIAL_TAG: u32 = LAG_COUNT;

/// The select tags of the readings batch, one per lag then [SPATIAL_TAG].
pub(crate) const READINGS_TAGS: u32 = LAG_COUNT + 1;

/// The queries of the readings batch, one median per tag.
pub(crate) const READINGS_QUERIES: u32 = READINGS_TAGS;

/// The key slots each cell owns in the readings batch, one per tag.
pub(crate) const KEYS_PER_CELL: u32 = READINGS_TAGS;

/// Fewest keys a readings tag needs for its median.
pub(crate) const READINGS_MIN_COUNT: u32 = 200;

/// The pool batch's tag of the consistent cells' smallest pooled lag over their mean pooled lag.
pub(crate) const MINIMUM_TAG: u32 = 0;

/// The pool batch's tag of the consistent cells' reading over their mean pooled lag.
pub(crate) const CALIBRATION_TAG: u32 = 1;

/// The select tags of the pool batch.
pub(crate) const POOL_TAGS: u32 = 2;

/// The queries of the pool batch, one median per tag.
pub(crate) const POOL_QUERIES: u32 = POOL_TAGS;

/// The key slots each cell owns in the pool batch, one per tag.
pub(crate) const POOL_KEYS_PER_CELL: u32 = POOL_TAGS;

/// Fewest keys a pool tag needs for its median.
pub(crate) const POOL_MIN_COUNT: u32 = 200;
