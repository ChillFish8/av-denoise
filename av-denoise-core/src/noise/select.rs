#[cfg(any(feature = "vulkan", feature = "metal"))]
use super::WORD_BYTES;
use crate::engine::MAX_GRID_1D;
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::shader_index::{
    NOISE_SELECT_HISTOGRAM_T1_Q1,
    NOISE_SELECT_HISTOGRAM_T2_Q4,
    NOISE_SELECT_HISTOGRAM_T4_Q11,
    NOISE_SELECT_HISTOGRAM_T5_Q10,
    NOISE_SELECT_HISTOGRAM_T5_Q12,
    NOISE_SELECT_HISTOGRAM_T8_Q16,
};
#[cfg(any(feature = "vulkan", feature = "metal"))]
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch};

/// The digit width of each of the three radix passes, from the top bit down.
pub(crate) const SELECT_DIGIT_BITS: [u32; 3] = [11, 11, 10];

/// How far each pass shifts a key right before taking its digit.
#[cfg(test)]
pub(crate) const SELECT_SHIFTS: [u32; 3] = [
    SELECT_DIGIT_BITS[1] + SELECT_DIGIT_BITS[2],
    SELECT_DIGIT_BITS[2],
    0,
];

/// Bins in one histogram row, enough for the widest digit.
pub(crate) const SELECT_BINS: u32 = 1 << SELECT_DIGIT_BITS[0];

/// Threads in one histogram cube, one element each.
pub const SELECT_CUBE_THREADS: u32 = 256;

/// The words of one published slot, which are the prefix, the remaining rank, the count and the
/// written flag.
pub(crate) const SELECT_SLOT_WORDS: u32 = 4;

/// Published slots per query, one after each of the first two digits.
pub(crate) const SELECT_SLOTS: u32 = 2;

/// The words of one query in the query table, its tag and its rule.
pub const SELECT_QUERY_WORDS: u32 = 2;

/// The words of one tag in the tag table, its first query, its query count and its minimum count.
pub const SELECT_TAG_WORDS: u32 = 3;

/// The written flag of a slot no cube resolved, which reads as an empty set.
pub(crate) const SLOT_EMPTY: u32 = 0;

/// The written flag of a resolved slot.
#[cfg(test)]
pub(crate) const SLOT_WRITTEN: u32 = 1;

/// The written flag of a query whose tag holds fewer elements than its minimum count.
#[cfg(test)]
pub(crate) const SLOT_STOPPED: u32 = 2;

/// The tag that keeps an element out of every query.
pub const UNTAGGED: u32 = u32::MAX;

/// Most queries one batch answers.
pub(crate) const MAX_QUERIES: u32 = 32;

/// The radix passes of one select batch.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const SELECT_PASSES: u32 = SELECT_DIGIT_BITS.len() as u32;

/// The family name of the histogram entries, used when no entry fits a batch.
#[cfg(any(feature = "vulkan", feature = "metal"))]
const HISTOGRAM_NAME: &str = "noise_select_histogram";

/// One histogram entry and the batch shape its shared arrays are sized for.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) struct HistogramVariant {
    /// The tag count of the batch.
    pub(crate) tags: u32,
    /// The query count of the batch.
    pub(crate) queries: u32,
    /// The entry sized for this shape.
    pub(crate) kernel: &'static KernelEntry,
}

/// Every histogram entry, one per batch shape production builds.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) const HISTOGRAM_VARIANTS: [HistogramVariant; 6] = [
    HistogramVariant {
        tags: 1,
        queries: 1,
        kernel: &NOISE_SELECT_HISTOGRAM_T1_Q1,
    },
    HistogramVariant {
        tags: 2,
        queries: 4,
        kernel: &NOISE_SELECT_HISTOGRAM_T2_Q4,
    },
    HistogramVariant {
        tags: 4,
        queries: 11,
        kernel: &NOISE_SELECT_HISTOGRAM_T4_Q11,
    },
    HistogramVariant {
        tags: 5,
        queries: 10,
        kernel: &NOISE_SELECT_HISTOGRAM_T5_Q10,
    },
    HistogramVariant {
        tags: 5,
        queries: 12,
        kernel: &NOISE_SELECT_HISTOGRAM_T5_Q12,
    },
    HistogramVariant {
        tags: 8,
        queries: 16,
        kernel: &NOISE_SELECT_HISTOGRAM_T8_Q16,
    },
];

#[cfg(any(feature = "vulkan", feature = "metal"))]
const _: () = {
    let mut index = 0;
    while index < HISTOGRAM_VARIANTS.len() {
        let workgroup = HISTOGRAM_VARIANTS[index].kernel.workgroup;
        assert!(
            workgroup[0] == SELECT_CUBE_THREADS,
            "every histogram entry runs one thread per element of its workgroup"
        );
        index += 1;
    }
};

/// Which element of a sorted set a query picks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RankRule {
    First = 0,
    Last = 1,
    /// `(count - 1) / 2`, the lower of the two middle elements.
    MedianLow = 2,
    /// `count / 2`.
    MedianHigh = 3,
    /// `(count - 1) / 4`, the floor of the quarter point.
    QuartileLow = 4,
    /// `(count + 2) / 4`, the ceiling of the quarter point.
    QuartileHigh = 5,
    /// `(count - 1) * 2 / 5`, the 40th percentile.
    TextureShare = 6,
}

#[cfg(test)]
impl RankRule {
    /// The 0-based rank the rule picks from `count` elements. `count` must be above 0.
    pub(crate) fn rank(self, count: u32) -> u32 {
        assert!(count > 0, "a rank needs at least one element, got {count}");

        match self {
            RankRule::First => 0,
            RankRule::Last => count - 1,
            RankRule::MedianLow => (count - 1) / 2,
            RankRule::MedianHigh => count / 2,
            RankRule::QuartileLow => (count - 1) / 4,
            RankRule::QuartileHigh => (count + 2) / 4,
            RankRule::TextureShare => (count - 1) * 2 / 5,
        }
    }
}

/// One order statistic, the element `rule` picks among the elements tagged `tag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectQuery {
    pub tag: u32,
    pub rule: RankRule,
}

/// Panics unless a batch of `len` elements, `tag_count` tags and `query_count` queries fits the
/// histogram kernel.
pub(crate) fn assert_batch_shape(len: u32, tag_count: u32, query_count: u32) {
    let cubes = len.div_ceil(SELECT_CUBE_THREADS);

    assert!(len > 0, "a select batch needs at least one element");
    assert!(cubes <= MAX_GRID_1D, "{cubes} cubes exceed the 1D grid limit");
    assert!(tag_count > 0, "a select batch needs at least one tag");
    assert!(
        tag_count <= SELECT_CUBE_THREADS,
        "{tag_count} tags exceed one flag per histogram thread"
    );
    assert!(query_count > 0, "a select batch needs at least one query");
    assert!(
        query_count <= MAX_QUERIES,
        "{query_count} queries exceed the batch limit of {MAX_QUERIES}"
    );
}

/// The pass whose rows pass `pass` reads, which is pass 2 for pass 0, since it reads none.
#[cfg(any(test, feature = "bench-api"))]
pub fn read_pass(pass: u32) -> u32 {
    if pass == 0 { 2 } else { pass - 1 }
}

/// The first histogram row pass `pass` adds to, and how many rows it adds to.
///
/// Pass 0 adds to the tag rows, and passes 1 and 2 add to one row per query.
pub(crate) fn pass_row_span(tag_count: u32, query_count: u32, pass: u32) -> (u32, u32) {
    match pass {
        0 => (0, tag_count),
        1 => (tag_count, query_count),
        _ => (tag_count + query_count, query_count),
    }
}

/// Histogram words for `tag_count` pass-0 rows and two rows per query.
pub fn histogram_len(tag_count: u32, query_count: u32) -> u32 {
    let rows = tag_count + 2 * query_count;
    rows * SELECT_BINS
}

/// State words for two slots per query.
pub fn state_len(query_count: u32) -> u32 {
    query_count * SELECT_SLOTS * SELECT_SLOT_WORDS
}

/// The `[tag, rule]` words of every query.
pub fn query_table(queries: &[SelectQuery], tag_count: u32) -> Vec<u32> {
    let mut words = Vec::with_capacity(queries.len() * SELECT_QUERY_WORDS as usize);

    for query in queries {
        assert!(
            query.tag < tag_count,
            "query tag {} is past {tag_count} tags",
            query.tag
        );
        words.push(query.tag);
        words.push(query.rule as u32);
    }

    words
}

/// The `[first_query, query_count, min_count]` words of every tag.
pub fn tag_table(queries: &[SelectQuery], min_counts: &[u32]) -> Vec<u32> {
    let grouped = queries.windows(2).all(|pair| pair[0].tag <= pair[1].tag);
    assert!(grouped, "queries must be grouped by tag");

    let mut words = Vec::with_capacity(min_counts.len() * SELECT_TAG_WORDS as usize);

    for (tag, &min_count) in min_counts.iter().enumerate() {
        let tag = tag as u32;
        let first = queries.partition_point(|query| query.tag < tag);
        let end = queries.partition_point(|query| query.tag <= tag);
        let count = end - first;

        words.push(first as u32);
        words.push(count as u32);
        words.push(min_count);
    }

    words
}

/// The order key of `value`, which sorts as the float does.
#[cfg(any(test, feature = "bench-api"))]
pub fn order_key_host(value: f32) -> u32 {
    let bits = value.to_bits();

    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}

/// The histogram entry sized for `tag_count` tags and `query_count` queries.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub(crate) fn histogram_kernel(tag_count: u32, query_count: u32) -> Result<&'static KernelEntry, GpuError> {
    let matching = HISTOGRAM_VARIANTS
        .iter()
        .find(|variant| variant.tags == tag_count && variant.queries == query_count);

    let Some(variant) = matching else {
        let variant = format!("{tag_count} tags and {query_count} queries");
        return Err(GpuError::MissingVariant {
            name: HISTOGRAM_NAME,
            variant,
        });
    };

    Ok(variant.kernel)
}

/// Order statistics over one tagged key array, answered by three radix passes.
#[cfg(any(feature = "vulkan", feature = "metal"))]
pub struct SelectBatch {
    /// The order key of each element.
    pub(super) keys: GpuBuffer,
    /// The tag of each element, or [UNTAGGED].
    pub(super) tags: GpuBuffer,
    /// The elements in the batch, at least 1.
    len: u32,
    /// The tag and rule of each query.
    query_table: GpuBuffer,
    /// The first query, query count and minimum count of each tag.
    tag_table: GpuBuffer,
    /// The tags elements may carry, each with its own pass-0 row.
    tag_count: u32,
    /// The queries the batch answers, each with one row in each of passes 1 and 2.
    query_count: u32,
    /// The tag rows, then one row per query for each of passes 1 and 2.
    pub(super) histogram: GpuBuffer,
    /// The slots the passes publish for each query.
    pub(super) state: GpuBuffer,
    /// The histogram entry sized for this batch's tags and queries.
    kernel: &'static KernelEntry,
}

#[cfg(any(feature = "vulkan", feature = "metal"))]
impl SelectBatch {
    /// A batch of `len` elements, with every tag `UNTAGGED`, a zeroed histogram and an empty state.
    ///
    /// `min_counts` holds one entry per tag. `queries` must be grouped by tag.
    pub fn new(
        client: &GpuClient,
        len: u32,
        min_counts: &[u32],
        queries: &[SelectQuery],
    ) -> Result<SelectBatch, GpuError> {
        let keys = vec![0_u32; len as usize];
        let tags = vec![UNTAGGED; len as usize];

        Self::from_elements(client, &keys, &tags, min_counts, queries)
    }

    /// A batch whose keys and tags start as `keys` and `tags`.
    ///
    /// Fails when no histogram entry is sized for the batch's tag and query counts.
    ///
    /// # Panics
    ///
    /// Panics on an empty batch, a batch past the 1D grid limit, or a tag or query count that is
    /// zero or past its limit.
    pub fn from_elements(
        client: &GpuClient,
        keys: &[u32],
        tags: &[u32],
        min_counts: &[u32],
        queries: &[SelectQuery],
    ) -> Result<SelectBatch, GpuError> {
        let len = keys.len() as u32;
        let tag_count = min_counts.len() as u32;
        let query_count = queries.len() as u32;

        assert_eq!(tags.len(), keys.len(), "every key needs a tag");
        assert_batch_shape(len, tag_count, query_count);

        let kernel = histogram_kernel(tag_count, query_count)?;

        let query_words = query_table(queries, tag_count);
        let tag_words = tag_table(queries, min_counts);
        let histogram_len = histogram_len(tag_count, query_count);
        let histogram_words = vec![0_i32; histogram_len as usize];
        let state_len = state_len(query_count);
        let state_words = vec![SLOT_EMPTY; state_len as usize];

        let keys = client.upload(keys)?;
        let tags = client.upload(tags)?;
        let query_table = client.upload(&query_words)?;
        let tag_table = client.upload(&tag_words)?;
        let histogram = client.upload(&histogram_words)?;
        let state = client.upload(&state_words)?;

        Ok(SelectBatch {
            keys,
            tags,
            len,
            query_table,
            tag_table,
            tag_count,
            query_count,
            histogram,
            state,
            kernel,
        })
    }

    pub fn keys(&self) -> &GpuBuffer {
        &self.keys
    }

    pub fn tags(&self) -> &GpuBuffer {
        &self.tags
    }

    pub fn histogram(&self) -> &GpuBuffer {
        &self.histogram
    }

    pub fn state(&self) -> &GpuBuffer {
        &self.state
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub fn query_table(&self) -> &GpuBuffer {
        &self.query_table
    }

    #[cfg(any(test, feature = "bench-api"))]
    pub fn tag_table(&self) -> &GpuBuffer {
        &self.tag_table
    }

    #[cfg_attr(
        any(test, feature = "bench-api"),
        expect(
            clippy::len_without_is_empty,
            reason = "a batch always holds at least one element"
        )
    )]
    pub fn len(&self) -> u32 {
        self.len
    }

    pub fn tag_count(&self) -> u32 {
        self.tag_count
    }

    pub fn query_count(&self) -> u32 {
        self.query_count
    }

    /// Queues the three histogram passes, returning how many launches that took.
    pub fn queue(&self, client: &GpuClient) -> Result<u32, GpuError> {
        for pass in 0..SELECT_PASSES {
            self.queue_pass(client, pass)?;
        }

        Ok(SELECT_PASSES)
    }

    /// Queues histogram pass `pass` alone, which reads the rows of the pass before it.
    pub fn queue_pass(&self, client: &GpuClient, pass: u32) -> Result<(), GpuError> {
        if pass >= SELECT_PASSES {
            return Err(GpuError::LaunchMismatch {
                name: self.kernel.name,
                what: "radix passes",
                expected: SELECT_PASSES as usize,
                got: pass as usize + 1,
            });
        }

        let read_pass = if pass == 0 { SELECT_PASSES - 1 } else { pass - 1 };
        let rows_in = self.pass_rows(read_pass);
        let rows_out = self.pass_rows(pass);
        let cubes = self.len.div_ceil(SELECT_CUBE_THREADS);

        let spec = [self.len];
        let push = [pass];
        let bindings = [
            self.keys.whole(),
            self.tags.whole(),
            self.query_table.whole(),
            self.tag_table.whole(),
            rows_in,
            rows_out,
            self.state.whole(),
        ];
        let launch = Launch {
            kernel: self.kernel,
            spec: &spec,
            push: bytemuck::cast_slice(&push),
            bindings: &bindings,
            groups: [cubes, 1, 1],
        };
        client.dispatch(&launch)
    }

    /// The histogram rows pass `pass` adds to.
    fn pass_rows(&self, pass: u32) -> BufferRange<'_> {
        let (first_row, rows) = pass_row_span(self.tag_count, self.query_count, pass);
        let row_bytes = u64::from(SELECT_BINS) * WORD_BYTES;
        let offset = u64::from(first_row) * row_bytes;
        let bytes = u64::from(rows) * row_bytes;

        self.histogram.range(offset, bytes)
    }
}
