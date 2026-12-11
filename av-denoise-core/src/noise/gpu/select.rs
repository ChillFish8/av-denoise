use super::WORD_BYTES;
use crate::gpu::shader_index::{
    NOISE_SELECT_HISTOGRAM_T1_Q1,
    NOISE_SELECT_HISTOGRAM_T2_Q4,
    NOISE_SELECT_HISTOGRAM_T4_Q11,
    NOISE_SELECT_HISTOGRAM_T5_Q10,
    NOISE_SELECT_HISTOGRAM_T5_Q12,
    NOISE_SELECT_HISTOGRAM_T8_Q16,
};
use crate::gpu::{BufferRange, GpuBuffer, GpuClient, GpuError, KernelEntry, Launch};
use crate::noise::select::{
    SELECT_BINS,
    SELECT_CUBE_THREADS,
    SELECT_DIGIT_BITS,
    SLOT_EMPTY,
    SelectQuery,
    UNTAGGED,
    assert_batch_shape,
    histogram_len,
    pass_row_span,
    query_table,
    state_len,
    tag_table,
};

/// The radix passes of one select batch.
const SELECT_PASSES: u32 = SELECT_DIGIT_BITS.len() as u32;

/// The family name of the histogram entries, used when no entry fits a batch.
const HISTOGRAM_NAME: &str = "noise_select_histogram";

/// One histogram entry and the batch shape its shared arrays are sized for.
pub(crate) struct HistogramVariant {
    /// The tag count of the batch.
    pub(crate) tags: u32,
    /// The query count of the batch.
    pub(crate) queries: u32,
    /// The entry sized for this shape.
    pub(crate) kernel: &'static KernelEntry,
}

/// Every histogram entry, one per batch shape production builds.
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

/// The histogram entry sized for `tag_count` tags and `query_count` queries.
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
pub struct GpuSelectBatch {
    /// The order key of each element.
    pub(super) keys: GpuBuffer,
    /// The tag of each element, or [UNTAGGED](crate::noise::select::UNTAGGED).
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

impl GpuSelectBatch {
    /// A batch of `len` elements, with every tag `UNTAGGED`, a zeroed histogram and an empty state.
    ///
    /// `min_counts` holds one entry per tag. `queries` must be grouped by tag.
    pub fn new(
        client: &GpuClient,
        len: u32,
        min_counts: &[u32],
        queries: &[SelectQuery],
    ) -> Result<GpuSelectBatch, GpuError> {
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
    ) -> Result<GpuSelectBatch, GpuError> {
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

        Ok(GpuSelectBatch {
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

    pub fn query_table(&self) -> &GpuBuffer {
        &self.query_table
    }

    pub fn tag_table(&self) -> &GpuBuffer {
        &self.tag_table
    }

    #[expect(
        clippy::len_without_is_empty,
        reason = "a batch always holds at least one element"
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
