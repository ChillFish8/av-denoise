use crate::engine::MAX_GRID_1D;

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
pub fn order_key_host(value: f32) -> u32 {
    let bits = value.to_bits();

    if bits & 0x8000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
}
