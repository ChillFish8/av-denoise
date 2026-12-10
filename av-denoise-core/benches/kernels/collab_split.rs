use std::marker::PhantomData;

use av_denoise_core::bench_api::collab::geometry::ref_count;
use av_denoise_core::bench_api::tune_sites::{
    CollabFilterSite,
    CollabSearchSite,
    CollabVariant,
    FilterCandidate,
    SearchOutputs,
    SearchVariant,
};
use av_denoise_core::tune::{DeviceLimits, SiteCandidate, VariantSite, fit_candidates};
use cubecl::benchmark::Benchmark;
use cubecl::prelude::*;
use cubecl::server::Handle;

use super::collab_fused::{CollabFusedBench, CollabFusedInput};
use super::{HEIGHT, WIDTH, block_sync, shapes_with_channels};

/// Which half of the split collab pass a bench times.
#[derive(Debug, Clone, Copy)]
pub enum SplitKernel {
    Search(SearchVariant),
    Filter(FilterCandidate),
}

/// One half of the split collab pass over the fused bench's 1080p ring and geometry.
///
/// Each bench fills its own member buffer once with the baseline search, so the filter reads real
/// groups.
pub struct CollabSplitBench {
    pub client: Client,
    pub channels: u32,
    pub channel_name: &'static str,
    pub kernel: SplitKernel,
    /// Searches from an f16 copy of the ring.
    pub f16_search: bool,
}

#[derive(Clone)]
pub struct CollabSplitInput {
    pub fused: CollabFusedInput,
    pub members: Handle,
}

/// The search variants and filter candidates this device runs for a bench of `channels`, baseline
/// first.
pub fn fitted_split_kernels(client: &Client, channels: u32, channel_name: &'static str) -> Vec<SplitKernel> {
    let first = SearchVariant(CollabVariant::BASELINE);
    let probe = CollabSplitBench {
        client: client.clone(),
        channels,
        channel_name,
        kernel: SplitKernel::Search(first),
        f16_search: false,
    };
    let input = probe.input();
    let (search, filter) = probe.sites(&input);
    let limits = DeviceLimits::from_client(client);

    let searches = fit_candidates(&search, &limits).expect("the search baseline fits the bench device");
    let filters = fit_candidates(&filter, &limits).expect("the filter baseline fits the bench device");
    let search_kernels = searches.into_iter().map(SplitKernel::Search);
    let filter_kernels = filters.into_iter().map(SplitKernel::Filter);

    search_kernels.chain(filter_kernels).collect()
}

impl CollabSplitBench {
    /// The fused bench's buffers and a zeroed member buffer.
    fn input(&self) -> CollabSplitInput {
        let fused_bench = self.fused();
        let fused = fused_bench.prepare();
        let refs = ref_count(WIDTH, HEIGHT);
        let members = SearchOutputs::zeroed(&self.client, refs);

        CollabSplitInput {
            fused,
            members: members.members,
        }
    }

    fn fused(&self) -> CollabFusedBench {
        CollabFusedBench {
            client: self.client.clone(),
            channels: self.channels,
            channel_name: self.channel_name,
            split_mv: false,
            colour: false,
            pooled: false,
            f16_search: self.f16_search,
            candidate: CollabVariant::BASELINE,
        }
    }

    /// The search and filter sites over `input`, sharing its member buffer.
    fn sites(&self, input: &CollabSplitInput) -> (CollabSearchSite<f32>, CollabFilterSite) {
        let fused_bench = self.fused();
        let fused = fused_bench.site(&input.fused);
        let refs = ref_count(WIDTH, HEIGHT);
        let outputs = SearchOutputs {
            members: input.members.clone(),
            refs,
        };

        let search = CollabSearchSite {
            client: self.client.clone(),
            inputs: fused.inputs.clone(),
            values: fused.values,
            shape: fused.shape,
            outputs,
            search: PhantomData,
        };
        let filter = CollabFilterSite {
            client: self.client.clone(),
            inputs: fused.inputs,
            members: input.members.clone(),
            values: fused.values,
            shape: fused.shape,
            outputs: fused.outputs,
        };

        (search, filter)
    }

    /// The search site over `input`, scoring its candidates from the f16 ring.
    fn search_site_f16(&self, input: &CollabSplitInput) -> CollabSearchSite<half::f16> {
        let fused_bench = self.fused();
        let fused = fused_bench.site_f16(&input.fused);
        let refs = ref_count(WIDTH, HEIGHT);
        let outputs = SearchOutputs {
            members: input.members.clone(),
            refs,
        };

        CollabSearchSite {
            client: self.client.clone(),
            inputs: fused.inputs,
            values: fused.values,
            shape: fused.shape,
            outputs,
            search: PhantomData,
        }
    }

    /// Runs the search `variant` over `input`, from the f16 ring when the bench searches in f16.
    fn launch_search(&self, input: &CollabSplitInput, variant: SearchVariant) {
        if self.f16_search {
            let search = self.search_site_f16(input);
            let outputs = search.real_outputs();
            search.launch(variant, &outputs);
        } else {
            let (search, _) = self.sites(input);
            let outputs = search.real_outputs();
            search.launch(variant, &outputs);
        }
    }
}

impl Benchmark for CollabSplitBench {
    type Input = CollabSplitInput;
    type Output = ();

    fn prepare(&self) -> Self::Input {
        let input = self.input();

        let collab_baseline = CollabVariant::for_client(&self.client);
        let baseline = SearchVariant(collab_baseline);
        self.launch_search(&input, baseline);
        block_sync(&self.client);

        input
    }

    fn execute(&self, args: Self::Input) -> Result<(), String> {
        match self.kernel {
            SplitKernel::Search(variant) => {
                self.launch_search(&args, variant);
            },
            SplitKernel::Filter(candidate) => {
                let (_, filter) = self.sites(&args);
                let outputs = filter.real_outputs();
                filter.launch(candidate, &outputs);
            },
        }

        Ok(())
    }

    fn name(&self) -> String {
        let (site, candidate) = match self.kernel {
            SplitKernel::Search(variant) => (SearchVariant::SITE, variant.name()),
            SplitKernel::Filter(candidate) => (FilterCandidate::SITE, candidate.name()),
        };
        let search = if self.f16_search { "_f16" } else { "" };

        format!("{site}/{candidate}/1080p_{}{search}", self.channel_name)
    }

    fn sync(&self) {
        block_sync(&self.client);
    }

    fn shapes(&self) -> Vec<Vec<usize>> {
        shapes_with_channels(self.channels)
    }
}
