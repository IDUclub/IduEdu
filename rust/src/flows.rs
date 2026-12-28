//! Flow assignment along shortest-path forests (gravity-type distribution of trips).
//!
//! Every cluster of sources runs one multi-source Dijkstra to the inclusive `cutoff`. Each reached node
//! other than a source is a destination weighted by `node_weights[node] * decay(cost)`; the summed flow of the
//! cluster's sources is split between the destinations in proportion to these weights and carried back
//! along the search tree towards the sources. An arc keeps the flow of a cluster only when that flow
//! exceeds `min_flow`, or when the arc leaves a source and the flow is positive; the kept flows of all
//! clusters are summed per arc.
//!
//! Search ties follow [`crate::dijkstra`]: at an equal cost a node joins the source with the lower
//! position. Costs are summed in float32, flows in float64.

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::analysis::{new_ranks, Forest, StaticForest};
use crate::csr::Csr;
use crate::dijkstra::Scratch;

/// Weight of a destination by its cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlowDecay {
    /// Weight 1.
    Flat,
    /// `exp(-beta * t)`.
    Exp { beta: f64 },
    /// `exp(-0.5 * ((t - mean) / std)^2)`.
    Gaussian { mean: f64, std: f64 },
}

impl FlowDecay {
    #[inline]
    fn weight(&self, t: f64) -> f64 {
        match *self {
            FlowDecay::Flat => 1.0,
            FlowDecay::Exp { beta } => (-beta * t).exp(),
            FlowDecay::Gaussian { mean, std } => {
                let z = (t - mean) / std;
                (-0.5 * z * z).exp()
            }
        }
    }
}

/// Flows of the cluster of `sources` added to `out` (one value per arc in CSR order), along the forest `f`
/// grown from them. Destinations are the entries that end at their node, other than the sources. In a graph
/// whose nodes from `homes` on repeat the sources as destinations (the turn graph), such a node reached straight
/// from a source is the source itself.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cluster_flows<F: Forest>(
    f: &mut F,
    branch: &mut Vec<f64>,
    sources: &[i32],
    flows: &[f64],
    node_weights: &[f64],
    decay: FlowDecay,
    cutoff: f32,
    min_flow: f64,
    homes: usize,
    out: &mut [f64],
) {
    f.grow(sources, &[], cutoff);
    let len = f.len();
    let cluster_flow: f64 = flows.iter().sum();
    let mut score_sum = 0.0f64;
    branch.clear();
    branch.resize(len, 0.0);
    for (e, b) in branch.iter_mut().enumerate() {
        let Some(parent) = f.parent(e) else {
            continue;
        };
        if !f.ends(e) || (f.node(e) >= homes && f.parent(parent).is_none()) {
            continue;
        }
        let score = node_weights[f.node(e)] * decay.weight(f.cost(e) as f64);
        if score > 0.0 {
            *b = score;
            score_sum += score;
        }
    }
    if score_sum > 0.0 && cluster_flow > 0.0 {
        for b in branch.iter_mut() {
            *b = cluster_flow * *b / score_sum;
        }
        for e in (0..len).rev() {
            let Some(parent) = f.parent(e) else {
                continue;
            };
            let flow = branch[e];
            branch[parent] += flow;
            let from_source = f.parent(parent).is_none();
            if flow > min_flow || (from_source && flow > 0.0) {
                out[f.arc(e)] += flow;
            }
        }
    }
    f.clear();
}

/// Run `cluster` over the clusters in parallel, each worker with its own buffers from `init`, and sum the
/// flows of `m` arcs. `cluster_offsets` slice `sources` and `source_flows`.
pub(crate) fn sum_clusters<W>(
    m: usize,
    sources: &[i32],
    source_flows: &[f64],
    cluster_offsets: &[i64],
    init: impl Fn() -> W + Sync,
    cluster: impl Fn(&mut W, &[i32], &[f64], &mut [f64]) + Sync,
) -> Vec<f64> {
    let clusters = cluster_offsets.len().saturating_sub(1);
    let next = AtomicUsize::new(0);
    let workers = rayon::current_num_threads().min(clusters).max(1);
    (0..workers)
        .into_par_iter()
        .map(|_| {
            let mut out = vec![0.0f64; m];
            let mut work = init();
            loop {
                let c = next.fetch_add(1, Ordering::Relaxed);
                if c >= clusters {
                    break;
                }
                let (a, b) = (cluster_offsets[c] as usize, cluster_offsets[c + 1] as usize);
                if a == b {
                    continue;
                }
                cluster(&mut work, &sources[a..b], &source_flows[a..b], &mut out);
            }
            out
        })
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
        .unwrap_or_else(|| vec![0.0f64; m])
}

/// Summed flows per arc of all clusters; `cluster_offsets` slice `sources` and `source_flows`.
#[allow(clippy::too_many_arguments)]
pub fn assign_flows(
    g: Csr,
    sources: &[i32],
    source_flows: &[f64],
    cluster_offsets: &[i64],
    node_weights: &[f64],
    decay: FlowDecay,
    cutoff: f32,
    min_flow: f64,
    homes: usize,
) -> Vec<f64> {
    let n = g.n();
    sum_clusters(
        g.indices.len(),
        sources,
        source_flows,
        cluster_offsets,
        || (Scratch::new(n), new_ranks(n), Vec::new()),
        |(sc, rank, branch), s, flows, out| {
            let mut forest = StaticForest {
                g,
                rev: None,
                sc,
                rank,
                tree: true,
            };
            cluster_flows(
                &mut forest,
                branch,
                s,
                flows,
                node_weights,
                decay,
                cutoff,
                min_flow,
                homes,
                out,
            );
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csr<'a>(indptr: &'a [i32], indices: &'a [i32], data: &'a [f32]) -> Csr<'a> {
        Csr {
            indptr,
            indices,
            data,
        }
    }

    #[test]
    fn flow_of_a_path_is_carried_back_to_the_source() {
        // 0 -> 1 -> 2, weights only at 2: the whole flow runs along both arcs.
        let (indptr, indices, data) = ([0, 1, 2, 2], [1, 2], [1.0f32, 1.0]);
        let g = csr(&indptr, &indices, &data);
        let out = assign_flows(
            g,
            &[0],
            &[10.0],
            &[0, 1],
            &[0.0, 0.0, 1.0],
            FlowDecay::Flat,
            f32::INFINITY,
            0.0,
            usize::MAX,
        );
        assert_eq!(out, vec![10.0, 10.0]);
    }

    #[test]
    fn equal_costs_go_to_the_lower_source_position() {
        // Sources 2 and 0 reach node 1 at cost 1 each: node 1 joins source 0.
        let (indptr, indices, data) = ([0, 1, 1, 3], [1, 1, 0], [1.0f32, 1.0, 5.0]);
        let g = csr(&indptr, &indices, &data);
        let out = assign_flows(
            g,
            &[2, 0],
            &[1.0, 1.0],
            &[0, 2],
            &[0.0, 1.0, 0.0],
            FlowDecay::Flat,
            3.0,
            0.0,
            usize::MAX,
        );
        // Arc 0->1 (position 0) carries the cluster flow of 2.
        assert_eq!(out, vec![2.0, 0.0, 0.0]);
    }

    #[test]
    fn min_flow_drops_small_inner_arcs_but_keeps_arcs_from_sources() {
        // 0 -> 1 -> 2; weight 1 at node 1 and 1e-3 at node 2.
        let (indptr, indices, data) = ([0, 1, 2, 2], [1, 2], [1.0f32, 1.0]);
        let g = csr(&indptr, &indices, &data);
        let w = [0.0, 1.0, 1e-3];
        let out = assign_flows(
            g,
            &[0],
            &[1.0],
            &[0, 1],
            &w,
            FlowDecay::Flat,
            f32::INFINITY,
            0.01,
            usize::MAX,
        );
        assert!((out[0] - 1.0).abs() < 1e-12);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn a_source_repeated_as_a_destination_is_not_its_own_destination() {
        // Source 0 reaches its copy 2 at no cost and node 1, whose copy is 3: all the flow goes to 3.
        let (indptr, indices, data) = ([0, 2, 3, 3, 3], [1, 2, 3], [1.0f32, 0.0, 0.0]);
        let g = csr(&indptr, &indices, &data);
        let out = assign_flows(
            g,
            &[0],
            &[4.0],
            &[0, 1],
            &[0.0, 0.0, 1.0, 1.0],
            FlowDecay::Flat,
            f32::INFINITY,
            0.0,
            2,
        );
        assert_eq!(out, vec![4.0, 0.0, 4.0]);
    }

    #[test]
    fn empty_clusters_and_zero_weights_give_nothing() {
        let (indptr, indices, data) = ([0, 1, 1], [1], [1.0f32]);
        let g = csr(&indptr, &indices, &data);
        let out = assign_flows(
            g,
            &[0],
            &[5.0],
            &[0, 0, 1],
            &[0.0, 0.0],
            FlowDecay::Flat,
            10.0,
            0.0,
            usize::MAX,
        );
        assert_eq!(out, vec![0.0]);
    }

    #[test]
    fn gaussian_decay_matches_its_formula() {
        let d = FlowDecay::Gaussian {
            mean: 10.0,
            std: 5.0,
        };
        assert!((d.weight(15.0) - (-0.5f64).exp()).abs() < 1e-15);
    }
}
