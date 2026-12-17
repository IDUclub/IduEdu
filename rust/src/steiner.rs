//! Mehlhorn's Steiner forest approximation with free connections within terminal groups.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use crate::csr::{self, Csr, Reduce};
use crate::dijkstra::Scratch;

#[derive(Debug, PartialEq)]
pub(crate) struct Link {
    pub a: i32,
    pub b: i32,
    pub cost: f64,
    pub path: Vec<i32>,
}

#[derive(Debug, Default, PartialEq)]
pub(crate) struct Forest {
    pub links: Vec<Link>,
    pub arcs: Vec<(i32, i32, f32)>,
    pub components: Vec<i32>,
}

struct Groups {
    parent: Vec<usize>,
    size: Vec<usize>,
}

impl Groups {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
        }
    }

    fn find(&mut self, mut a: usize) -> usize {
        while self.parent[a] != a {
            self.parent[a] = self.parent[self.parent[a]];
            a = self.parent[a];
        }
        a
    }

    fn join(&mut self, a: usize, b: usize) -> bool {
        let (mut a, mut b) = (self.find(a), self.find(b));
        if a == b {
            return false;
        }
        if self.size[a] < self.size[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        self.size[a] += self.size[b];
        true
    }

    fn labels(&mut self) -> Vec<i32> {
        let mut ids = vec![-1; self.parent.len()];
        let mut next = 0;
        (0..ids.len())
            .map(|i| {
                let root = self.find(i);
                if ids[root] == -1 {
                    ids[root] = next;
                    next += 1;
                }
                ids[root]
            })
            .collect()
    }
}

#[derive(Clone, Copy)]
struct Boundary {
    u: i32,
    v: i32,
    weight: f32,
    cost: f64,
}

impl Boundary {
    fn key(self) -> (f64, i32, i32) {
        (self.cost, self.u, self.v)
    }
}

type Boundaries = HashMap<(usize, usize), Boundary>;

fn keep_cheapest(map: &mut Boundaries, pair: (usize, usize), edge: Boundary) {
    map.entry(pair)
        .and_modify(|best| {
            if edge.key() < best.key() {
                *best = edge;
            }
        })
        .or_insert(edge);
}

fn ordered<T: Ord>(a: T, b: T) -> (T, T) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

type CsrArrays = (Vec<i32>, Vec<i32>, Vec<f32>);

fn undirected(g: Csr) -> Result<CsrArrays, &'static str> {
    let (mut rows, mut cols, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for u in 0..g.n() {
        let (neighbours, costs) = g.row(u);
        for (&v, &w) in neighbours.iter().zip(costs) {
            if u != v as usize && w.is_finite() {
                rows.extend([u as i64, v as i64]);
                cols.extend([v as i64, u as i64]);
                weights.extend([w, w]);
            }
        }
    }
    let symmetric = csr::build(g.n(), &rows, &cols, &weights, Reduce::Min);
    if symmetric.1.len() > i32::MAX as usize {
        return Err("the undirected graph has too many CSR entries for int32 offsets");
    }
    Ok(symmetric)
}

fn boundaries(g: Csr, search: &Scratch, region: &[usize]) -> Boundaries {
    (0..g.n())
        .into_par_iter()
        .fold(Boundaries::new, |mut map, u| {
            if region[u] != usize::MAX {
                let (neighbours, weights) = g.row(u);
                let du = f64::from(search.cost(u));
                for (&v, &weight) in neighbours.iter().zip(weights) {
                    let j = v as usize;
                    if u < j && region[j] != usize::MAX && region[u] != region[j] {
                        let cost = du + f64::from(weight) + f64::from(search.cost(j));
                        keep_cheapest(
                            &mut map,
                            ordered(region[u], region[j]),
                            Boundary {
                                u: u as i32,
                                v,
                                weight,
                                cost,
                            },
                        );
                    }
                }
            }
            map
        })
        .reduce(Boundaries::new, |mut a, mut b| {
            if a.len() < b.len() {
                std::mem::swap(&mut a, &mut b);
            }
            for (pair, edge) in b {
                keep_cheapest(&mut a, pair, edge);
            }
            a
        })
}

fn append_chain(path: &mut Vec<i32>, mut node: i32, search: &Scratch) {
    while node >= 0 {
        path.push(node);
        node = search.parent(node as usize);
    }
}

/// Ordered links from one group on the original directed graph.
pub(crate) fn group_distances_from(
    g: Csr,
    groups: &[&[i32]],
    a: usize,
    targets: &[i32],
    cutoff: f32,
    paths: bool,
    search: &mut Scratch,
) -> Vec<Link> {
    let sources = groups[a];
    search.run(g, sources, targets, cutoff, paths);
    let mut links = Vec::new();
    for (b, members) in groups.iter().enumerate() {
        if a == b {
            continue;
        }
        // Every target was settled or the search ran to exhaustion within the cutoff.
        let (cost, target) = members
            .iter()
            .map(|&node| (search.cost(node as usize), node))
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .unwrap();
        if !cost.is_finite() {
            continue;
        }
        let mut path = Vec::new();
        if paths {
            let shared = (cost == 0.0)
                .then(|| {
                    members
                        .iter()
                        .copied()
                        .filter(|node| sources.contains(node))
                        .min()
                })
                .flatten();
            if let Some(node) = shared {
                path.push(node);
            } else {
                append_chain(&mut path, target, search);
                path.reverse();
            }
        }
        links.push(Link {
            a: a as i32,
            b: b as i32,
            cost: f64::from(cost),
            path,
        });
    }
    search.reset(targets);
    links
}

/// Node positions and offsets must have been validated by the caller.
pub(crate) fn steiner_tree(g: Csr, nodes: &[i32], offsets: &[i64]) -> Result<Forest, &'static str> {
    let mut forest = Forest::default();
    let mut groups = Groups::new(offsets.len() - 1);
    let mut terminal = vec![-1; g.n()];
    let mut sources = Vec::new();
    for (group, range) in offsets.windows(2).enumerate() {
        for &node in &nodes[range[0] as usize..range[1] as usize] {
            let first = &mut terminal[node as usize];
            if *first < 0 {
                *first = group as i32;
                sources.push(node);
            } else if groups.join(*first as usize, group) {
                forest.links.push(Link {
                    a: *first,
                    b: group as i32,
                    cost: 0.0,
                    path: vec![node],
                });
            }
        }
    }
    if forest.links.len() + 1 >= groups.parent.len() {
        forest.components = groups.labels();
        return Ok(forest);
    }

    let (indptr, indices, data) = undirected(g)?;
    let symmetric = Csr {
        indptr: &indptr,
        indices: &indices,
        data: &data,
    };
    let mut search = Scratch::new(g.n());
    // A terminal may be tied with another terminal across zero-weight arcs. Keep each terminal
    // as its own root so that even a group reached entirely at zero cost has a Voronoi region.
    search.run_rooted_forest(symmetric, &sources);
    let region: Vec<_> = (0..g.n())
        .map(|i| match search.root(i) {
            -1 => usize::MAX,
            root => groups.find(terminal[root as usize] as usize),
        })
        .collect();
    let mut candidates: Vec<_> = boundaries(symmetric, &search, &region)
        .into_iter()
        .collect();
    candidates.sort_unstable_by(|(_, a), (_, b)| a.key().partial_cmp(&b.key()).unwrap());
    let bridges: Vec<_> = candidates
        .into_iter()
        .filter_map(|((a, b), edge)| groups.join(a, b).then_some(edge))
        .collect();
    forest.components = groups.labels();

    // Each region is a forest of predecessor trees rooted at terminals of the same contracted
    // group. After contraction these trees still form a tree (they meet only at the root).
    // Kruskal adds one bridge per link, so their expanded paths form a forest too. Every used
    // predecessor branch leads to a terminal and every bridge end continues to a terminal unless
    // it already is one. There is no cycle or nonterminal leaf to remove.
    let expanded: Vec<_> = bridges
        .par_iter()
        .map(|edge| {
            let mut path = Vec::new();
            append_chain(&mut path, edge.u, &search);
            path.reverse();
            append_chain(&mut path, edge.v, &search);
            let mut a = terminal[path[0] as usize];
            let mut b = terminal[*path.last().unwrap() as usize];
            if a > b {
                std::mem::swap(&mut a, &mut b);
                path.reverse();
            }
            Link {
                a,
                b,
                cost: edge.cost,
                path,
            }
        })
        .collect();
    forest.links.extend(expanded);

    let mut used = HashSet::new();
    for bridge in bridges {
        forest.arcs.push((bridge.u, bridge.v, bridge.weight));
        for mut node in [bridge.u, bridge.v] {
            // A visited predecessor edge implies the rest of this chain was already included.
            while search.parent(node as usize) >= 0 && used.insert(node) {
                let parent = search.parent(node as usize);
                let (cols, weights) = symmetric.row(node as usize);
                let w = weights[cols.binary_search(&parent).unwrap()];
                let (u, v) = ordered(node, parent);
                forest.arcs.push((u, v, w));
                node = parent;
            }
        }
    }
    Ok(forest)
}

#[cfg(test)]
mod tests {
    use super::*;

    type Arc = (i32, i32, f32);

    fn add_arcs(sets: &mut Groups, arcs: &[Arc], allowed: usize) -> f64 {
        arcs.iter()
            .filter(|&&(u, v, _)| allowed & (1 << u) != 0 && allowed & (1 << v) != 0)
            .filter(|&&(u, v, _)| sets.join(u as usize, v as usize))
            .map(|&(_, _, w)| f64::from(w))
            .sum()
    }

    fn check_case(n: usize, arcs: &mut [Arc], nodes: &[i32], offsets: &[i64]) {
        let rows: Vec<_> = arcs.iter().map(|arc| i64::from(arc.0)).collect();
        let cols: Vec<_> = arcs.iter().map(|arc| i64::from(arc.1)).collect();
        let weights: Vec<_> = arcs.iter().map(|arc| arc.2).collect();
        let (indptr, indices, data) = csr::build(n, &rows, &cols, &weights, Reduce::Min);
        let graph = Csr {
            indptr: &indptr,
            indices: &indices,
            data: &data,
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let four = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let result = one.install(|| steiner_tree(graph, nodes, offsets)).unwrap();
        assert_eq!(
            result,
            four.install(|| steiner_tree(graph, nodes, offsets))
                .unwrap()
        );

        let members: Vec<_> = offsets
            .windows(2)
            .map(|w| &nodes[w[0] as usize..w[1] as usize])
            .collect();
        let anchors: Vec<_> = members.iter().map(|group| group[0] as usize).collect();
        let contracted = || {
            let mut sets = Groups::new(n);
            for group in &members {
                for &node in *group {
                    sets.join(group[0] as usize, node as usize);
                }
            }
            sets
        };
        let partition =
            |mut sets: Groups| anchors.iter().map(|&u| sets.find(u)).collect::<Vec<_>>();
        let same_partition = |a: &[usize], b: &[usize]| {
            (0..a.len()).all(|i| (0..i).all(|j| (a[i] == a[j]) == (b[i] == b[j])))
        };

        // Brute force over vertex subsets, keeping all terminals. For each subset, compute
        // an exact minimum spanning forest of the induced graph with terminal groups contracted.
        arcs.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
        let mut reachable = contracted();
        add_arcs(&mut reachable, arcs, (1 << n) - 1);
        let expected_partition = partition(reachable);
        let terminals = nodes.iter().fold(0, |mask, &node| mask | (1 << node));
        let optimum = (0usize..1 << n)
            .filter(|mask| mask & terminals == terminals)
            .filter_map(|mask| {
                let mut sets = contracted();
                let cost = add_arcs(&mut sets, arcs, mask);
                same_partition(&partition(sets), &expected_partition).then_some(cost)
            })
            .fold(f64::INFINITY, f64::min);

        let mut tree = contracted();
        let mut degrees = vec![0; n];
        let mut distinct = HashMap::new();
        for &(u, v, w) in &result.arcs {
            assert!(tree.join(u as usize, v as usize), "cycle after contraction");
            degrees[u as usize] += 1;
            degrees[v as usize] += 1;
            assert!(distinct.insert(ordered(u, v), w).is_none());
            assert_eq!(
                arcs.iter()
                    .find(|arc| ordered(arc.0, arc.1) == ordered(u, v))
                    .unwrap()
                    .2,
                w
            );
        }
        assert!(same_partition(&expected_partition, &partition(tree)));
        let components: Vec<_> = result.components.iter().map(|&id| id as usize).collect();
        assert!(same_partition(&expected_partition, &components));
        for (node, degree) in degrees.into_iter().enumerate() {
            assert!(
                degree != 1 || terminals & (1 << node) != 0,
                "nonterminal leaf"
            );
        }
        let mut covered = HashSet::new();
        for link in result.links {
            assert!(members[link.a as usize].contains(&link.path[0]));
            assert!(members[link.b as usize].contains(link.path.last().unwrap()));
            let cost: f64 = link
                .path
                .windows(2)
                .map(|w| {
                    let pair = ordered(w[0], w[1]);
                    covered.insert(pair);
                    f64::from(distinct[&pair])
                })
                .sum();
            assert_eq!(link.cost, cost);
        }
        assert_eq!(covered.len(), distinct.len());
        let cost: f64 = distinct.values().map(|&w| f64::from(w)).sum();
        assert!(
            optimum <= cost && cost <= 2.0 * optimum,
            "{optimum} <= {cost} <= 2 * {optimum}"
        );
    }

    #[test]
    fn small_graphs_match_exact_bounds() {
        let mut state = 5729u32;
        let mut draw = |limit| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 16) % limit
        };
        for directed in [false, true] {
            for _ in 0..64 {
                let n = (4 + draw(7)) as i32;
                let mut arcs = Vec::new();
                for u in 0..n {
                    for v in u + 1..n {
                        if draw(3) == 0 {
                            let w = draw(9) as f32;
                            arcs.push((u, v, w));
                            if !directed {
                                arcs.push((v, u, w));
                            }
                        }
                        if directed && draw(4) == 0 {
                            arcs.push((v, u, draw(9) as f32));
                        }
                    }
                }
                let nodes = [0, draw(n as u32) as i32, 1, 2, 3, draw(n as u32) as i32];
                check_case(n as usize, &mut arcs, &nodes, &[0, 2, 3, 4, 6]);
            }
        }
    }

    #[test]
    fn zero_cost_sources_keep_their_groups() {
        check_case(
            4,
            &mut [(1, 0, 0.0), (1, 2, 0.0), (3, 2, 1.0)],
            &[0, 1, 2, 3],
            &[0, 1, 2, 3, 4],
        );
    }
}
