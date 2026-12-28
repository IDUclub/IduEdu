//! Loading of given trips: every row names its origin, destination and number of trips.
//!
//! The rows are grouped by origin; a group runs one search, ends it once every destination of the group is settled,
//! and carries the trips back along the search tree. Trips along a timetable are in `passengers.rs`.
//! Sums of the parallel searches are kept as integers (a fixed fraction of all trips), so they do not depend on
//! the order in which the threads add them.

use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;

use crate::analysis::{new_ranks, Forest, StaticForest};
use crate::csr::Csr;
use crate::dijkstra::Scratch;

/// Rows of trips grouped by origin: group `g` starts at `origins[g]` and owns the rows
/// `offsets[g]..offsets[g + 1]`.
#[derive(Clone, Copy)]
pub struct Trips<'a> {
    pub origins: &'a [i32],
    pub offsets: &'a [i64],
    pub destinations: &'a [i32],
    pub flows: &'a [f64],
}

impl Trips<'_> {
    fn rows(&self, group: usize) -> std::ops::Range<usize> {
        self.offsets[group] as usize..self.offsets[group + 1] as usize
    }
}

/// Sums shared by all threads. No sum may exceed the total they are created for.
struct Sums {
    cells: Vec<AtomicU64>,
    scale: f64,
}

impl Sums {
    fn new(len: usize, total: f64) -> Sums {
        let unit = (1u64 << 60) as f64;
        Sums {
            cells: (0..len).map(|_| AtomicU64::new(0)).collect(),
            scale: if total > 0.0 { unit / total } else { 1.0 },
        }
    }

    #[inline]
    fn add(&self, cell: usize, value: f64) {
        self.cells[cell].fetch_add((value * self.scale).round() as u64, Ordering::Relaxed);
    }

    fn values(self) -> Vec<f64> {
        let scale = self.scale;
        self.cells
            .into_iter()
            .map(|c| c.into_inner() as f64 / scale)
            .collect()
    }
}

/// Trips of every arc, `columns` values each, and the cost of every row (infinite: not reached).
///
/// Row `r` adds its trips to the column `row_columns[r]`: rows that differ only in time share a search.
pub fn load(
    g: Csr,
    trips: Trips,
    row_columns: &[u32],
    columns: usize,
    cutoff: f32,
) -> (Vec<f64>, Vec<f32>) {
    let n = g.n();
    let sums = Sums::new(g.indices.len() * columns, trips.flows.iter().sum());
    let costs: Vec<Vec<f32>> = (0..trips.origins.len())
        .into_par_iter()
        .map_init(
            || (Scratch::new(n), new_ranks(n), Vec::new()),
            |(sc, rank, branch), group| {
                let rows = trips.rows(group);
                let mut f = StaticForest {
                    g,
                    rev: None,
                    sc,
                    rank,
                    tree: true,
                };
                f.grow(
                    &trips.origins[group..=group],
                    &trips.destinations[rows.clone()],
                    cutoff,
                );
                branch.clear();
                branch.resize(f.len() * columns, 0.0f64);
                let costs = rows
                    .map(|r| match f.entry(trips.destinations[r] as usize) {
                        Some(e) => {
                            branch[e * columns + row_columns[r] as usize] += trips.flows[r];
                            f.cost(e)
                        }
                        None => f32::INFINITY,
                    })
                    .collect();
                for e in (0..f.len()).rev() {
                    let Some(parent) = f.parent(e) else {
                        continue;
                    };
                    let (before, here) = branch.split_at_mut(e * columns);
                    if here[..columns].iter().all(|&x| x == 0.0) {
                        continue;
                    }
                    let arc = f.arc(e);
                    for c in 0..columns {
                        if here[c] > 0.0 {
                            before[parent * columns + c] += here[c];
                            sums.add(arc * columns + c, here[c]);
                        }
                    }
                }
                f.clear();
                costs
            },
        )
        .collect();
    (sums.values(), costs.concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_share_a_search_and_keep_their_columns() {
        // 0 -> 1 -> 2, and 0 -> 3 out of reach within the cutoff.
        let g = Csr {
            indptr: &[0, 2, 3, 3, 3],
            indices: &[1, 3, 2],
            data: &[1.0, 9.0, 2.0],
        };
        let trips = Trips {
            origins: &[0, 1],
            offsets: &[0, 4, 5],
            destinations: &[2, 1, 3, 0, 2],
            flows: &[10.0, 5.0, 7.0, 3.0, 1.0],
        };
        let (arcs, costs) = load(g, trips, &[0, 1, 0, 0, 1], 2, 5.0);
        let expected = [10.0, 5.0, 0.0, 0.0, 10.0, 1.0];
        assert!(arcs.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-9));
        assert_eq!(costs, [3.0, 1.0, f32::INFINITY, 0.0, 2.0]);
    }
}
