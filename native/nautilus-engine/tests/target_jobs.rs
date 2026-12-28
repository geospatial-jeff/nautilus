//! What the planner decides for the three target jobs, compared with texts that a person has checked. `season.txt` and
//! `zarr.txt` were made from the plans that were written by hand before there was a planner.

mod common;

use common::{Files, decisions, document, measurements, plan, small_season, weather};

#[test]
fn the_season() {
    let mut files = Files::default();
    let (document, constants) = small_season(&mut files);
    let found = plan(&document, &constants, &files, 12).unwrap();
    assert_eq!(decisions(&found), include_str!("plans/season.txt"));
}

#[test]
fn the_mean_per_latitude() {
    let mut files = Files::default();
    weather(&mut files, [3, 4, 8], 1);
    let found = plan(&document("zarr"), &[], &files, 12).unwrap();
    assert_eq!(decisions(&found), include_str!("plans/zarr.txt"));
}

#[test]
fn the_totals_per_key() {
    let mut files = Files::default();
    measurements(&mut files);
    let found = plan(&document("parquet"), &[], &files, 12).unwrap();
    assert_eq!(decisions(&found), include_str!("plans/parquet.txt"));
}
