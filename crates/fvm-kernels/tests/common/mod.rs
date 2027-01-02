#![allow(dead_code)]

use std::ops::Range;

pub type InternalKernel =
    fn(Range<usize>, &[usize], &[usize], &[f64], &[usize], &[usize], &[usize], &mut [f64]);
pub type BoundaryKernel =
    fn(Range<usize>, &[usize], &[f64], &[f64], &[usize], &mut [f64], &mut [f64]);
pub type NeumannKernel = fn(Range<usize>, &[usize], &[f64], &[usize], &mut [f64]);
