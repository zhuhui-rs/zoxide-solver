//! Fixed-pattern Block-CSR matrix storage with BS=1 scalar entries.

use std::collections::BTreeSet;
use std::fmt;

/// Error type for linear algebra storage and kernel wrappers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinAlgError {
    message: String,
}

impl LinAlgError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable diagnostic message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for LinAlgError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for LinAlgError {}

/// Fixed CSR sparsity pattern for scalar BS=1 blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockCsrPattern {
    n_rows: usize,
    row_offsets: Vec<usize>,
    col_indices: Vec<usize>,
}

impl BlockCsrPattern {
    /// Number of matrix rows.
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// Row offsets into the column index array.
    pub fn row_offsets(&self) -> &[usize] {
        &self.row_offsets
    }

    /// Column indices for every stored entry.
    pub fn col_indices(&self) -> &[usize] {
        &self.col_indices
    }

    /// Validate and construct a CSR pattern.
    pub fn new(
        n_rows: usize,
        row_offsets: Vec<usize>,
        col_indices: Vec<usize>,
    ) -> Result<Self, LinAlgError> {
        if row_offsets.len() != n_rows + 1 {
            return Err(LinAlgError::new(format!(
                "row_offsets length {} must equal n_rows + 1 ({})",
                row_offsets.len(),
                n_rows + 1
            )));
        }
        if row_offsets[0] != 0 {
            return Err(LinAlgError::new("row_offsets must start at 0"));
        }
        if row_offsets[n_rows] != col_indices.len() {
            return Err(LinAlgError::new(format!(
                "row_offsets last entry {} must equal col_indices length {}",
                row_offsets[n_rows],
                col_indices.len()
            )));
        }
        for row in 0..n_rows {
            let start = row_offsets[row];
            let end = row_offsets[row + 1];
            if end < start || end > col_indices.len() {
                return Err(LinAlgError::new(
                    "row_offsets must be monotonic non-decreasing within col_indices bounds",
                ));
            }
            let mut previous = None;
            for &column in &col_indices[start..end] {
                if column >= n_rows {
                    return Err(LinAlgError::new(format!(
                        "column index {column} out of range for {n_rows} rows"
                    )));
                }
                if let Some(previous) = previous {
                    if column <= previous {
                        return Err(LinAlgError::new(
                            "columns within each row must be strictly increasing",
                        ));
                    }
                }
                previous = Some(column);
            }
        }
        Ok(Self {
            n_rows,
            row_offsets,
            col_indices,
        })
    }

    /// Build a symmetric sparsity pattern with diagonal entries from undirected edges.
    pub fn from_symmetric_edges(
        n_rows: usize,
        edges: &[(usize, usize)],
    ) -> Result<Self, LinAlgError> {
        let mut columns: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_rows];
        for (row, entries) in columns.iter_mut().enumerate() {
            entries.insert(row);
        }
        for &(a, b) in edges {
            if a >= n_rows || b >= n_rows {
                return Err(LinAlgError::new(format!(
                    "edge ({a}, {b}) out of range for {n_rows} rows"
                )));
            }
            columns[a].insert(b);
            columns[b].insert(a);
        }
        let mut row_offsets = Vec::with_capacity(n_rows + 1);
        let mut col_indices = Vec::new();
        row_offsets.push(0);
        for entries in columns {
            col_indices.extend(entries);
            row_offsets.push(col_indices.len());
        }
        Self::new(n_rows, row_offsets, col_indices)
    }

    /// Number of stored scalar entries.
    pub fn nnz(&self) -> usize {
        self.col_indices.len()
    }

    /// Find the linear storage slot for a present (row, column) entry.
    pub fn slot(&self, row: usize, column: usize) -> Option<usize> {
        let start = *self.row_offsets.get(row)?;
        let end = *self.row_offsets.get(row + 1)?;
        self.col_indices
            .get(start..end)?
            .binary_search(&column)
            .ok()
            .map(|offset| start + offset)
    }
}

/// Block-CSR matrix with BS=1 scalar values stored alongside a fixed pattern.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockCsrMatrix {
    pattern: BlockCsrPattern,
    values: Vec<f64>,
}

impl BlockCsrMatrix {
    /// Fixed sparsity pattern of the matrix.
    pub fn pattern(&self) -> &BlockCsrPattern {
        &self.pattern
    }

    /// Stored scalar values in pattern order.
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// Create a zero-valued matrix with the given fixed pattern.
    pub fn from_pattern(pattern: BlockCsrPattern) -> Self {
        let nnz = pattern.nnz();
        Self {
            pattern,
            values: vec![0.0; nnz],
        }
    }

    /// Create a matrix with explicit values, validating length against the pattern.
    pub fn with_values(pattern: BlockCsrPattern, values: Vec<f64>) -> Result<Self, LinAlgError> {
        if values.len() != pattern.nnz() {
            return Err(LinAlgError::new(format!(
                "matrix values length {} must equal pattern nnz {}",
                values.len(),
                pattern.nnz()
            )));
        }
        Ok(Self { pattern, values })
    }

    /// Reset all stored values to zero while keeping the pattern fixed.
    pub fn zero(&mut self) {
        self.values.fill(0.0);
    }

    /// Read a stored matrix entry if its pattern slot exists.
    pub fn get(&self, row: usize, column: usize) -> Option<f64> {
        let slot = self.pattern.slot(row, column)?;
        self.values.get(slot).copied()
    }

    /// Add a delta to an existing pattern entry.
    pub fn add(&mut self, row: usize, column: usize, delta: f64) -> Result<(), LinAlgError> {
        let Some(slot) = self.pattern.slot(row, column) else {
            return Err(LinAlgError::new(format!(
                "missing matrix slot for ({row}, {column})"
            )));
        };
        self.values[slot] += delta;
        Ok(())
    }

    /// Compute y = A * x using the single-source CSR SpMV kernel.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) -> Result<(), LinAlgError> {
        if x.len() != self.pattern.n_rows || y.len() != self.pattern.n_rows {
            return Err(LinAlgError::new(format!(
                "spmv length mismatch: n_rows={}, x.len()={}, y.len()={}",
                self.pattern.n_rows,
                x.len(),
                y.len()
            )));
        }
        crate::csr_spmv(
            0..self.pattern.n_rows,
            &self.pattern.row_offsets,
            &self.pattern.col_indices,
            &self.values,
            x,
            y,
        );
        Ok(())
    }
}
