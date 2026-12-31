//! Minimal deterministic VTK legacy ASCII writer for cell-centered scalar fields.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

/// Write cell centers as vertex cells with a cell-centered scalar field.
pub fn write_cell_scalar_vtk(
    path: impl AsRef<Path>,
    centers: &[[f64; 3]],
    field_name: &str,
    values: &[f64],
) -> io::Result<()> {
    if centers.len() != values.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "VTK length mismatch: {} centers vs {} values",
                centers.len(),
                values.len()
            ),
        ));
    }
    let path = path.as_ref();
    ensure_parent(path)?;
    let mut writer = BufWriter::new(File::create(path)?);
    let n = centers.len();
    writeln!(writer, "# vtk DataFile Version 3.0")?;
    writeln!(writer, "zoxide-laplace")?;
    writeln!(writer, "ASCII")?;
    writeln!(writer, "DATASET UNSTRUCTURED_GRID")?;
    writeln!(writer, "POINTS {n} double")?;
    for center in centers {
        let x = center[0];
        let y = center[1];
        let z = center[2];
        writeln!(writer, "{x:.17e} {y:.17e} {z:.17e}")?;
    }
    writeln!(writer, "CELLS {n} {}", 2 * n)?;
    for index in 0..n {
        writeln!(writer, "1 {index}")?;
    }
    writeln!(writer, "CELL_TYPES {n}")?;
    for _ in 0..n {
        writeln!(writer, "1")?;
    }
    writeln!(writer, "CELL_DATA {n}")?;
    writeln!(writer, "SCALARS {field_name} double 1")?;
    writeln!(writer, "LOOKUP_TABLE default")?;
    for value in values {
        writeln!(writer, "{value:.17e}")?;
    }
    writer.flush()
}

fn ensure_parent(path: &Path) -> io::Result<()> {
    match path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        Some(parent) => fs::create_dir_all(parent),
        None => Ok(()),
    }
}
