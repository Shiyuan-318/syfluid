//! CSV output writer for SyFluid probe and monitor point data.
//!
//! Provides a simple CSV writer that writes headers on creation and then
//! accepts row data as `&[f64]`. This is intended for time-series data
//! extracted at probe/monitor locations during the simulation.
//!
//! # Example
//!
//! ```ignore
//! use syfluid::io::csv::CsvWriter;
//! use std::path::Path;
//!
//! let mut writer = CsvWriter::create(
//!     Path::new("monitor.csv"),
//!     vec!["time".into(), "pressure".into(), "velocity_x".into()],
//! )?;
//! writer.write_row(&[0.0, 101325.0, 1.5])?;
//! writer.write_row(&[0.1, 101320.0, 1.48])?;
//! ```
//!
//! # Author
//! Shiyuan

use std::io::Write;
use std::path::Path;
use thiserror::Error;

/// Errors that can occur during CSV writing.
#[derive(Error, Debug)]
pub enum CsvError {
    /// An I/O error occurred while creating or writing the file.
    #[error("I/O error writing CSV: {0}")]
    Io(#[from] std::io::Error),

    /// The number of values in a row does not match the number of headers.
    #[error("column count mismatch: expected {expected} columns, got {actual}")]
    ColumnMismatch {
        /// Expected number of columns (from the header).
        expected: usize,
        /// Actual number of values provided.
        actual: usize,
    },
}

/// A writer for time-series CSV data.
///
/// On creation, the header row is immediately written to the file.
/// Subsequent calls to [`CsvWriter::write_row`] append data rows.
pub struct CsvWriter {
    /// The underlying file handle.
    file: std::fs::File,
    /// Column headers (stored for validation of row widths).
    headers: Vec<String>,
}

impl CsvWriter {
    /// Create a new CSV file and write the header row.
    ///
    /// The file is created (or truncated if it exists) and the header
    /// names are written as the first line, separated by commas.
    ///
    /// # Arguments
    ///
    /// * `path` - Output file path.
    /// * `headers` - Column header names.
    ///
    /// # Errors
    ///
    /// Returns [`CsvError::Io`] if the file cannot be created or written.
    pub fn create(path: &Path, headers: Vec<String>) -> Result<Self, CsvError> {
        let mut file = std::fs::File::create(path)?;

        // Write header line
        let header_line = headers.join(",");
        writeln!(file, "{}", header_line)?;
        file.flush()?;

        Ok(CsvWriter { file, headers })
    }

    /// Append a data row to the CSV file.
    ///
    /// Each value is formatted using its [`std::fmt::Display`] implementation
    /// (i.e. standard `f64` formatting). Values are separated by commas.
    ///
    /// # Arguments
    ///
    /// * `values` - Slice of floating-point values for this row.
    ///
    /// # Errors
    ///
    /// Returns [`CsvError::ColumnMismatch`] if the number of values does
    /// not match the number of headers, or [`CsvError::Io`] if the write
    /// fails.
    pub fn write_row(&mut self, values: &[f64]) -> Result<(), CsvError> {
        if values.len() != self.headers.len() {
            return Err(CsvError::ColumnMismatch {
                expected: self.headers.len(),
                actual: values.len(),
            });
        }

        let row: String = values
            .iter()
            .map(|v| format!("{}", v))
            .collect::<Vec<_>>()
            .join(",");
        writeln!(self.file, "{}", row)?;
        self.file.flush()?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn create_and_write_rows() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let csv_path = dir.path().join("monitor.csv");

        let headers = vec![
            "time".to_string(),
            "pressure".to_string(),
            "velocity_x".to_string(),
        ];

        let mut writer = CsvWriter::create(&csv_path, headers).expect("create should succeed");
        writer
            .write_row(&[0.0, 101325.0, 1.5])
            .expect("write_row should succeed");
        writer
            .write_row(&[0.1, 101320.0, 1.48])
            .expect("write_row should succeed");

        let content = std::fs::read_to_string(&csv_path).expect("read CSV");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 3); // header + 2 data rows
        assert_eq!(lines[0], "time,pressure,velocity_x");
        assert_eq!(lines[1], "0,101325,1.5");
        assert_eq!(lines[2], "0.1,101320,1.48");
    }

    #[test]
    fn reject_wrong_column_count() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let csv_path = dir.path().join("bad.csv");

        let headers = vec!["a".to_string(), "b".to_string()];
        let mut writer = CsvWriter::create(&csv_path, headers).expect("create should succeed");

        let result = writer.write_row(&[1.0, 2.0, 3.0]);
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(matches!(err, CsvError::ColumnMismatch { expected: 2, actual: 3 }));
        assert!(err.to_string().contains("expected 2"));
        assert!(err.to_string().contains("got 3"));
    }

    #[test]
    fn empty_headers_and_rows() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let csv_path = dir.path().join("empty.csv");

        let headers: Vec<String> = vec![];
        let mut writer = CsvWriter::create(&csv_path, headers).expect("create should succeed");
        writer
            .write_row(&[])
            .expect("empty row should succeed with empty headers");

        let content = std::fs::read_to_string(&csv_path).expect("read CSV");
        // Header line is just a newline, then empty row is a newline
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "");
        assert_eq!(lines[1], "");
    }

    #[test]
    fn single_column() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let csv_path = dir.path().join("single.csv");

        let headers = vec!["temperature".to_string()];
        let mut writer = CsvWriter::create(&csv_path, headers).expect("create should succeed");
        writer
            .write_row(&[300.0])
            .expect("write_row should succeed");

        let content = std::fs::read_to_string(&csv_path).expect("read CSV");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines[0], "temperature");
        assert_eq!(lines[1], "300");
    }

    #[test]
    fn create_overwrites_existing() {
        let dir = tempfile::tempdir().expect("tempdir creation");
        let csv_path = dir.path().join("overwrite.csv");

        // Write initial content
        let headers = vec!["x".to_string()];
        let mut writer = CsvWriter::create(&csv_path, headers).expect("create should succeed");
        writer.write_row(&[1.0]).expect("write_row should succeed");

        // Overwrite with new content
        let headers2 = vec!["y".to_string()];
        let mut writer2 = CsvWriter::create(&csv_path, headers2).expect("create should succeed");
        writer2.write_row(&[2.0]).expect("write_row should succeed");

        let content = std::fs::read_to_string(&csv_path).expect("read CSV");
        let lines: Vec<&str> = content.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "y");
        assert_eq!(lines[1], "2");
    }
}
