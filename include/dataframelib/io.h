#pragma once
/// @file io.h
/// @brief Free-function I/O interface: read_csv, scan_parquet, from_columns, etc.

#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <arrow/api.h>

namespace dataframelib {

class EagerDataFrame;
class LazyDataFrame;

// ── Eager I/O ───────────────────────────────────────────────────────────────

/// Load a CSV file into an EagerDataFrame (immediate read).
EagerDataFrame read_csv(const std::string& path);

/// Load a Parquet file into an EagerDataFrame (immediate read).
EagerDataFrame read_parquet(const std::string& path);

/// Build an EagerDataFrame from a map of column name → Arrow Array.
EagerDataFrame from_columns(
    const std::map<std::string, std::shared_ptr<arrow::Array>>& columns);

// ── Lazy I/O ────────────────────────────────────────────────────────────────

/// Create a LazyDataFrame that will read CSV on collect().
LazyDataFrame scan_csv(const std::string& path);

/// Create a LazyDataFrame that will read Parquet on collect().
LazyDataFrame scan_parquet(const std::string& path);

}  // namespace dataframelib
