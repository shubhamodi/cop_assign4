#pragma once
/// @file eager_dataframe.h
/// @brief EagerDataFrame – immediate-execution DataFrame backed by Arrow Table.

#include <arrow/api.h>
#include <memory>
#include <string>
#include <vector>

#include "dataframelib/expression.h"
#include "dataframelib/grouped_dataframe.h"

namespace dataframelib {

/// Eager DataFrame: every operation executes immediately and returns a new
/// materialised DataFrame.  The underlying storage is an arrow::Table.
class EagerDataFrame {
public:
    /// Construct from an existing Arrow Table.
    explicit EagerDataFrame(std::shared_ptr<arrow::Table> table);

    // ── DataFrame Operations ────────────────────────────────────────────

    /// Select a subset of columns by name.
    EagerDataFrame select(const std::vector<std::string>& columns) const;

    /// Filter rows using a boolean predicate expression.
    EagerDataFrame filter(const Expr& predicate) const;

    /// Add or replace a column computed from an expression.
    EagerDataFrame with_column(const std::string& name, const Expr& expr) const;

    /// Group by one or more key columns (returns a GroupedEagerDataFrame).
    GroupedEagerDataFrame group_by(const std::vector<std::string>& keys) const;

    /// Sort the DataFrame by the given columns.
    /// @param ascending  If true, sort ascending; otherwise descending.
    EagerDataFrame sort(const std::vector<std::string>& columns,
                        bool ascending = true) const;

    /// Return the first @p n rows.
    EagerDataFrame head(int n) const;

    /// Join with another EagerDataFrame.
    /// @param how  One of "inner", "left", "right", "outer".
    EagerDataFrame join(const EagerDataFrame& other,
                        const std::vector<std::string>& on,
                        const std::string& how) const;

    // ── I/O ─────────────────────────────────────────────────────────────

    /// Write the DataFrame to a CSV file.
    void write_csv(const std::string& path) const;

    /// Write the DataFrame to a Parquet file.
    void write_parquet(const std::string& path) const;

    // ── Accessors ───────────────────────────────────────────────────────

    /// Access the underlying Arrow Table.
    std::shared_ptr<arrow::Table> table() const { return table_; }

    int64_t num_rows() const { return table_->num_rows(); }
    int num_columns() const { return table_->num_columns(); }
    std::vector<std::string> column_names() const { return table_->ColumnNames(); }

    /// Print first few rows to stdout (for debugging).
    void print(int max_rows = 10) const;

private:
    std::shared_ptr<arrow::Table> table_;
};

}  // namespace dataframelib
