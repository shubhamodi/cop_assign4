#pragma once
/// @file lazy_dataframe.h
/// @brief LazyDataFrame – deferred execution via a computation DAG.

#include <memory>
#include <string>
#include <vector>

#include "dataframelib/dag.h"
#include "dataframelib/expression.h"
#include "dataframelib/grouped_dataframe.h"

namespace dataframelib {

class EagerDataFrame;  // forward

/// Lazy DataFrame: builds a DAG of operations without executing them.
/// Execution is triggered only by collect(), sink_csv(), or sink_parquet().
class LazyDataFrame {
public:
    /// Construct from a DAG root node.
    explicit LazyDataFrame(std::shared_ptr<DagNode> plan);

    // ── DataFrame Operations (append to DAG, no execution) ──────────────

    /// Select columns by name.
    LazyDataFrame select(const std::vector<std::string>& columns) const;

    /// Filter rows by a boolean predicate expression.
    LazyDataFrame filter(const Expr& predicate) const;

    /// Add or replace a column computed from an expression.
    LazyDataFrame with_column(const std::string& name, const Expr& expr) const;

    /// Group by one or more key columns.
    GroupedLazyDataFrame group_by(const std::vector<std::string>& keys) const;

    /// Sort by columns.
    LazyDataFrame sort(const std::vector<std::string>& columns,
                       bool ascending = true) const;

    /// Limit to first @p n rows.
    LazyDataFrame head(int n) const;

    /// Join with another LazyDataFrame.
    LazyDataFrame join(const LazyDataFrame& other,
                       const std::vector<std::string>& on,
                       const std::string& how) const;

    // ── Execution triggers ──────────────────────────────────────────────

    /// Optimise and execute the plan, returning an EagerDataFrame.
    EagerDataFrame collect() const;

    /// Optimise, execute, and write to CSV (without materialising fully).
    void sink_csv(const std::string& path) const;

    /// Optimise, execute, and write to Parquet.
    void sink_parquet(const std::string& path) const;

    // ── DAG introspection ───────────────────────────────────────────────

    /// Render the (optimised) computation DAG to a PNG file.
    void explain(const std::string& path) const;

    /// Access the raw plan root.
    std::shared_ptr<DagNode> plan() const { return plan_; }

private:
    std::shared_ptr<DagNode> plan_;  ///< Root of the computation DAG.
};

}  // namespace dataframelib
