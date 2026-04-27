#pragma once
/// @file grouped_dataframe.h
/// @brief Grouped DataFrame types (eager and lazy) for group_by → aggregate.

#include <arrow/api.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dataframelib/expression.h"

namespace dataframelib {

// Forward declarations.
class EagerDataFrame;
class LazyDataFrame;
struct DagNode;

// ═════════════════════════════════════════════════════════════════════════════
// GroupedEagerDataFrame
// ═════════════════════════════════════════════════════════════════════════════

/// Result of EagerDataFrame::group_by().  Only aggregate() is valid next.
class GroupedEagerDataFrame {
public:
    GroupedEagerDataFrame(std::shared_ptr<arrow::Table> table,
                         std::vector<std::string> keys);

    /// Aggregate the groups.
    /// @param agg_map  Pairs of (output_name, aggregation Expr).
    ///                 E.g. {{"avg_sal", col("salary").mean()}}
    EagerDataFrame aggregate(
        const std::vector<std::pair<std::string, Expr>>& agg_map) const;

    /// Convenience overload: map of column → agg-function-name (string).
    /// E.g. {{"salary", "sum"}, {"age", "mean"}}
    EagerDataFrame aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_map) const;

private:
    std::shared_ptr<arrow::Table> table_;
    std::vector<std::string> keys_;
};

// ═════════════════════════════════════════════════════════════════════════════
// GroupedLazyDataFrame
// ═════════════════════════════════════════════════════════════════════════════

/// Result of LazyDataFrame::group_by().  Only aggregate() is valid next.
class GroupedLazyDataFrame {
public:
    GroupedLazyDataFrame(std::shared_ptr<DagNode> plan,
                         std::vector<std::string> keys);

    /// Aggregate the groups (appends Aggregate node to the plan).
    LazyDataFrame aggregate(
        const std::vector<std::pair<std::string, Expr>>& agg_map) const;

    /// Convenience overload: map of column → agg-function-name (string).
    LazyDataFrame aggregate(
        const std::vector<std::pair<std::string, std::string>>& agg_map) const;

private:
    std::shared_ptr<DagNode> plan_;
    std::vector<std::string> keys_;
};

}  // namespace dataframelib
