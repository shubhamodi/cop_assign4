#pragma once
/// @file dag.h
/// @brief DAG node types for lazy execution plans.

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "dataframelib/expression.h"

namespace dataframelib {

/// Every kind of operation that can appear in a lazy execution plan.
enum class DagNodeType {
    ScanCSV,       ///< Read CSV from disk.
    ScanParquet,   ///< Read Parquet from disk.
    FromColumns,   ///< Build from in-memory columns.
    Select,        ///< Project a subset of columns.
    Filter,        ///< Apply a predicate.
    WithColumn,    ///< Add / replace a computed column.
    GroupBy,       ///< Marks the beginning of a grouped operation.
    Aggregate,     ///< Aggregate grouped data.
    Join,          ///< Join two plans.
    Sort,          ///< Sort by columns.
    Head,          ///< Limit to first N rows.
    SinkCSV,       ///< Write result to CSV.
    SinkParquet    ///< Write result to Parquet.
};

/// A single node in the computation DAG.
struct DagNode {
    int id = 0;                             ///< Unique node identifier.
    DagNodeType type;

    // ── Payload (varies by node type) ───────────────────────────────────
    std::string path;                       ///< For Scan / Sink.
    std::vector<std::string> columns;       ///< For Select, GroupBy, Sort, Join-on.
    Expr predicate;                         ///< For Filter.
    std::string col_name;                   ///< For WithColumn (output name).
    Expr col_expr;                          ///< For WithColumn (expression).
    std::string join_how;                   ///< For Join ("inner", "left", …).
    std::vector<std::pair<std::string, Expr>> agg_map;  ///< For Aggregate.
    bool ascending = true;                  ///< For Sort.
    int limit = 0;                          ///< For Head.

    /// In-memory table for FromColumns.
    std::shared_ptr<arrow::Table> source_table;

    /// Input edges – the plans that feed data into this node.
    std::vector<std::shared_ptr<DagNode>> inputs;

    /// Human-readable label for Graphviz rendering.
    std::string label() const;

    /// Deep-clone this node (and its children recursively).
    std::shared_ptr<DagNode> clone() const;
};

/// Render the DAG rooted at @p root to a PNG file via Graphviz.
void render_dag_to_png(const std::shared_ptr<DagNode>& root,
                       const std::string& output_path);

/// Global monotonic ID counter for DAG nodes.
int next_dag_id();

}  // namespace dataframelib
