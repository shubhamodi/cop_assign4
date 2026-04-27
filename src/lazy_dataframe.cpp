gi/// @file lazy_dataframe.cpp
/// @brief LazyDataFrame – builds DAG, optimises, and executes on collect().

#include "dataframelib/lazy_dataframe.h"
#include "dataframelib/eager_dataframe.h"
#include "dataframelib/optimizer.h"
#include "dataframelib/io.h"
#include "dataframelib/utils.h"

#include <queue>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace dataframelib {

// ── Constructor ─────────────────────────────────────────────────────────────

LazyDataFrame::LazyDataFrame(std::shared_ptr<DagNode> plan)
    : plan_(std::move(plan)) {}

// ── DAG-building operations (no execution) ──────────────────────────────────

LazyDataFrame LazyDataFrame::select(
    const std::vector<std::string>& columns) const {
    auto node = std::make_shared<DagNode>();
    node->id = next_dag_id();
    node->type = DagNodeType::Select;
    node->columns = columns;
    node->inputs = {plan_};
    return LazyDataFrame(node);
}

LazyDataFrame LazyDataFrame::filter(const Expr& predicate) const {
    auto node = std::make_shared<DagNode>();
    node->id = next_dag_id();
    node->type = DagNodeType::Filter;
    node->predicate = predicate;
    node->inputs = {plan_};
    return LazyDataFrame(node);
}

LazyDataFrame LazyDataFrame::with_column(const std::string& name,
                                          const Expr& expr) const {
    auto node = std::make_shared<DagNode>();
    node->id = next_dag_id();
    node->type = DagNodeType::WithColumn;
    node->col_name = name;
    node->col_expr = expr;
    node->inputs = {plan_};
    return LazyDataFrame(node);
}

GroupedLazyDataFrame LazyDataFrame::group_by(
    const std::vector<std::string>& keys) const {
    return GroupedLazyDataFrame(plan_, keys);
}

LazyDataFrame LazyDataFrame::sort(const std::vector<std::string>& columns,
                                   bool ascending) const {
    auto node = std::make_shared<DagNode>();
    node->id = next_dag_id();
    node->type = DagNodeType::Sort;
    node->columns = columns;
    node->ascending = ascending;
    node->inputs = {plan_};
    return LazyDataFrame(node);
}

LazyDataFrame LazyDataFrame::head(int n) const {
    auto node = std::make_shared<DagNode>();
    node->id = next_dag_id();
    node->type = DagNodeType::Head;
    node->limit = n;
    node->inputs = {plan_};
    return LazyDataFrame(node);
}

LazyDataFrame LazyDataFrame::join(const LazyDataFrame& other,
                                   const std::vector<std::string>& on,
                                   const std::string& how) const {
    auto node = std::make_shared<DagNode>();
    node->id = next_dag_id();
    node->type = DagNodeType::Join;
    node->columns = on;
    node->join_how = how;
    node->inputs = {plan_, other.plan_};
    return LazyDataFrame(node);
}

// ═════════════════════════════════════════════════════════════════════════════
// DAG Execution Engine
// ═════════════════════════════════════════════════════════════════════════════

/// Execute a single DAG node given its materialised inputs.
static std::shared_ptr<arrow::Table> execute_node(
    const std::shared_ptr<DagNode>& node,
    const std::unordered_map<int, std::shared_ptr<arrow::Table>>& results) {

    // Helper to get input table.
    auto input_table = [&](int idx) -> std::shared_ptr<arrow::Table> {
        auto it = results.find(node->inputs[idx]->id);
        if (it == results.end()) {
            throw std::runtime_error("execute_node: missing input");
        }
        return it->second;
    };

    switch (node->type) {

    // ── Scan / Source nodes ──────────────────────────────────────────────
    case DagNodeType::ScanCSV: {
        auto df = read_csv(node->path);
        return df.table();
    }
    case DagNodeType::ScanParquet: {
        auto df = read_parquet(node->path);
        return df.table();
    }
    case DagNodeType::FromColumns: {
        return node->source_table;
    }

    // ── Select ──────────────────────────────────────────────────────────
    case DagNodeType::Select: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        return df.select(node->columns).table();
    }

    // ── Filter ──────────────────────────────────────────────────────────
    case DagNodeType::Filter: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        return df.filter(node->predicate).table();
    }

    // ── WithColumn ──────────────────────────────────────────────────────
    case DagNodeType::WithColumn: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        return df.with_column(node->col_name, node->col_expr).table();
    }

    // ── Sort ────────────────────────────────────────────────────────────
    case DagNodeType::Sort: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        return df.sort(node->columns, node->ascending).table();
    }

    // ── Head ────────────────────────────────────────────────────────────
    case DagNodeType::Head: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        return df.head(node->limit).table();
    }

    // ── Join ────────────────────────────────────────────────────────────
    case DagNodeType::Join: {
        auto left  = input_table(0);
        auto right = input_table(1);
        EagerDataFrame ldf(left);
        EagerDataFrame rdf(right);
        return ldf.join(rdf, node->columns, node->join_how).table();
    }

    // ── GroupBy (pass-through – Aggregate follows) ──────────────────────
    case DagNodeType::GroupBy: {
        return input_table(0);
    }

    // ── Aggregate ───────────────────────────────────────────────────────
    case DagNodeType::Aggregate: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        auto grouped = df.group_by(node->columns);
        return grouped.aggregate(node->agg_map).table();
    }

    // ── Sink nodes ──────────────────────────────────────────────────────
    case DagNodeType::SinkCSV: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        df.write_csv(node->path);
        return tbl;
    }
    case DagNodeType::SinkParquet: {
        auto tbl = input_table(0);
        EagerDataFrame df(tbl);
        df.write_parquet(node->path);
        return tbl;
    }

    default:
        throw std::runtime_error("execute_node: unknown node type");
    }
}

/// Topological sort of the DAG (Kahn's algorithm).
static std::vector<std::shared_ptr<DagNode>> topo_sort(
    const std::shared_ptr<DagNode>& root) {

    std::vector<std::shared_ptr<DagNode>> all_nodes;
    std::unordered_set<int> visited;
    std::unordered_map<int, std::shared_ptr<DagNode>> node_map;

    // BFS to collect all nodes.
    std::queue<std::shared_ptr<DagNode>> q;
    q.push(root);
    while (!q.empty()) {
        auto n = q.front(); q.pop();
        if (visited.count(n->id)) continue;
        visited.insert(n->id);
        all_nodes.push_back(n);
        node_map[n->id] = n;
        for (const auto& inp : n->inputs) {
            q.push(inp);
        }
    }

    // Compute in-degrees (where "in" means used-by edges going upward).
    // For execution: we want to process leaves first.
    // In our DAG, inputs point downward (child → parent).
    // We want topological order: inputs before their dependents.
    std::unordered_map<int, int> in_degree;
    for (const auto& n : all_nodes) {
        if (in_degree.find(n->id) == in_degree.end()) {
            in_degree[n->id] = 0;
        }
        // Each node depends on its inputs.
        in_degree[n->id] = static_cast<int>(n->inputs.size());
    }

    // Build reverse adjacency: for each node, which nodes depend on it?
    std::unordered_map<int, std::vector<int>> dependents;
    for (const auto& n : all_nodes) {
        for (const auto& inp : n->inputs) {
            dependents[inp->id].push_back(n->id);
        }
    }

    // Kahn's.
    std::queue<int> ready;
    for (const auto& [id, deg] : in_degree) {
        if (deg == 0) ready.push(id);
    }

    std::vector<std::shared_ptr<DagNode>> order;
    while (!ready.empty()) {
        int cur = ready.front(); ready.pop();
        order.push_back(node_map[cur]);
        for (int dep : dependents[cur]) {
            in_degree[dep]--;
            if (in_degree[dep] == 0) {
                ready.push(dep);
            }
        }
    }

    return order;
}

// ── collect() ───────────────────────────────────────────────────────────────

EagerDataFrame LazyDataFrame::collect() const {
    // Optimise the plan.
    auto optimised = QueryOptimizer::optimize(plan_);

    // Topological sort.
    auto order = topo_sort(optimised);

    // Execute bottom-up.
    std::unordered_map<int, std::shared_ptr<arrow::Table>> results;
    for (const auto& node : order) {
        results[node->id] = execute_node(node, results);
    }

    return EagerDataFrame(results[optimised->id]);
}

// ── sink_csv / sink_parquet ─────────────────────────────────────────────────

void LazyDataFrame::sink_csv(const std::string& path) const {
    auto result = collect();
    result.write_csv(path);
}

void LazyDataFrame::sink_parquet(const std::string& path) const {
    auto result = collect();
    result.write_parquet(path);
}

// ── explain ─────────────────────────────────────────────────────────────────

void LazyDataFrame::explain(const std::string& path) const {
    auto optimised = QueryOptimizer::optimize(plan_);
    render_dag_to_png(optimised, path);
}

}  // namespace dataframelib
