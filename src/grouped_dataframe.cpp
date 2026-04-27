/// @file grouped_dataframe.cpp
/// @brief GroupedEagerDataFrame and GroupedLazyDataFrame implementation.

#include "dataframelib/grouped_dataframe.h"
#include "dataframelib/eager_dataframe.h"
#include "dataframelib/lazy_dataframe.h"
#include "dataframelib/dag.h"
#include "dataframelib/utils.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>

#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace dataframelib {

// ═════════════════════════════════════════════════════════════════════════════
// GroupedEagerDataFrame
// ═════════════════════════════════════════════════════════════════════════════

GroupedEagerDataFrame::GroupedEagerDataFrame(
    std::shared_ptr<arrow::Table> table, std::vector<std::string> keys)
    : table_(std::move(table)), keys_(std::move(keys)) {}

// ── Helper: string-based aggregate name → Expr ──────────────────────────────

static Expr agg_name_to_expr(const std::string& col_name,
                              const std::string& func) {
    auto c = col(col_name);
    if (func == "sum")   return c.sum();
    if (func == "mean")  return c.mean();
    if (func == "count") return c.count();
    if (func == "min")   return c.min();
    if (func == "max")   return c.max();
    throw std::runtime_error("Unknown aggregation function: " + func);
}

// ── aggregate (Expr-based) ──────────────────────────────────────────────────

EagerDataFrame GroupedEagerDataFrame::aggregate(
    const std::vector<std::pair<std::string, Expr>>& agg_map) const {

    // Strategy:
    //  1. Build a composite key string per row.
    //  2. Group rows by key.
    //  3. For each group, evaluate each aggregation expression.
    //  4. Assemble output table.

    // Build composite key for each row.
    auto row_key = [&](int64_t row) -> std::string {
        std::string k;
        for (const auto& key_col : keys_) {
            auto col = table_->GetColumnByName(key_col);
            int64_t offset = row;
            for (int c = 0; c < col->num_chunks(); ++c) {
                auto chunk = col->chunk(c);
                if (offset < chunk->length()) {
                    auto scalar_result = chunk->GetScalar(offset);
                    if (scalar_result.ok()) {
                        k += scalar_result.ValueUnsafe()->ToString();
                    } else {
                        k += "__null__";
                    }
                    break;
                }
                offset -= chunk->length();
            }
            k += "|";
        }
        return k;
    };

    // Group: key_string → list of row indices.
    std::unordered_map<std::string, std::vector<int64_t>> groups;
    std::vector<std::string> group_order;  // preserve insertion order

    for (int64_t r = 0; r < table_->num_rows(); ++r) {
        auto key = row_key(r);
        if (groups.find(key) == groups.end()) {
            group_order.push_back(key);
        }
        groups[key].push_back(r);
    }

    int64_t num_groups = static_cast<int64_t>(group_order.size());

    // ── Build key columns for output ────────────────────────────────────
    std::vector<std::shared_ptr<arrow::Field>> out_fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> out_columns;

    for (const auto& key_col : keys_) {
        auto src_col = table_->GetColumnByName(key_col);
        auto src_type = src_col->type();
        out_fields.push_back(arrow::field(key_col, src_type));

        // Extract first row of each group for key value.
        arrow::Int64Builder idx_builder;
        DFL_CHECK_STATUS(idx_builder.Reserve(num_groups));
        for (const auto& gk : group_order) {
            idx_builder.UnsafeAppend(groups[gk][0]);
        }
        std::shared_ptr<arrow::Array> idx_arr;
        DFL_CHECK_STATUS(idx_builder.Finish(&idx_arr));

        // Combine chunks and take.
        auto combined_result = arrow::Concatenate(src_col->chunks());
        DFL_CHECK_STATUS(combined_result.status());
        auto combined = combined_result.ValueUnsafe();

        auto taken = call_compute_datum("take", {combined, idx_arr});
        auto arr = taken.make_array();
        out_columns.push_back(
            std::make_shared<arrow::ChunkedArray>(
                std::vector<std::shared_ptr<arrow::Array>>{arr}));
    }

    // ── Evaluate each aggregation per group ─────────────────────────────
    for (const auto& [out_name, agg_expr] : agg_map) {
        // For each group, build a sub-table and evaluate the aggregation.
        std::vector<std::shared_ptr<arrow::Scalar>> scalars;

        for (const auto& gk : group_order) {
            const auto& row_indices = groups[gk];

            // Build index array for this group.
            arrow::Int64Builder idx_builder;
            DFL_CHECK_STATUS(idx_builder.Reserve(
                static_cast<int64_t>(row_indices.size())));
            for (int64_t ri : row_indices) {
                idx_builder.UnsafeAppend(ri);
            }
            std::shared_ptr<arrow::Array> idx_arr;
            DFL_CHECK_STATUS(idx_builder.Finish(&idx_arr));

            // Take rows from the full table.
            auto sub_datum = call_compute_datum("take", {table_, idx_arr});
            auto sub_table = sub_datum.table();

            // Evaluate the aggregation expression on the sub-table.
            auto result = evaluate_expr(agg_expr, sub_table);

            // The result should be a single scalar.
            if (result->length() == 1) {
                auto combined_result = arrow::Concatenate(result->chunks());
                DFL_CHECK_STATUS(combined_result.status());
                auto combined = combined_result.ValueUnsafe();
                auto scalar_result = combined->GetScalar(0);
                DFL_CHECK_STATUS(scalar_result.status());
                scalars.push_back(scalar_result.ValueUnsafe());
            } else {
                throw std::runtime_error(
                    "aggregate: expression did not produce a scalar");
            }
        }

        // Build the output column from scalars.
        if (scalars.empty()) continue;

        // Determine output type from the first non-null scalar.
        auto out_type = scalars[0]->type;
        auto arr_result = arrow::MakeArrayFromScalar(*scalars[0], 1);
        DFL_CHECK_STATUS(arr_result.status());

        // Build the full array.
        std::unique_ptr<arrow::ArrayBuilder> builder;
        DFL_CHECK_STATUS(
            arrow::MakeBuilder(arrow::default_memory_pool(), out_type, &builder));

        for (const auto& s : scalars) {
            DFL_CHECK_STATUS(builder->AppendScalar(*s));
        }

        std::shared_ptr<arrow::Array> out_arr;
        DFL_CHECK_STATUS(builder->Finish(&out_arr));

        out_fields.push_back(arrow::field(out_name, out_type));
        out_columns.push_back(
            std::make_shared<arrow::ChunkedArray>(
                std::vector<std::shared_ptr<arrow::Array>>{out_arr}));
    }

    auto schema = arrow::schema(out_fields);
    auto result_table = arrow::Table::Make(schema, out_columns);
    return EagerDataFrame(result_table);
}

// ── aggregate (string-based convenience) ────────────────────────────────────

EagerDataFrame GroupedEagerDataFrame::aggregate(
    const std::vector<std::pair<std::string, std::string>>& agg_map) const {

    std::vector<std::pair<std::string, Expr>> expr_map;
    for (const auto& [col_name, func_name] : agg_map) {
        expr_map.emplace_back(col_name, agg_name_to_expr(col_name, func_name));
    }
    return aggregate(expr_map);
}

// ═════════════════════════════════════════════════════════════════════════════
// GroupedLazyDataFrame
// ═════════════════════════════════════════════════════════════════════════════

GroupedLazyDataFrame::GroupedLazyDataFrame(
    std::shared_ptr<DagNode> plan, std::vector<std::string> keys)
    : plan_(std::move(plan)), keys_(std::move(keys)) {}

LazyDataFrame GroupedLazyDataFrame::aggregate(
    const std::vector<std::pair<std::string, Expr>>& agg_map) const {

    // Append GroupBy + Aggregate nodes.
    auto gb_node = std::make_shared<DagNode>();
    gb_node->id = next_dag_id();
    gb_node->type = DagNodeType::GroupBy;
    gb_node->columns = keys_;
    gb_node->inputs = {plan_};

    auto agg_node = std::make_shared<DagNode>();
    agg_node->id = next_dag_id();
    agg_node->type = DagNodeType::Aggregate;
    agg_node->columns = keys_;
    agg_node->agg_map = agg_map;
    agg_node->inputs = {gb_node};

    return LazyDataFrame(agg_node);
}

LazyDataFrame GroupedLazyDataFrame::aggregate(
    const std::vector<std::pair<std::string, std::string>>& agg_map) const {

    std::vector<std::pair<std::string, Expr>> expr_map;
    for (const auto& [col_name, func_name] : agg_map) {
        expr_map.emplace_back(col_name, agg_name_to_expr(col_name, func_name));
    }
    return aggregate(expr_map);
}

}  // namespace dataframelib
