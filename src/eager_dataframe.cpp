/// @file eager_dataframe.cpp
/// @brief EagerDataFrame implementation – immediate execution on Arrow Tables.

#include "dataframelib/eager_dataframe.h"
#include "dataframelib/utils.h"

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>

#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace dataframelib {
git init
// ── Constructor ─────────────────────────────────────────────────────────────

EagerDataFrame::EagerDataFrame(std::shared_ptr<arrow::Table> table)
    : table_(std::move(table)) {
  if (!table_) {
    throw std::runtime_error("EagerDataFrame: null table");
  }
}

// ── select ──────────────────────────────────────────────────────────────────

EagerDataFrame
EagerDataFrame::select(const std::vector<std::string> &columns) const {

  std::vector<std::shared_ptr<arrow::Field>> fields;
  std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;

  for (const auto &name : columns) {
    auto col = table_->GetColumnByName(name);
    if (!col) {
      throw std::runtime_error("select: column not found: " + name);
    }
    fields.push_back(arrow::field(name, col->type()));
    arrays.push_back(col);
  }

  auto schema = arrow::schema(fields);
  auto result = arrow::Table::Make(schema, arrays);
  return EagerDataFrame(result);
}

// ── filter ──────────────────────────────────────────────────────────────────

EagerDataFrame EagerDataFrame::filter(const Expr &predicate) const {
  auto mask = evaluate_expr(predicate, table_);

  auto datum = call_compute_datum("filter", {table_, mask});
  if (!datum.is_table()) {
    throw std::runtime_error("filter: expected table result");
  }
  return EagerDataFrame(datum.table());
}

// ── with_column ─────────────────────────────────────────────────────────────

EagerDataFrame EagerDataFrame::with_column(const std::string &name,
                                           const Expr &expr) const {
  auto arr = evaluate_expr(expr, table_);

  // Check if the column already exists → replace.
  int idx = table_->schema()->GetFieldIndex(name);
  std::shared_ptr<arrow::Table> result;

  if (idx >= 0) {
    auto field = arrow::field(name, arr->type());
    auto status = table_->SetColumn(idx, field, arr);
    DFL_CHECK_STATUS(status.status());
    result = status.ValueUnsafe();
  } else {
    auto field = arrow::field(name, arr->type());
    auto status = table_->AddColumn(table_->num_columns(), field, arr);
    DFL_CHECK_STATUS(status.status());
    result = status.ValueUnsafe();
  }
  return EagerDataFrame(result);
}

// ── group_by ────────────────────────────────────────────────────────────────

GroupedEagerDataFrame
EagerDataFrame::group_by(const std::vector<std::string> &keys) const {
  return GroupedEagerDataFrame(table_, keys);
}

// ── sort ────────────────────────────────────────────────────────────────────

EagerDataFrame EagerDataFrame::sort(const std::vector<std::string> &columns,
                                    bool ascending) const {
  arrow::compute::SortOptions opts;
  auto order = ascending ? arrow::compute::SortOrder::Ascending
                         : arrow::compute::SortOrder::Descending;

  for (const auto &col : columns) {
    opts.sort_keys.emplace_back(col, order);
  }

  // Get sorted indices.
  auto indices_datum = call_compute_datum("sort_indices", {table_}, &opts);

  // Reorder the table using take.
  auto result = call_compute_datum("take", {table_, indices_datum});
  if (!result.is_table()) {
    throw std::runtime_error("sort: expected table result from take");
  }
  return EagerDataFrame(result.table());
}

// ── head ────────────────────────────────────────────────────────────────────

EagerDataFrame EagerDataFrame::head(int n) const {
  int64_t rows = std::min(static_cast<int64_t>(n), table_->num_rows());
  return EagerDataFrame(table_->Slice(0, rows));
}

// ── join ────────────────────────────────────────────────────────────────────

EagerDataFrame EagerDataFrame::join(const EagerDataFrame &other,
                                    const std::vector<std::string> &on,
                                    const std::string &how) const {
  // Manual hash-join implementation for portability.
  // Supports: inner, left, right, outer.
  //
  // Strategy:
  //   1. Build a hash map from the RIGHT table: key → list of row indices.
  //   2. Walk the LEFT table row by row, probing the hash map.
  //   3. Emit matched/unmatched rows according to join type.

  auto left_table = table_;
  auto right_table = other.table();

  // Validate that join keys exist in both tables.
  for (const auto &key : on) {
    if (!left_table->GetColumnByName(key)) {
      throw std::runtime_error("join: key column '" + key +
                               "' not found in left table");
    }
    if (!right_table->GetColumnByName(key)) {
      throw std::runtime_error("join: key column '" + key +
                               "' not found in right table");
    }
  }

  // ── Helper: extract a key string for a row ──────────────────────────
  auto row_key = [&](const std::shared_ptr<arrow::Table> &tbl,
                     int64_t row) -> std::string {
    std::string k;
    for (const auto &col_name : on) {
      auto col = tbl->GetColumnByName(col_name);
      // Flatten chunks to find the right chunk/offset.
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

  // ── Build hash map on right table ───────────────────────────────────
  std::unordered_map<std::string, std::vector<int64_t>> right_map;
  for (int64_t r = 0; r < right_table->num_rows(); ++r) {
    right_map[row_key(right_table, r)].push_back(r);
  }

  // ── Collect matching row pairs ──────────────────────────────────────
  std::vector<int64_t> left_indices, right_indices;
  std::unordered_set<std::string> matched_right_keys;

  bool is_inner = (how == "inner");
  bool is_left = (how == "left");
  bool is_right = (how == "right");
  bool is_outer = (how == "outer");

  for (int64_t l = 0; l < left_table->num_rows(); ++l) {
    auto key = row_key(left_table, l);
    auto it = right_map.find(key);
    if (it != right_map.end()) {
      matched_right_keys.insert(key);
      for (int64_t r : it->second) {
        left_indices.push_back(l);
        right_indices.push_back(r);
      }
    } else if (is_left || is_outer) {
      left_indices.push_back(l);
      right_indices.push_back(-1); // null for right side
    }
  }

  // For right / outer joins, add unmatched right rows.
  if (is_right || is_outer) {
    for (int64_t r = 0; r < right_table->num_rows(); ++r) {
      auto key = row_key(right_table, r);
      if (matched_right_keys.find(key) == matched_right_keys.end()) {
        left_indices.push_back(-1); // null for left side
        right_indices.push_back(r);
      }
    }
  }

  // ── Build result table ──────────────────────────────────────────────
  // Determine output schema: all left columns + right columns not in 'on'.
  std::unordered_set<std::string> on_set(on.begin(), on.end());

  std::vector<std::shared_ptr<arrow::Field>> out_fields;
  std::vector<std::shared_ptr<arrow::Array>> out_arrays;

  int64_t out_rows = static_cast<int64_t>(left_indices.size());

  // Helper: take rows from a chunked array by index list, with null for -1.
  auto take_rows = [&](const std::shared_ptr<arrow::ChunkedArray> &col,
                       const std::vector<int64_t> &indices)
      -> std::shared_ptr<arrow::Array> {
    // Build an index array; -1 → null.
    arrow::Int64Builder idx_builder;
    DFL_CHECK_STATUS(idx_builder.Reserve(out_rows));
    for (int64_t i : indices) {
      if (i < 0) {
        idx_builder.UnsafeAppendNull();
      } else {
        idx_builder.UnsafeAppend(i);
      }
    }
    std::shared_ptr<arrow::Array> idx_arr;
    DFL_CHECK_STATUS(idx_builder.Finish(&idx_arr));

    // Combine chunks into a single array for take().
    auto combined_result = arrow::Concatenate(col->chunks());
    DFL_CHECK_STATUS(combined_result.status());
    auto combined = combined_result.ValueUnsafe();

    auto taken = call_compute_datum("take", {combined, idx_arr});
    return taken.make_array();
  };

  // Left-side columns.
  for (int i = 0; i < left_table->num_columns(); ++i) {
    auto field = left_table->schema()->field(i);
    out_fields.push_back(field);
    out_arrays.push_back(take_rows(left_table->column(i), left_indices));
  }

  // Right-side columns (skip join keys to avoid duplication).
  for (int i = 0; i < right_table->num_columns(); ++i) {
    auto field = right_table->schema()->field(i);
    if (on_set.count(field->name()))
      continue;
    // Rename if collision with left table.
    std::string name = field->name();
    if (left_table->schema()->GetFieldIndex(name) >= 0) {
      name += "_right";
    }
    out_fields.push_back(arrow::field(name, field->type()));
    out_arrays.push_back(take_rows(right_table->column(i), right_indices));
  }

  auto schema = arrow::schema(out_fields);
  auto result = arrow::Table::Make(schema, out_arrays);
  return EagerDataFrame(result);
}

// ── write_csv ───────────────────────────────────────────────────────────────

void EagerDataFrame::write_csv(const std::string &path) const {
  auto output_result = arrow::io::FileOutputStream::Open(path);
  DFL_CHECK_STATUS(output_result.status());
  auto output = output_result.ValueUnsafe();

  auto write_options = arrow::csv::WriteOptions::Defaults();
  write_options.include_header = true;

  auto batch_reader = arrow::TableBatchReader(*table_);
  std::shared_ptr<arrow::RecordBatch> batch;

  // Write header + all batches.
  auto writer_result =
      arrow::csv::MakeCSVWriter(output, table_->schema(), write_options);
  DFL_CHECK_STATUS(writer_result.status());
  auto writer = writer_result.ValueUnsafe();

  while (true) {
    DFL_CHECK_STATUS(batch_reader.ReadNext(&batch));
    if (!batch)
      break;
    DFL_CHECK_STATUS(writer->WriteRecordBatch(*batch));
  }
  DFL_CHECK_STATUS(writer->Close());
  DFL_CHECK_STATUS(output->Close());
}

// ── write_parquet ───────────────────────────────────────────────────────────

void EagerDataFrame::write_parquet(const std::string &path) const {
  auto output_result = arrow::io::FileOutputStream::Open(path);
  DFL_CHECK_STATUS(output_result.status());
  auto output = output_result.ValueUnsafe();

  DFL_CHECK_STATUS(parquet::arrow::WriteTable(
      *table_, arrow::default_memory_pool(), output, /*chunk_size=*/65536));
}

// ── print ───────────────────────────────────────────────────────────────────

void EagerDataFrame::print(int max_rows) const {
  auto sliced = table_->Slice(0, max_rows);
  std::cout << sliced->ToString() << std::endl;
}

} // namespace dataframelib