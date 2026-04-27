/// @file io.cpp
/// @brief I/O free-function implementations – read/write CSV & Parquet.

#include "dataframelib/io.h"
#include "dataframelib/eager_dataframe.h"
#include "dataframelib/lazy_dataframe.h"
#include "dataframelib/dag.h"
#include "dataframelib/utils.h"

#include <arrow/api.h>
#include <arrow/csv/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>

#include <stdexcept>

namespace dataframelib {

// ═════════════════════════════════════════════════════════════════════════════
// Eager I/O
// ═════════════════════════════════════════════════════════════════════════════

EagerDataFrame read_csv(const std::string& path) {
    auto input_result = arrow::io::ReadableFile::Open(path);
    DFL_CHECK_STATUS(input_result.status());
    auto input = input_result.ValueUnsafe();

    auto read_options  = arrow::csv::ReadOptions::Defaults();
    auto parse_options = arrow::csv::ParseOptions::Defaults();
    auto convert_options = arrow::csv::ConvertOptions::Defaults();

    auto reader_result = arrow::csv::TableReader::Make(
        arrow::io::default_io_context(), input,
        read_options, parse_options, convert_options);
    DFL_CHECK_STATUS(reader_result.status());

    auto table_result = reader_result.ValueUnsafe()->Read();
    DFL_CHECK_STATUS(table_result.status());

    return EagerDataFrame(table_result.ValueUnsafe());
}

EagerDataFrame read_parquet(const std::string& path) {
    auto input_result = arrow::io::ReadableFile::Open(path);
    DFL_CHECK_STATUS(input_result.status());
    auto input = input_result.ValueUnsafe();

    std::unique_ptr<parquet::arrow::FileReader> reader;
    DFL_CHECK_STATUS(
        parquet::arrow::OpenFile(input, arrow::default_memory_pool(), &reader));

    std::shared_ptr<arrow::Table> table;
    DFL_CHECK_STATUS(reader->ReadTable(&table));

    return EagerDataFrame(table);
}

EagerDataFrame from_columns(
    const std::map<std::string, std::shared_ptr<arrow::Array>>& columns) {

    if (columns.empty()) {
        throw std::runtime_error("from_columns: empty column map");
    }

    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;

    for (const auto& [name, arr] : columns) {
        fields.push_back(arrow::field(name, arr->type()));
        arrays.push_back(std::make_shared<arrow::ChunkedArray>(
            std::vector<std::shared_ptr<arrow::Array>>{arr}));
    }

    auto schema = arrow::schema(fields);
    auto table  = arrow::Table::Make(schema, arrays);
    return EagerDataFrame(table);
}

// ═════════════════════════════════════════════════════════════════════════════
// Lazy I/O
// ═════════════════════════════════════════════════════════════════════════════

LazyDataFrame scan_csv(const std::string& path) {
    auto node = std::make_shared<DagNode>();
    node->id   = next_dag_id();
    node->type = DagNodeType::ScanCSV;
    node->path = path;
    return LazyDataFrame(node);
}

LazyDataFrame scan_parquet(const std::string& path) {
    auto node = std::make_shared<DagNode>();
    node->id   = next_dag_id();
    node->type = DagNodeType::ScanParquet;
    node->path = path;
    return LazyDataFrame(node);
}

}  // namespace dataframelib
