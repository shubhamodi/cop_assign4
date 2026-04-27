#pragma once
/// @file utils.h
/// @brief Arrow helper utilities – type promotion, casting, error macros.

#include <arrow/api.h>
#include <arrow/compute/api.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace dataframelib {

// ── Error-handling helpers ──────────────────────────────────────────────────

/// Macro that evaluates an arrow::Result, assigns on success, throws on failure.
#define DFL_ASSIGN_OR_THROW(var, expr)                                        \
    auto _res_##var = (expr);                                                 \
    if (!_res_##var.ok()) {                                                   \
        throw std::runtime_error(std::string("Arrow error: ") +              \
                                 _res_##var.status().ToString());             \
    }                                                                         \
    var = std::move(_res_##var).ValueUnsafe()

/// Macro that checks an arrow::Status and throws on failure.
#define DFL_CHECK_STATUS(status)                                              \
    do {                                                                      \
        auto _s = (status);                                                   \
        if (!_s.ok()) {                                                       \
            throw std::runtime_error(std::string("Arrow error: ") +          \
                                     _s.ToString());                          \
        }                                                                     \
    } while (false)

// ── Type utilities ──────────────────────────────────────────────────────────

/// Returns true if the Arrow type is a numeric type (int or float).
bool is_numeric(const std::shared_ptr<arrow::DataType>& dt);

/// Returns true if the Arrow type is a string type.
bool is_string(const std::shared_ptr<arrow::DataType>& dt);

/// Returns true if the Arrow type is a boolean type.
bool is_boolean(const std::shared_ptr<arrow::DataType>& dt);

/// Returns true if the Arrow type is an integer type.
bool is_integer(const std::shared_ptr<arrow::DataType>& dt);

/// Returns true if the Arrow type is a floating-point type.
bool is_floating(const std::shared_ptr<arrow::DataType>& dt);

/// Resolve type promotion: int + float → float; same types stay.
/// Throws on incompatible types (e.g. string + int).
std::shared_ptr<arrow::DataType> promote_types(
    const std::shared_ptr<arrow::DataType>& lhs,
    const std::shared_ptr<arrow::DataType>& rhs);

/// Cast a ChunkedArray to a target type using Arrow compute.
std::shared_ptr<arrow::ChunkedArray> cast_chunked_array(
    const std::shared_ptr<arrow::ChunkedArray>& arr,
    const std::shared_ptr<arrow::DataType>& target);

/// Build a ChunkedArray of `length` elements filled with the given scalar.
std::shared_ptr<arrow::ChunkedArray> broadcast_scalar(
    const std::shared_ptr<arrow::Scalar>& scalar, int64_t length);

/// Invoke an Arrow compute function and return the result as a ChunkedArray.
std::shared_ptr<arrow::ChunkedArray> call_compute(
    const std::string& func_name,
    const std::vector<arrow::Datum>& args,
    const arrow::compute::FunctionOptions* options = nullptr);

/// Invoke an Arrow compute function and return a Datum.
arrow::Datum call_compute_datum(
    const std::string& func_name,
    const std::vector<arrow::Datum>& args,
    const arrow::compute::FunctionOptions* options = nullptr);

}  // namespace dataframelib
