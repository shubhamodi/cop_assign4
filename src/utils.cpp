t /// @file utils.cpp
/// @brief Implementation of Arrow helper utilities.

#include "dataframelib/utils.h"
#include <arrow/compute/cast.h>
#include <sstream>

    namespace dataframelib {

  // ── Type classification
  // ─────────────────────────────────────────────────────

  bool is_integer(const std::shared_ptr<arrow::DataType> &dt) {
    return dt->id() == arrow::Type::INT32 || dt->id() == arrow::Type::INT64;
  }

  bool is_floating(const std::shared_ptr<arrow::DataType> &dt) {
    return dt->id() == arrow::Type::FLOAT || dt->id() == arrow::Type::DOUBLE;
  }

  bool is_numeric(const std::shared_ptr<arrow::DataType> &dt) {
    return is_integer(dt) || is_floating(dt);
  }

  bool is_string(const std::shared_ptr<arrow::DataType> &dt) {
    return dt->id() == arrow::Type::STRING ||
           dt->id() == arrow::Type::LARGE_STRING;
  }

  bool is_boolean(const std::shared_ptr<arrow::DataType> &dt) {
    return dt->id() == arrow::Type::BOOL;
  }

  // ── Type promotion
  // ──────────────────────────────────────────────────────────

  std::shared_ptr<arrow::DataType> promote_types(
      const std::shared_ptr<arrow::DataType> &lhs,
      const std::shared_ptr<arrow::DataType> &rhs) {

    // Same type → no promotion needed.
    if (lhs->Equals(rhs))
      return lhs;

    // Both numeric → widen as needed.
    if (is_numeric(lhs) && is_numeric(rhs)) {
      // If either side is floating-point, promote to double.
      if (is_floating(lhs) || is_floating(rhs)) {
        return arrow::float64();
      }
      // Both integer – promote to int64.
      return arrow::int64();
    }

    // Both string → keep string.
    if (is_string(lhs) && is_string(rhs))
      return arrow::utf8();

    // Both boolean → keep boolean.
    if (is_boolean(lhs) && is_boolean(rhs))
      return arrow::boolean();

    throw std::runtime_error("Incompatible types for operation: " +
                             lhs->ToString() + " vs " + rhs->ToString());
  }

  // ── Casting
  // ─────────────────────────────────────────────────────────────────

  std::shared_ptr<arrow::ChunkedArray> cast_chunked_array(
      const std::shared_ptr<arrow::ChunkedArray> &arr,
      const std::shared_ptr<arrow::DataType> &target) {

    if (arr->type()->Equals(target))
      return arr;

    arrow::compute::CastOptions opts;
    opts.to_type = target;
    auto result = arrow::compute::CallFunction("cast", {arr}, &opts);
    if (!result.ok()) {
      throw std::runtime_error("Cast failed: " + result.status().ToString());
    }
    return result->chunked_array();
  }

  // ── Scalar broadcast
  // ────────────────────────────────────────────────────────

  std::shared_ptr<arrow::ChunkedArray> broadcast_scalar(
      const std::shared_ptr<arrow::Scalar> &scalar, int64_t length) {

    auto result = arrow::MakeArrayFromScalar(*scalar, length);
    if (!result.ok()) {
      throw std::runtime_error("broadcast_scalar failed: " +
                               result.status().ToString());
    }
    auto arr = result.ValueUnsafe();
    return std::make_shared<arrow::ChunkedArray>(
        std::vector<std::shared_ptr<arrow::Array>>{arr});
  }

  // ── Compute wrappers
  // ────────────────────────────────────────────────────────

  std::shared_ptr<arrow::ChunkedArray> call_compute(
      const std::string &func_name, const std::vector<arrow::Datum> &args,
      const arrow::compute::FunctionOptions *options) {

    auto result = arrow::compute::CallFunction(func_name, args, options);
    if (!result.ok()) {
      throw std::runtime_error("Compute function '" + func_name +
                               "' failed: " + result.status().ToString());
    }
    arrow::Datum datum = result.ValueUnsafe();
    if (datum.is_chunked_array()) {
      return datum.chunked_array();
    }
    if (datum.is_array()) {
      return std::make_shared<arrow::ChunkedArray>(
          std::vector<std::shared_ptr<arrow::Array>>{datum.make_array()});
    }
    throw std::runtime_error("Compute function '" + func_name +
                             "' did not return array data");
  }

  arrow::Datum call_compute_datum(
      const std::string &func_name, const std::vector<arrow::Datum> &args,
      const arrow::compute::FunctionOptions *options) {

    auto result = arrow::compute::CallFunction(func_name, args, options);
    if (!result.ok()) {
      throw std::runtime_error("Compute function '" + func_name +
                               "' failed: " + result.status().ToString());
    }
    return result.ValueUnsafe();
  }

} // namespace dataframelib
