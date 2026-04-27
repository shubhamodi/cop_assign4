/// @file expression.cpp
/// @brief Expression tree construction and evaluation against Arrow Tables.

#include "dataframelib/expression.h"
#include "dataframelib/utils.h"
#include <arrow/compute/api.h>
#include <stdexcept>

namespace dataframelib {

// ── Helper: build nodes ─────────────────────────────────────────────────────

Expr Expr::binary(ExprNodeType t, const Expr& l, const Expr& r) {
    auto node = std::make_shared<ExprNode>();
    node->type = t;
    node->children = {l.node_, r.node_};
    return Expr(node);
}

Expr Expr::unary(ExprNodeType t, const Expr& operand) {
    auto node = std::make_shared<ExprNode>();
    node->type = t;
    node->children = {operand.node_};
    return Expr(node);
}

Expr Expr::unary_str(ExprNodeType t, const Expr& operand,
                     const std::string& arg) {
    auto node = std::make_shared<ExprNode>();
    node->type = t;
    node->string_arg = arg;
    node->children = {operand.node_};
    return Expr(node);
}

// ── Arithmetic operators ────────────────────────────────────────────────────

Expr Expr::operator+(const Expr& rhs) const { return binary(ExprNodeType::Add, *this, rhs); }
Expr Expr::operator-(const Expr& rhs) const { return binary(ExprNodeType::Sub, *this, rhs); }
Expr Expr::operator*(const Expr& rhs) const { return binary(ExprNodeType::Mul, *this, rhs); }
Expr Expr::operator/(const Expr& rhs) const { return binary(ExprNodeType::Div, *this, rhs); }
Expr Expr::operator%(const Expr& rhs) const { return binary(ExprNodeType::Mod, *this, rhs); }
Expr Expr::abs() const { return unary(ExprNodeType::Abs, *this); }

// ── Comparison operators ────────────────────────────────────────────────────

Expr Expr::operator==(const Expr& rhs) const { return binary(ExprNodeType::Eq, *this, rhs); }
Expr Expr::operator!=(const Expr& rhs) const { return binary(ExprNodeType::Ne, *this, rhs); }
Expr Expr::operator<(const Expr& rhs)  const { return binary(ExprNodeType::Lt, *this, rhs); }
Expr Expr::operator<=(const Expr& rhs) const { return binary(ExprNodeType::Le, *this, rhs); }
Expr Expr::operator>(const Expr& rhs)  const { return binary(ExprNodeType::Gt, *this, rhs); }
Expr Expr::operator>=(const Expr& rhs) const { return binary(ExprNodeType::Ge, *this, rhs); }

// ── Boolean operators ───────────────────────────────────────────────────────

Expr Expr::operator&(const Expr& rhs) const { return binary(ExprNodeType::And, *this, rhs); }
Expr Expr::operator|(const Expr& rhs) const { return binary(ExprNodeType::Or,  *this, rhs); }
Expr Expr::operator~() const { return unary(ExprNodeType::Not, *this); }

// ── Null checks ─────────────────────────────────────────────────────────────

Expr Expr::is_null()     const { return unary(ExprNodeType::IsNull,    *this); }
Expr Expr::is_not_null() const { return unary(ExprNodeType::IsNotNull, *this); }

// ── String functions ────────────────────────────────────────────────────────

Expr Expr::length()      const { return unary(ExprNodeType::Length, *this); }
Expr Expr::to_lower()    const { return unary(ExprNodeType::ToLower, *this); }
Expr Expr::to_upper()    const { return unary(ExprNodeType::ToUpper, *this); }

Expr Expr::contains(const std::string& s)    const { return unary_str(ExprNodeType::Contains,   *this, s); }
Expr Expr::starts_with(const std::string& s) const { return unary_str(ExprNodeType::StartsWith, *this, s); }
Expr Expr::ends_with(const std::string& s)   const { return unary_str(ExprNodeType::EndsWith,   *this, s); }

// ── Aggregation ─────────────────────────────────────────────────────────────

Expr Expr::sum()   const { return unary(ExprNodeType::Sum,   *this); }
Expr Expr::mean()  const { return unary(ExprNodeType::Mean,  *this); }
Expr Expr::count() const { return unary(ExprNodeType::Count, *this); }
Expr Expr::min()   const { return unary(ExprNodeType::Min,   *this); }
Expr Expr::max()   const { return unary(ExprNodeType::Max,   *this); }

// ── Alias ───────────────────────────────────────────────────────────────────

Expr Expr::alias(const std::string& name) const {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Alias;
    node->name = name;
    node->children = {node_};
    return Expr(node);
}

// ── Free-function constructors ──────────────────────────────────────────────

Expr col(const std::string& name) {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Column;
    node->name = name;
    return Expr(node);
}

Expr lit(int32_t value) {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Literal;
    node->literal_value = arrow::MakeScalar(value);
    return Expr(node);
}

Expr lit(int64_t value) {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Literal;
    node->literal_value = arrow::MakeScalar(value);
    return Expr(node);
}

Expr lit(double value) {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Literal;
    node->literal_value = arrow::MakeScalar(value);
    return Expr(node);
}

Expr lit(float value) {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Literal;
    node->literal_value = arrow::MakeScalar(value);
    return Expr(node);
}

Expr lit(const std::string& value) {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Literal;
    node->literal_value = arrow::MakeScalar(value);
    return Expr(node);
}

Expr lit(const char* value) {
    return lit(std::string(value));
}

Expr lit(bool value) {
    auto node = std::make_shared<ExprNode>();
    node->type = ExprNodeType::Literal;
    node->literal_value = arrow::MakeScalar(value);
    return Expr(node);
}

// ═════════════════════════════════════════════════════════════════════════════
// Evaluation engine
// ═════════════════════════════════════════════════════════════════════════════

/// Recursive evaluator – returns a ChunkedArray (or scalar-broadcast for aggs).
static std::shared_ptr<arrow::ChunkedArray> eval_node(
    const std::shared_ptr<ExprNode>& node,
    const std::shared_ptr<arrow::Table>& table) {

    switch (node->type) {

    // ── Leaf: Column ────────────────────────────────────────────────────
    case ExprNodeType::Column: {
        auto col = table->GetColumnByName(node->name);
        if (!col) {
            throw std::runtime_error("Column not found: " + node->name);
        }
        return col;
    }

    // ── Leaf: Literal ───────────────────────────────────────────────────
    case ExprNodeType::Literal: {
        return broadcast_scalar(node->literal_value, table->num_rows());
    }

    // ── Alias (pass-through) ────────────────────────────────────────────
    case ExprNodeType::Alias: {
        return eval_node(node->children[0], table);
    }

    // ── Arithmetic ──────────────────────────────────────────────────────
    case ExprNodeType::Add:
    case ExprNodeType::Sub:
    case ExprNodeType::Mul:
    case ExprNodeType::Div:
    case ExprNodeType::Mod: {
        auto lhs = eval_node(node->children[0], table);
        auto rhs = eval_node(node->children[1], table);

        // Type promotion.
        auto target = promote_types(lhs->type(), rhs->type());
        lhs = cast_chunked_array(lhs, target);
        rhs = cast_chunked_array(rhs, target);

        static const std::unordered_map<ExprNodeType, std::string> arith_funcs = {
            {ExprNodeType::Add, "add"},
            {ExprNodeType::Sub, "subtract"},
            {ExprNodeType::Mul, "multiply"},
            {ExprNodeType::Div, "divide"},
            {ExprNodeType::Mod, "bit_wise_and"},  // placeholder – see below
        };

        std::string fname;
        if (node->type == ExprNodeType::Mod) {
            // Arrow doesn't have a simple "modulo" – we use the compute
            // function name that matches. Arrow ≥12 has no direct modulo
            // for chunked arrays, so we compute it as a - (a/b)*b.
            auto quotient = call_compute("divide", {lhs, rhs});
            // Floor the quotient to integer.
            auto floored = call_compute("floor", {quotient});
            auto product = call_compute("multiply", {floored, rhs});
            return call_compute("subtract", {lhs, product});
        }

        fname = arith_funcs.at(node->type);
        return call_compute(fname, {lhs, rhs});
    }

    case ExprNodeType::Abs: {
        auto child = eval_node(node->children[0], table);
        return call_compute("abs", {child});
    }

    // ── Comparison ──────────────────────────────────────────────────────
    case ExprNodeType::Eq:
    case ExprNodeType::Ne:
    case ExprNodeType::Lt:
    case ExprNodeType::Le:
    case ExprNodeType::Gt:
    case ExprNodeType::Ge: {
        auto lhs = eval_node(node->children[0], table);
        auto rhs = eval_node(node->children[1], table);

        // Promote if both numeric.
        if (is_numeric(lhs->type()) && is_numeric(rhs->type())) {
            auto target = promote_types(lhs->type(), rhs->type());
            lhs = cast_chunked_array(lhs, target);
            rhs = cast_chunked_array(rhs, target);
        }

        static const std::unordered_map<ExprNodeType, std::string> cmp_funcs = {
            {ExprNodeType::Eq, "equal"},
            {ExprNodeType::Ne, "not_equal"},
            {ExprNodeType::Lt, "less"},
            {ExprNodeType::Le, "less_equal"},
            {ExprNodeType::Gt, "greater"},
            {ExprNodeType::Ge, "greater_equal"},
        };
        return call_compute(cmp_funcs.at(node->type), {lhs, rhs});
    }

    // ── Boolean ─────────────────────────────────────────────────────────
    case ExprNodeType::And: {
        auto lhs = eval_node(node->children[0], table);
        auto rhs = eval_node(node->children[1], table);
        return call_compute("and", {lhs, rhs});
    }
    case ExprNodeType::Or: {
        auto lhs = eval_node(node->children[0], table);
        auto rhs = eval_node(node->children[1], table);
        return call_compute("or", {lhs, rhs});
    }
    case ExprNodeType::Not: {
        auto child = eval_node(node->children[0], table);
        return call_compute("invert", {child});
    }

    // ── Null checks ─────────────────────────────────────────────────────
    case ExprNodeType::IsNull: {
        auto child = eval_node(node->children[0], table);
        return call_compute("is_null", {child});
    }
    case ExprNodeType::IsNotNull: {
        auto child = eval_node(node->children[0], table);
        // is_valid is the inverse of is_null in Arrow.
        return call_compute("is_valid", {child});
    }

    // ── String functions ────────────────────────────────────────────────
    case ExprNodeType::Length: {
        auto child = eval_node(node->children[0], table);
        return call_compute("utf8_length", {child});
    }
    case ExprNodeType::ToLower: {
        auto child = eval_node(node->children[0], table);
        return call_compute("utf8_lower", {child});
    }
    case ExprNodeType::ToUpper: {
        auto child = eval_node(node->children[0], table);
        return call_compute("utf8_upper", {child});
    }
    case ExprNodeType::Contains: {
        auto child = eval_node(node->children[0], table);
        arrow::compute::MatchSubstringOptions opts(node->string_arg);
        return call_compute("match_substring", {child}, &opts);
    }
    case ExprNodeType::StartsWith: {
        auto child = eval_node(node->children[0], table);
        arrow::compute::MatchSubstringOptions opts(node->string_arg);
        return call_compute("starts_with", {child}, &opts);
    }
    case ExprNodeType::EndsWith: {
        auto child = eval_node(node->children[0], table);
        arrow::compute::MatchSubstringOptions opts(node->string_arg);
        return call_compute("ends_with", {child}, &opts);
    }

    // ── Aggregation ─────────────────────────────────────────────────────
    case ExprNodeType::Sum:
    case ExprNodeType::Mean:
    case ExprNodeType::Count:
    case ExprNodeType::Min:
    case ExprNodeType::Max: {
        auto child = eval_node(node->children[0], table);

        static const std::unordered_map<ExprNodeType, std::string> agg_funcs = {
            {ExprNodeType::Sum,   "sum"},
            {ExprNodeType::Mean,  "mean"},
            {ExprNodeType::Count, "count"},
            {ExprNodeType::Min,   "min"},
            {ExprNodeType::Max,   "max"},
        };

        arrow::compute::ScalarAggregateOptions opts;
        opts.skip_nulls = true;
        opts.min_count = 0;

        auto datum = call_compute_datum(agg_funcs.at(node->type), {child}, &opts);

        // Aggregation returns a scalar – broadcast to length 1.
        if (datum.is_scalar()) {
            return broadcast_scalar(datum.scalar(), 1);
        }
        // Should not happen, but just in case.
        if (datum.is_chunked_array()) return datum.chunked_array();
        throw std::runtime_error("Unexpected datum kind from aggregation");
    }

    default:
        throw std::runtime_error("Unknown expression node type");
    }
}

// ── Public evaluation API ───────────────────────────────────────────────────

std::shared_ptr<arrow::ChunkedArray> evaluate_expr(
    const Expr& expr,
    const std::shared_ptr<arrow::Table>& table) {
    return eval_node(expr.node(), table);
}

std::shared_ptr<arrow::Scalar> evaluate_expr_scalar(
    const Expr& expr,
    const std::shared_ptr<arrow::Table>& table) {

    auto child_arr = eval_node(expr.node()->children[0], table);

    static const std::unordered_map<ExprNodeType, std::string> agg_funcs = {
        {ExprNodeType::Sum,   "sum"},
        {ExprNodeType::Mean,  "mean"},
        {ExprNodeType::Count, "count"},
        {ExprNodeType::Min,   "min"},
        {ExprNodeType::Max,   "max"},
    };

    auto it = agg_funcs.find(expr.node()->type);
    if (it == agg_funcs.end()) {
        throw std::runtime_error("evaluate_expr_scalar called on non-aggregate");
    }

    arrow::compute::ScalarAggregateOptions opts;
    opts.skip_nulls = true;
    opts.min_count = 0;

    auto datum = call_compute_datum(it->second, {child_arr}, &opts);
    if (!datum.is_scalar()) {
        throw std::runtime_error("Expected scalar from aggregation");
    }
    return datum.scalar();
}

}  // namespace dataframelib
