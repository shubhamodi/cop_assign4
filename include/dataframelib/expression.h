#pragma once
/// @file expression.h
/// @brief Expression system – col(), lit(), operator overloads, aggregation.
///
/// An Expr wraps a shared_ptr<ExprNode> forming an expression tree.
/// Trees are evaluated lazily against an Arrow Table / RecordBatch.

#include <arrow/api.h>
#include <memory>
#include <string>
#include <vector>

namespace dataframelib {

// ── Node types ──────────────────────────────────────────────────────────────

/// Every kind of expression node the library supports.
enum class ExprNodeType {
    // Leaf nodes
    Column,        ///< Reference to a named column.
    Literal,       ///< Constant scalar value.
    // Structural
    Alias,         ///< Rename the result.
    // Arithmetic
    Add, Sub, Mul, Div, Mod, Abs,
    // Comparison
    Eq, Ne, Lt, Le, Gt, Ge,
    // Boolean
    And, Or, Not,
    // Null
    IsNull, IsNotNull,
    // String
    Length, Contains, StartsWith, EndsWith, ToLower, ToUpper,
    // Aggregation
    Sum, Mean, Count, Min, Max
};

// ── Expression node ─────────────────────────────────────────────────────────

/// Internal tree node.  Users interact only through the Expr wrapper.
struct ExprNode {
    ExprNodeType type;
    std::string name;                               ///< Column / alias name.
    std::shared_ptr<arrow::Scalar> literal_value;   ///< For Literal nodes.
    std::string string_arg;                         ///< For Contains/StartsWith/EndsWith.
    std::vector<std::shared_ptr<ExprNode>> children; ///< Operands.

    /// Convenience: is this an aggregation node?
    bool is_aggregate() const {
        return type == ExprNodeType::Sum  || type == ExprNodeType::Mean  ||
               type == ExprNodeType::Count || type == ExprNodeType::Min ||
               type == ExprNodeType::Max;
    }

    /// Convenience: return the output name (alias if set, else column name).
    std::string output_name() const {
        if (type == ExprNodeType::Alias) return name;
        if (type == ExprNodeType::Column) return name;
        // For aggregate expressions, derive a default name.
        if (!children.empty()) return children[0]->output_name();
        return "";
    }
};

// ── Expr (public handle) ────────────────────────────────────────────────────

/// Lightweight, copyable handle to an expression tree.
class Expr {
public:
    Expr() = default;
    explicit Expr(std::shared_ptr<ExprNode> node) : node_(std::move(node)) {}

    // ── Arithmetic ──────────────────────────────────────────────────────
    Expr operator+(const Expr& rhs) const;
    Expr operator-(const Expr& rhs) const;
    Expr operator*(const Expr& rhs) const;
    Expr operator/(const Expr& rhs) const;
    Expr operator%(const Expr& rhs) const;
    Expr abs() const;

    // ── Comparison ──────────────────────────────────────────────────────
    Expr operator==(const Expr& rhs) const;
    Expr operator!=(const Expr& rhs) const;
    Expr operator<(const Expr& rhs) const;
    Expr operator<=(const Expr& rhs) const;
    Expr operator>(const Expr& rhs) const;
    Expr operator>=(const Expr& rhs) const;

    // ── Boolean ─────────────────────────────────────────────────────────
    Expr operator&(const Expr& rhs) const;
    Expr operator|(const Expr& rhs) const;
    Expr operator~() const;

    // ── Null checks ─────────────────────────────────────────────────────
    Expr is_null() const;
    Expr is_not_null() const;

    // ── String functions ────────────────────────────────────────────────
    Expr length() const;
    Expr contains(const std::string& s) const;
    Expr starts_with(const std::string& s) const;
    Expr ends_with(const std::string& s) const;
    Expr to_lower() const;
    Expr to_upper() const;

    // ── Aggregation ─────────────────────────────────────────────────────
    Expr sum() const;
    Expr mean() const;
    Expr count() const;
    Expr min() const;
    Expr max() const;

    // ── Alias ───────────────────────────────────────────────────────────
    Expr alias(const std::string& name) const;

    // ── Accessors ───────────────────────────────────────────────────────
    const std::shared_ptr<ExprNode>& node() const { return node_; }
    bool valid() const { return node_ != nullptr; }

private:
    std::shared_ptr<ExprNode> node_;

    /// Build a binary expression node.
    static Expr binary(ExprNodeType t, const Expr& l, const Expr& r);
    /// Build a unary expression node.
    static Expr unary(ExprNodeType t, const Expr& operand);
    /// Build a unary expression with a string argument.
    static Expr unary_str(ExprNodeType t, const Expr& operand,
                          const std::string& arg);
};

// ── Free-function constructors ──────────────────────────────────────────────

/// Column reference.
Expr col(const std::string& name);

/// Literal value constructors.
Expr lit(int32_t value);
Expr lit(int64_t value);
Expr lit(double value);
Expr lit(float value);
Expr lit(const std::string& value);
Expr lit(const char* value);
Expr lit(bool value);

// ── Evaluation ──────────────────────────────────────────────────────────────

/// Evaluate an expression against a Table, returning a ChunkedArray.
/// For aggregation expressions the result has length 1.
std::shared_ptr<arrow::ChunkedArray> evaluate_expr(
    const Expr& expr,
    const std::shared_ptr<arrow::Table>& table);

/// Evaluate an expression and return a scalar (for aggregation).
std::shared_ptr<arrow::Scalar> evaluate_expr_scalar(
    const Expr& expr,
    const std::shared_ptr<arrow::Table>& table);

}  // namespace dataframelib
