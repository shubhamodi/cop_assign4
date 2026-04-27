#pragma once
/// @file optimizer.h
/// @brief QueryOptimizer – rule-based optimizations on lazy execution plans.

#include <memory>
#include "dataframelib/dag.h"

namespace dataframelib {

/// Applies a sequence of rule-based transformations to the DAG to reduce
/// execution cost while preserving correctness.
class QueryOptimizer {
public:
    /// Run all optimisation passes on the given plan and return the optimised DAG.
    static std::shared_ptr<DagNode> optimize(std::shared_ptr<DagNode> plan);

private:
    /// Move Filter nodes closer to Scan nodes (past Select, Join, etc.).
    static std::shared_ptr<DagNode> predicate_pushdown(std::shared_ptr<DagNode> node);

    /// Insert column pruning so Scan reads only the columns needed downstream.
    static std::shared_ptr<DagNode> projection_pushdown(std::shared_ptr<DagNode> node);

    /// Evaluate constant sub-expressions at plan-construction time.
    static std::shared_ptr<DagNode> constant_folding(std::shared_ptr<DagNode> node);

    /// Simplify identity / absorbing expressions (x*1+0 → x, x & true → x).
    static std::shared_ptr<DagNode> expression_simplification(std::shared_ptr<DagNode> node);

    /// Push Head (row-limit) nodes closer to Scan when safe.
    static std::shared_ptr<DagNode> limit_pushdown(std::shared_ptr<DagNode> node);
};

}  // namespace dataframelib
