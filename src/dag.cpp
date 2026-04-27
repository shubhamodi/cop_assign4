/// @file dag.cpp
/// @brief DAG node utilities – label generation, cloning, Graphviz rendering.

#include "dataframelib/dag.h"

#include <atomic>
#include <fstream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

#ifdef HAVE_GRAPHVIZ_LIB
#include <graphviz/gvc.h>
#include <graphviz/cgraph.h>
#endif

namespace dataframelib {

// ── Global ID counter ───────────────────────────────────────────────────────

static std::atomic<int> g_dag_id{0};

int next_dag_id() {
    return g_dag_id.fetch_add(1);
}

// ── DagNode::label ──────────────────────────────────────────────────────────

std::string DagNode::label() const {
    std::ostringstream oss;

    switch (type) {
        case DagNodeType::ScanCSV:     oss << "ScanCSV\\n" << path; break;
        case DagNodeType::ScanParquet: oss << "ScanParquet\\n" << path; break;
        case DagNodeType::FromColumns: oss << "FromColumns"; break;
        case DagNodeType::Select: {
            oss << "Select\\n[";
            for (size_t i = 0; i < columns.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << columns[i];
            }
            oss << "]";
            break;
        }
        case DagNodeType::Filter:     oss << "Filter"; break;
        case DagNodeType::WithColumn: oss << "WithColumn\\n" << col_name; break;
        case DagNodeType::GroupBy: {
            oss << "GroupBy\\n[";
            for (size_t i = 0; i < columns.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << columns[i];
            }
            oss << "]";
            break;
        }
        case DagNodeType::Aggregate: {
            oss << "Aggregate\\n";
            for (size_t i = 0; i < agg_map.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << agg_map[i].first;
            }
            break;
        }
        case DagNodeType::Join:
            oss << "Join(" << join_how << ")";
            break;
        case DagNodeType::Sort: {
            oss << "Sort\\n[";
            for (size_t i = 0; i < columns.size(); ++i) {
                if (i > 0) oss << ", ";
                oss << columns[i];
            }
            oss << "] " << (ascending ? "ASC" : "DESC");
            break;
        }
        case DagNodeType::Head:
            oss << "Head(" << limit << ")";
            break;
        case DagNodeType::SinkCSV:
            oss << "SinkCSV\\n" << path;
            break;
        case DagNodeType::SinkParquet:
            oss << "SinkParquet\\n" << path;
            break;
    }
    return oss.str();
}

// ── DagNode::clone ──────────────────────────────────────────────────────────

std::shared_ptr<DagNode> DagNode::clone() const {
    auto copy = std::make_shared<DagNode>(*this);
    copy->inputs.clear();
    for (const auto& inp : inputs) {
        copy->inputs.push_back(inp->clone());
    }
    return copy;
}

// ── Graphviz rendering ──────────────────────────────────────────────────────

/// Collect all nodes via BFS for rendering.
static void collect_nodes(const std::shared_ptr<DagNode>& root,
                          std::vector<std::shared_ptr<DagNode>>& nodes,
                          std::unordered_set<int>& visited) {
    if (!root || visited.count(root->id)) return;
    visited.insert(root->id);
    nodes.push_back(root);
    for (const auto& inp : root->inputs) {
        collect_nodes(inp, nodes, visited);
    }
}

void render_dag_to_png(const std::shared_ptr<DagNode>& root,
                       const std::string& output_path) {
    // Collect all nodes.
    std::vector<std::shared_ptr<DagNode>> nodes;
    std::unordered_set<int> visited;
    collect_nodes(root, nodes, visited);

    // Generate DOT description.
    std::ostringstream dot;
    dot << "digraph DAG {\n";
    dot << "  rankdir=BT;\n";
    dot << "  node [shape=box, style=filled, fillcolor=lightyellow];\n";

    for (const auto& n : nodes) {
        dot << "  node_" << n->id << " [label=\"" << n->label() << "\"];\n";
    }

    for (const auto& n : nodes) {
        for (const auto& inp : n->inputs) {
            dot << "  node_" << inp->id << " -> node_" << n->id << ";\n";
        }
    }
    dot << "}\n";

    // Write DOT file.
    std::string dot_path = output_path + ".dot";
    {
        std::ofstream ofs(dot_path);
        if (!ofs) {
            throw std::runtime_error("Cannot write DOT file: " + dot_path);
        }
        ofs << dot.str();
    }

#ifdef HAVE_GRAPHVIZ_LIB
    // Render using Graphviz C API.
    GVC_t* gvc = gvContext();
    FILE* fp = fopen(dot_path.c_str(), "r");
    if (!fp) {
        gvFreeContext(gvc);
        throw std::runtime_error("Cannot open DOT file for reading");
    }
    Agraph_t* g = agread(fp, nullptr);
    fclose(fp);

    gvLayout(gvc, g, "dot");
    gvRenderFilename(gvc, g, "png", output_path.c_str());
    gvFreeLayout(gvc, g);
    agclose(g);
    gvFreeContext(gvc);
#else
    // Fall back to system call.
    std::string cmd = "dot -Tpng " + dot_path + " -o " + output_path;
    int ret = std::system(cmd.c_str());
    if (ret != 0) {
        throw std::runtime_error(
            "Graphviz `dot` command failed. Is Graphviz installed?");
    }
#endif

    // Clean up the intermediate DOT file.
    std::remove(dot_path.c_str());
}

}  // namespace dataframelib
