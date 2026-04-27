gi /// @file test_main.cpp
/// @brief Smoke tests for DataFrameLib – exercises all major features.

#include "dataframelib/dataframelib.h"

#include <arrow/api.h>
#include <cassert>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

    using namespace dataframelib;

// ── Helpers ─────────────────────────────────────────────────────────────────

/// Build a simple test CSV file.
static void write_test_csv(const std::string &path) {
  std::ofstream ofs(path);
  ofs << "name,age,salary,dept\n"
      << "Alice,35,70000,Engineering\n"
      << "Bob,28,55000,Marketing\n"
      << "Charlie,42,90000,Engineering\n"
      << "Diana,31,62000,Marketing\n"
      << "Eve,38,85000,Engineering\n"
      << "Frank,25,48000,HR\n"
      << "Grace,45,95000,Engineering\n"
      << "Hank,33,60000,HR\n";
}

static void test_passed(const std::string &name) {
  std::cout << "  [PASS] " << name << "\n";
}

// ═════════════════════════════════════════════════════════════════════════════
// Tests
// ═════════════════════════════════════════════════════════════════════════════

static void test_read_csv() {
  write_test_csv("test_data.csv");
  auto df = read_csv("test_data.csv");
  assert(df.num_rows() == 8);
  assert(df.num_columns() == 4);
  test_passed("read_csv");
}

static void test_select() {
  auto df = read_csv("test_data.csv");
  auto sel = df.select({"name", "age"});
  assert(sel.num_columns() == 2);
  assert(sel.num_rows() == 8);
  test_passed("select");
}

static void test_filter() {
  auto df = read_csv("test_data.csv");
  auto filtered = df.filter(col("age") > lit(int64_t(30)));
  assert(filtered.num_rows() < 8);
  assert(filtered.num_rows() > 0);
  test_passed("filter");
}

static void test_with_column() {
  auto df = read_csv("test_data.csv");
  auto result = df.with_column("bonus", col("salary") * lit(0.1));
  assert(result.num_columns() == 5);
  test_passed("with_column");
}

static void test_sort() {
  auto df = read_csv("test_data.csv");
  auto sorted = df.sort({"age"}, true);
  assert(sorted.num_rows() == 8);
  test_passed("sort");
}

static void test_head() {
  auto df = read_csv("test_data.csv");
  auto top = df.head(3);
  assert(top.num_rows() == 3);
  test_passed("head");
}

static void test_group_by_aggregate() {
  auto df = read_csv("test_data.csv");
  auto result = df.group_by({"dept"}).aggregate({{"salary", "mean"}});
  assert(result.num_rows() > 0);
  assert(result.num_columns() == 2); // dept + salary
  test_passed("group_by + aggregate");
}

static void test_join() {
  // Build two small tables.
  arrow::Int64Builder id_builder1;
  id_builder1.AppendValues({1, 2, 3, 4});
  std::shared_ptr<arrow::Array> ids1;
  id_builder1.Finish(&ids1);

  arrow::StringBuilder name_builder;
  name_builder.AppendValues({"A", "B", "C", "D"});
  std::shared_ptr<arrow::Array> names;
  name_builder.Finish(&names);

  auto df1 = from_columns({{"id", ids1}, {"name", names}});

  arrow::Int64Builder id_builder2;
  id_builder2.AppendValues({2, 3, 4, 5});
  std::shared_ptr<arrow::Array> ids2;
  id_builder2.Finish(&ids2);

  arrow::Int64Builder score_builder;
  score_builder.AppendValues({80, 90, 70, 60});
  std::shared_ptr<arrow::Array> scores;
  score_builder.Finish(&scores);

  auto df2 = from_columns({{"id", ids2}, {"score", scores}});

  auto joined = df1.join(df2, {"id"}, "inner");
  assert(joined.num_rows() == 3);    // ids 2, 3, 4
  assert(joined.num_columns() == 3); // id, name, score
  test_passed("join (inner)");
}

static void test_write_csv() {
  auto df = read_csv("test_data.csv");
  df.head(3).write_csv("test_output.csv");

  // Verify file exists and is readable.
  auto df2 = read_csv("test_output.csv");
  assert(df2.num_rows() == 3);
  test_passed("write_csv");
}

static void test_write_parquet() {
  auto df = read_csv("test_data.csv");
  df.write_parquet("test_output.parquet");
  auto df2 = read_parquet("test_output.parquet");
  assert(df2.num_rows() == 8);
  test_passed("write_parquet");
}

static void test_lazy_collect() {
  write_test_csv("test_data.csv");
  auto lazy = scan_csv("test_data.csv");
  auto result = lazy.filter(col("age") > lit(int64_t(30)))
                    .select({"name", "salary"})
                    .collect();
  assert(result.num_rows() > 0);
  assert(result.num_columns() == 2);
  test_passed("lazy collect");
}

static void test_lazy_explain() {
  auto lazy = scan_csv("test_data.csv");
  auto plan =
      lazy.filter(col("age") > lit(int64_t(30))).select({"name", "salary"});
  plan.explain("test_plan.png");

  // Check that the PNG file was created.
  std::ifstream f("test_plan.png");
  assert(f.good());
  test_passed("lazy explain (DAG PNG)");
}

static void test_lazy_group_by() {
  write_test_csv("test_data.csv");
  auto result = scan_csv("test_data.csv")
                    .group_by({"dept"})
                    .aggregate({{"salary", col("salary").mean()}})
                    .collect();
  assert(result.num_rows() > 0);
  test_passed("lazy group_by + aggregate");
}

static void test_string_functions() {
  auto df = read_csv("test_data.csv");
  auto result = df.with_column("name_upper", col("name").to_upper());
  assert(result.num_columns() == 5);

  auto result2 = df.filter(col("name").starts_with("A"));
  assert(result2.num_rows() >= 1); // At least Alice
  test_passed("string functions");
}

static void test_expression_arithmetic() {
  auto df = read_csv("test_data.csv");
  auto result =
      df.with_column("calc", (col("salary") + lit(int64_t(1000))) * lit(2.0));
  assert(result.num_columns() == 5);
  test_passed("expression arithmetic");
}

static void test_null_handling() {
  auto df = read_csv("test_data.csv");
  auto result = df.filter(col("name").is_not_null());
  assert(result.num_rows() == 8); // No nulls in test data
  test_passed("null handling");
}

static void test_sink_csv() {
  write_test_csv("test_data.csv");
  auto lazy = scan_csv("test_data.csv");
  lazy.filter(col("age") > lit(int64_t(30))).sink_csv("test_sink_output.csv");
  auto df = read_csv("test_sink_output.csv");
  assert(df.num_rows() > 0);
  test_passed("sink_csv");
}

// ═════════════════════════════════════════════════════════════════════════════
// Main
// ═════════════════════════════════════════════════════════════════════════════

int main() {
  std::cout << "========================================\n";
  std::cout << "   DataFrameLib — Smoke Tests\n";
  std::cout << "========================================\n\n";

  try {
    // Eager tests
    std::cout << "Eager DataFrame:\n";
    test_read_csv();
    test_select();
    test_filter();
    test_with_column();
    test_sort();
    test_head();
    test_group_by_aggregate();
    test_join();
    test_write_csv();
    test_write_parquet();
    test_string_functions();
    test_expression_arithmetic();
    test_null_handling();

    // Lazy tests
    std::cout << "\nLazy DataFrame:\n";
    test_lazy_collect();
    test_lazy_explain();
    test_lazy_group_by();
    test_sink_csv();

    std::cout << "\n========================================\n";
    std::cout << "   ALL TESTS PASSED\n";
    std::cout << "========================================\n";
    return 0;

  } catch (const std::exception &e) {
    std::cerr << "\n[FAIL] " << e.what() << "\n";
    return 1;
  }
}
