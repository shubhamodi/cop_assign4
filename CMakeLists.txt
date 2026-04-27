cmake_minimum_required(VERSION 3.16)
project(DataFrameLib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ── Apache Arrow & Parquet ───────────────────────────────────────────────────
find_package(Arrow REQUIRED)
find_package(Parquet REQUIRED)

# ── Graphviz (optional – fall back to DOT-file + system("dot …")) ────────────
find_library(GVC_LIB gvc)
find_library(CGRAPH_LIB cgraph)

if(GVC_LIB AND CGRAPH_LIB)
    message(STATUS "Graphviz C API found – using libgvc for DAG rendering")
    set(HAVE_GRAPHVIZ_LIB TRUE)
else()
    message(STATUS "Graphviz C API NOT found – will shell out to `dot` CLI")
    set(HAVE_GRAPHVIZ_LIB FALSE)
endif()

# ── Library sources ──────────────────────────────────────────────────────────
set(LIB_SOURCES
    src/utils.cpp
    src/expression.cpp
    src/eager_dataframe.cpp
    src/lazy_dataframe.cpp
    src/grouped_dataframe.cpp
    src/io.cpp
    src/dag.cpp
    src/optimizer.cpp
)

add_library(dataframelib ${LIB_SOURCES})

target_include_directories(dataframelib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(dataframelib PUBLIC
    Arrow::arrow_shared
    Parquet::parquet_shared
)

if(HAVE_GRAPHVIZ_LIB)
    target_compile_definitions(dataframelib PRIVATE HAVE_GRAPHVIZ_LIB=1)
    target_link_libraries(dataframelib PRIVATE ${GVC_LIB} ${CGRAPH_LIB})
endif()

# ── Optional test executable ─────────────────────────────────────────────────
add_executable(test_main tests/test_main.cpp)
target_link_libraries(test_main PRIVATE dataframelib)
