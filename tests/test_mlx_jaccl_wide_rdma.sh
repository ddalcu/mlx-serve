#!/bin/bash
# test_mlx_jaccl_wide_rdma.sh — hermetic runner for MLX's tests/jaccl_tests.cpp
# with patches/mlx-jaccl-wide-rdma.patch applied (no GPU, server, or TB5 link).
#
# Extracts pristine JACCL sources + tests/jaccl_tests.cpp from lib/mlx-src HEAD
# into a temp dir, applies patches/mlx-jaccl-wide-rdma.patch, and compiles and
# runs all JACCL unit/fake-verbs tests with minimal doctest + json shims.
#
# Skips cleanly (exit 0) off macOS or when lib/mlx-src is uninitialized.
set -euo pipefail

cd "$(dirname "$0")/.."
MLX_SRC="${MLX_SRC:-lib/mlx-src}"
PATCH="$(pwd)/patches/mlx-jaccl-wide-rdma.patch"

if [ "$(uname -s)" != "Darwin" ]; then
  echo "SKIP test_mlx_jaccl_wide_rdma: macOS-only JACCL transport"
  exit 0
fi

if [ ! -f "$MLX_SRC/mlx/distributed/jaccl/lib/jaccl/mesh.cpp" ]; then
  echo "SKIP test_mlx_jaccl_wide_rdma: $MLX_SRC is uninitialized"
  exit 0
fi

SDK_PATH="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null || true)"
if [ -z "$SDK_PATH" ] || [ ! -f "$SDK_PATH/usr/include/infiniband/verbs.h" ]; then
  echo "SKIP test_mlx_jaccl_wide_rdma: macOS SDK lacks <infiniband/verbs.h>"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$TMP/src" "$TMP/shims/doctest"
git -C "$MLX_SRC" archive HEAD mlx/distributed/jaccl/lib/jaccl tests/jaccl_tests.cpp | tar -x -C "$TMP/src"

(cd "$TMP/src" && git apply --check --whitespace=error-all -p1 "$PATCH" && git apply -p1 "$PATCH")
echo "PASS: patch applies cleanly (--whitespace=error-all)"

# Minimal doctest + nlohmann::json shims so tests/jaccl_tests.cpp builds offline.
cat > "$TMP/shims/doctest/doctest.h" <<'HPP'
#pragma once
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace doctest_shim {
struct Case { const char* name; void (*fn)(); };
inline std::vector<Case>& cases() { static std::vector<Case> c; return c; }
inline int& failures() { static int f = 0; return f; }
struct Reg { Reg(const char* n, void (*f)()) { cases().push_back({n, f}); } };
inline void fail(const char* f, int l, const char* m) {
  std::cerr << f << ":" << l << ": FAILED: " << m << "\n";
  failures()++;
}
} // namespace doctest_shim

#define DOCTEST_CAT2(a, b) a##b
#define DOCTEST_CAT(a, b) DOCTEST_CAT2(a, b)
#define TEST_CASE(name) \
  static void DOCTEST_CAT(tc_, __LINE__)(); \
  static doctest_shim::Reg DOCTEST_CAT(tcr_, __LINE__)(name, &DOCTEST_CAT(tc_, __LINE__)); \
  static void DOCTEST_CAT(tc_, __LINE__)()
#define CHECK(e) do { if (!(e)) doctest_shim::fail(__FILE__, __LINE__, #e); } while (0)
#define CHECK_FALSE(e) CHECK(!(e))
#define REQUIRE(e) do { if (!(e)) { doctest_shim::fail(__FILE__, __LINE__, #e); std::abort(); } } while (0)
#define REQUIRE_FALSE(e) REQUIRE(!(e))
#define CHECK_EQ(a, b) CHECK((a) == (b))
#define REQUIRE_EQ(a, b) REQUIRE((a) == (b))
#define CHECK_LT(a, b) CHECK((a) < (b))
#define CHECK_LE(a, b) CHECK((a) <= (b))
#define CHECK_GT(a, b) CHECK((a) > (b))
#define CHECK_GE(a, b) CHECK((a) >= (b))
#define CHECK_THROWS_AS(e, T) do { bool ok = false; try { (void)(e); } catch (const T&) { ok = true; } CHECK(ok); } while (0)
#define CHECK_THROWS_WITH_AS(e, msg, T) \
  do { bool ok = false; try { (void)(e); } catch (const T& ex) { ok = std::string(ex.what()).find(msg) != std::string::npos; } CHECK(ok); } while (0)
HPP

cat > "$TMP/shims/json.hpp" <<'HPP'
#pragma once
#include <istream>
#include <stdexcept>
#include <string>

namespace nlohmann {
struct json {
  static json parse(std::istream&) { throw std::runtime_error("json stub"); }
  bool is_array() const { return false; }
  bool is_string() const { return false; }
  bool is_null() const { return true; }
  size_t size() const { return 0; }
  json operator[](size_t) const { return {}; }
  const json* begin() const { return nullptr; }
  const json* end() const { return nullptr; }
  operator std::string() const { return {}; }
};
} // namespace nlohmann
HPP

cat > "$TMP/main.cpp" <<'CPP'
#include "doctest/doctest.h"

int main() {
  int passed = 0;
  for (auto& c : doctest_shim::cases()) {
    int before = doctest_shim::failures();
    c.fn();
    if (doctest_shim::failures() == before) passed++;
  }
  std::cout << "PASS: jaccl_tests " << passed << "/" << doctest_shim::cases().size()
            << " (" << doctest_shim::failures() << " failures)\n";
  return doctest_shim::failures() == 0 ? 0 : 1;
}
CPP

JACCL_LIB="$TMP/src/mlx/distributed/jaccl/lib"
clang++ -std=c++20 -O2 -mmacosx-version-min=26.2 -Wno-unused-parameter \
  -I"$TMP/shims" -I"$JACCL_LIB" \
  "$TMP/src/tests/jaccl_tests.cpp" \
  "$TMP/main.cpp" \
  "$JACCL_LIB/jaccl/tcp.cpp" \
  "$JACCL_LIB/jaccl/rdma.cpp" \
  "$JACCL_LIB/jaccl/mesh.cpp" \
  "$JACCL_LIB/jaccl/ring.cpp" \
  "$JACCL_LIB/jaccl/jaccl.cpp" \
  -o "$TMP/jaccl_tests"

timeout 60 "$TMP/jaccl_tests"
