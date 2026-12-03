// SPDX-License-Identifier: Apache-2.0
// Lightweight, zero-dependency, -fno-exceptions / -fno-rtti C++20 test harness.
// Supports TEST(name), CHECK, CHECK_EQ (prints actual vs expected), CHECK_NEAR, and `-f <substr>` filtering.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace penzai::test {

struct TestCase {
    const char* name;
    void (*fn)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> cases;
    return cases;
}

inline int& failure_count() noexcept {
    static int count = 0;
    return count;
}

struct Registrar {
    Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

template <typename T>
std::string format_val(const T& v) {
    if constexpr (std::is_same_v<T, bool>) {
        return v ? "true" : "false";
    } else if constexpr (std::is_enum_v<T>) {
        return std::to_string(static_cast<long long>(v));
    } else if constexpr (std::is_integral_v<T> || std::is_floating_point_v<T>) {
        std::ostringstream os;
        os << v;
        return os.str();
    } else {
        return "<value>";
    }
}

inline int run_all(int argc, char** argv, const char* suite_name) {
    std::string_view filter;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if ((arg == "-f" || arg == "--filter") && i + 1 < argc) {
            filter = argv[++i];
        }
    }

    int ran = 0;
    int failed_cases = 0;
    for (const auto& tc : registry()) {
        if (!filter.empty() && std::string_view(tc.name).find(filter) == std::string_view::npos) {
            continue;
        }
        const int before = failure_count();
        ++ran;
        tc.fn();
        if (failure_count() == before) {
            std::printf("  [PASS] %s\n", tc.name);
        } else {
            std::fprintf(stderr, "  [FAIL] %s (%d assertions failed)\n", tc.name, failure_count() - before);
            ++failed_cases;
        }
    }

    if (failed_cases == 0) {
        std::printf("PASS %s (%d/%d cases)\n", suite_name, ran, ran);
        return 0;
    }
    std::fprintf(stderr, "FAIL %s (%d/%d cases failed, %d total assertions)\n",
                 suite_name, failed_cases, ran, failure_count());
    return 1;
}

}  // namespace penzai::test

#define PENZAI_TEST_CONCAT_IMPL(a, b) a##b
#define PENZAI_TEST_CONCAT(a, b) PENZAI_TEST_CONCAT_IMPL(a, b)

#define TEST(name)                                                                           \
    static void penzai_test_fn_##name();                                                     \
    static const ::penzai::test::Registrar PENZAI_TEST_CONCAT(penzai_test_reg_, name)(       \
        #name, &penzai_test_fn_##name);                                                      \
    static void penzai_test_fn_##name()

#define CHECK(cond)                                                                          \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "    FAIL %s:%d: CHECK(%s)\n", __FILE__, __LINE__, #cond);  \
            ++::penzai::test::failure_count();                                               \
        }                                                                                    \
    } while (0)

#define CHECK_EQ(lhs, rhs)                                                                   \
    do {                                                                                     \
        const auto& _pz_l = (lhs);                                                           \
        const auto& _pz_r = (rhs);                                                           \
        if (!(_pz_l == _pz_r)) {                                                             \
            const auto _ls = ::penzai::test::format_val(_pz_l);                              \
            const auto _rs = ::penzai::test::format_val(_pz_r);                              \
            std::fprintf(stderr, "    FAIL %s:%d: CHECK_EQ(%s, %s)  actual=%s  expected=%s\n", \
                         __FILE__, __LINE__, #lhs, #rhs, _ls.c_str(), _rs.c_str());          \
            ++::penzai::test::failure_count();                                               \
        }                                                                                    \
    } while (0)

#define CHECK_NEAR(lhs, rhs, tol)                                                            \
    do {                                                                                     \
        const double _pz_l = static_cast<double>(lhs);                                       \
        const double _pz_r = static_cast<double>(rhs);                                       \
        const double _pz_t = static_cast<double>(tol);                                       \
        if (!(std::fabs(_pz_l - _pz_r) <= _pz_t)) {                                          \
            std::fprintf(stderr, "    FAIL %s:%d: CHECK_NEAR(%s, %s, %s)  actual=%.6f  expected=%.6f\n", \
                         __FILE__, __LINE__, #lhs, #rhs, #tol, _pz_l, _pz_r);                \
            ++::penzai::test::failure_count();                                               \
        }                                                                                    \
    } while (0)

#define PENZAI_TEST_MAIN(suite_name)                                                         \
    int main(int argc, char** argv) {                                                        \
        return ::penzai::test::run_all(argc, argv, suite_name);                              \
    }
