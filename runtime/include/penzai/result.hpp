// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

namespace penzai {

enum class ErrorCode : uint8_t {
    InvalidArgument,
    OutOfRange,
    OutOfMemory,
    BadHeader,
    BadCrc,
    ComputeFault,
    HardwareFault,
    ProtocolError,
    Busy,
    Timeout,
    IoError,
    IoFailure,
    DeviceUnavailable,
    GraphSplitRejected,
    Unsupported,
    HardwareIdentity,
    Internal,
};

struct Error {
    ErrorCode code;
    std::string message;
};

struct Ok {};

template <typename T>
class [[nodiscard]] Result {
public:
    Result(T value) : storage_(std::move(value)) {}
    Result(Error err) : storage_(std::move(err)) {}

    [[nodiscard]] bool ok() const noexcept { return std::holds_alternative<T>(storage_); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }

    [[nodiscard]] T& value() & { return std::get<T>(storage_); }
    [[nodiscard]] const T& value() const& { return std::get<T>(storage_); }
    [[nodiscard]] T&& value() && { return std::get<T>(std::move(storage_)); }

    [[nodiscard]] T& operator*() & { return value(); }
    [[nodiscard]] const T& operator*() const& { return value(); }
    [[nodiscard]] T&& operator*() && { return std::move(*this).value(); }
    [[nodiscard]] T* operator->() { return &value(); }
    [[nodiscard]] const T* operator->() const { return &value(); }

    [[nodiscard]] const Error& error() const& { return std::get<Error>(storage_); }
    [[nodiscard]] Error&& error() && { return std::get<Error>(std::move(storage_)); }

    [[nodiscard]] static Result<Ok> ok_status() { return Result<Ok>{Ok{}}; }

private:
    std::variant<T, Error> storage_;
};

using Status = Result<Ok>;

[[nodiscard]] inline Status ok_status() { return Status{Ok{}}; }

inline Error make_error(ErrorCode code, std::string msg) {
    return Error{code, std::move(msg)};
}

}  // namespace penzai

#define PENZAI_TRY_VOID(expr)                          \
    do {                                               \
        auto _pz_res = (expr);                         \
        if (!_pz_res.ok()) {                           \
            return std::move(_pz_res).error();         \
        }                                              \
    } while (0)

#define PENZAI_TRY_STATUS(expr) PENZAI_TRY_VOID(expr)

#define PENZAI_CONCAT_IMPL(a, b) a##b
#define PENZAI_CONCAT(a, b) PENZAI_CONCAT_IMPL(a, b)

#define PENZAI_TRY_ASSIGN(lhs, expr)                               \
    auto PENZAI_CONCAT(_pz_tmp_, __LINE__) = (expr);               \
    if (!PENZAI_CONCAT(_pz_tmp_, __LINE__).ok()) {                 \
        return std::move(PENZAI_CONCAT(_pz_tmp_, __LINE__)).error(); \
    }                                                              \
    lhs = std::move(PENZAI_CONCAT(_pz_tmp_, __LINE__)).value()
