#pragma once

#include <cstdint>
#include <vector>
#include <string>

namespace battlemage {

// Dense tensor on device memory
class Tensor {
public:
    enum class DType {
        F32,
        F16,
        BF16,
        I8,
        I4,
    };

    Tensor() = default;
    Tensor(DType dtype, std::vector<std::int64_t> shape);
    ~Tensor();

    DType dtype() const { return dtype_; }
    const std::vector<std::int64_t>& shape() const { return shape_; }
    std::int64_t numel() const { return numel_; }
    std::size_t byte_size() const { return byte_size_; }
    void* data() { return buffer_.data(); }
    const void* data() const { return buffer_.data(); }

private:
    DType dtype_ = DType::F32;
    std::vector<std::int64_t> shape_;
    std::int64_t numel_ = 0;
    std::size_t byte_size_ = 0;
    std::vector<std::uint8_t> buffer_; // host-side for now; device backend later
};

} // namespace battlemage
