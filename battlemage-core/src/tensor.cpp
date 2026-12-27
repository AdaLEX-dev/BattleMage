#include <battlemage/tensor.h>

#include <cstring>

namespace battlemage {

static std::size_t dtype_size(Tensor::DType d) {
    switch (d) {
        case Tensor::DType::F32: return 4;
        case Tensor::DType::F16: return 2;
        case Tensor::DType::BF16: return 2;
        case Tensor::DType::I8:  return 1;
        case Tensor::DType::I4:  return 1; // packed, 2 per byte
    }
    return 1;
}

Tensor::Tensor(DType dtype, std::vector<std::int64_t> shape)
    : dtype_(dtype), shape_(std::move(shape)) {
    numel_ = 1;
    for (auto d : shape_) numel_ *= d;
    byte_size_ = static_cast<std::size_t>(numel_) * dtype_size(dtype_);
    buffer_.resize(byte_size_);
    std::memset(buffer_.data(), 0, byte_size_);
}

Tensor::~Tensor() = default;

} // namespace battlemage
