// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_npu/utils/utils.hpp"

#include <limits>
#include <new>
#include <vector>

#include "openvino/core/except.hpp"
#include "openvino/util/memory.hpp"

namespace intel_npu {

namespace utils {

AlignedAllocator::AlignedAllocator(const size_t align_size) : _align_size(align_size) {}

void* AlignedAllocator::allocate(const size_t bytes, const size_t /*alignment*/) {
    return ::operator new(bytes, std::align_val_t(_align_size));
}

void AlignedAllocator::deallocate(void* handle, const size_t /*bytes*/, const size_t /*alignment*/) noexcept {
    ::operator delete(handle, std::align_val_t(_align_size));
}

bool AlignedAllocator::is_equal(const AlignedAllocator&) const {
    return true;
}

bool memory_and_size_aligned_to_standard_page_size(const void* addr, size_t size) {
    auto addr_int = reinterpret_cast<uintptr_t>(addr);

    // addr is aligned to standard page size
    return (addr_int % STANDARD_PAGE_SIZE == 0) && (size % STANDARD_PAGE_SIZE == 0);
}

size_t align_size_to_standard_page_size(size_t size) {
    return (size + STANDARD_PAGE_SIZE - 1) & ~(STANDARD_PAGE_SIZE - 1);
}

ov::Tensor allocate_aligned_tensor(size_t blobSize) {
    ov::Allocator customAllocator{AlignedAllocator{STANDARD_PAGE_SIZE}};
    if (blobSize > static_cast<decltype(blobSize)>(std::numeric_limits<std::streamsize>::max())) {
        OPENVINO_THROW("Blob size is too large to be represented on a std::streamsize!");
    }

    return ov::Tensor(ov::element::u8, ov::Shape{blobSize}, customAllocator);
}

bool has_only_digits(const std::string_view sv) {
    return !sv.empty() && std::all_of(sv.begin(), sv.end(), [](unsigned char c) {
        return std::isdigit(c);
    });
}

std::pair<uint64_t, std::optional<uint32_t>> write_blob(const ov::Tensor& blob,
                                                        const ov::runtime::hsm::SectionSink& sink,
                                                        const bool computeHash) {
    const size_t blobSize = blob.get_byte_size();
    if (blobSize > static_cast<size_t>(std::numeric_limits<std::streamsize>::max())) {
        OPENVINO_THROW("Blob size is too large to be represented on a std::streamsize!");
    }
    sink(ov::util::MemoryView(reinterpret_cast<const std::byte*>(blob.data()), blobSize));

    std::optional<uint32_t> blobHash = std::nullopt;
    if (computeHash) {
        blobHash = 1171117u;
        const auto* blobPtr = blob.data<const uint8_t>();
        for (const uint8_t* it = blobPtr; it != blobPtr + blobSize; ++it) {
            blobHash = ((blobHash.value() << 7) + blobHash.value()) + static_cast<uint32_t>(*it);
        }
    }

    size_t sizeWithPadding = align_size_to_standard_page_size(blobSize);
    size_t paddingSize = sizeWithPadding - blobSize;
    if (paddingSize > 0) {
        const std::vector<uint8_t> padding(paddingSize, 0);
        sink(ov::util::as_memory_view(padding));
    }

    return {sizeWithPadding, blobHash};
}

}  // namespace utils

}  // namespace intel_npu
