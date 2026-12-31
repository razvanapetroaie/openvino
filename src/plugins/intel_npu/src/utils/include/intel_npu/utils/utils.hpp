// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string_view>
#include <utility>

#include "openvino/runtime/allocator.hpp"
#include "openvino/runtime/hsm_writer.hpp"
#include "openvino/runtime/tensor.hpp"

namespace intel_npu {

namespace utils {

constexpr std::size_t STANDARD_PAGE_SIZE = 4096;

constexpr std::size_t DEFAULT_BATCH_SIZE = 1;
constexpr std::size_t BATCH_AXIS = 0;

/**
 * @brief Batch size value stored by the plugin for a model whose batch is dynamic (e.g. an "ov::Dimension" with bounds)
 * and handled by the plugin. The batch size is known only at inference time in this case. It is also stored in the
 * blob metadata, where the absence of a batch size is encoded as 0.
 */
constexpr std::int64_t DYNAMIC_BATCH_SIZE = -1;

struct AlignedAllocator {
public:
    AlignedAllocator(const size_t align_size);

    void* allocate(const size_t bytes, const size_t /*alignment*/);

    void deallocate(void* handle, const size_t /*bytes*/, const size_t /*alignment*/) noexcept;

    bool is_equal(const AlignedAllocator&) const;

private:
    const size_t _align_size;
};

bool memory_and_size_aligned_to_standard_page_size(const void* addr, size_t size);

size_t align_size_to_standard_page_size(size_t size);

ov::Tensor allocate_aligned_tensor(size_t blobSize);

bool has_only_digits(const std::string_view sv);

/**
 * @brief Writes the content of the given tensor to the sink, followed by zero padding up to the next multiple of
 * STANDARD_PAGE_SIZE.
 * @param blob The tensor holding the data to write.
 * @param sink The sink receiving the data.
 * @param computeHash Whether to compute a hash over the written data (padding excluded).
 * @return The size of the written data including padding, and the hash if requested.
 */
std::pair<uint64_t, std::optional<uint32_t>> write_blob(const ov::Tensor& blob,
                                                        const ov::runtime::hsm::SectionSink& sink,
                                                        const bool computeHash = false);

}  // namespace utils

}  // namespace intel_npu
