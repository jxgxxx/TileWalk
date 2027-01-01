// Copyright (C) 2019-2026 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0

#pragma once

#include <cstddef>
#include <cstdint>

// Raw SpaceMiT IME kernel ABI. Search policy, packed-data ownership and worker
// scheduling intentionally live above this ISA layer.
extern "C" size_t knowhere_ime_read_vlenb();

extern "C" void knowhere_ime_int8_ip_1x32_k(const int8_t* query,
                                             const int8_t* packed_base,
                                             size_t k32_blocks,
                                             int32_t* scores_32);

extern "C" void knowhere_ime_int8_ip_4x32_k(const int8_t* packed_queries,
                                             const int8_t* packed_base,
                                             size_t k32_blocks,
                                             int32_t* scores_4x32);
