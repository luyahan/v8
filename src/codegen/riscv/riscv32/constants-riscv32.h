// Copyright 2021 the V8 project authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#ifndef V8_CODEGEN_RISCV32_CONSTANTS_RISCV32_H_
#define V8_CODEGEN_RISCV32_CONSTANTS_RISCV32_H_
#include "src/codegen/riscv/common/constant-riscv.h"
#include "src/codegen/riscv/common/constant-riscv-32I.h"
#include "src/codegen/riscv/common/constant-riscv-a.h"
#include "src/codegen/riscv/common/constant-riscv-m.h"
#include "src/codegen/riscv/common/constant-riscv-c.h"
#include "src/codegen/riscv/common/constant-riscv-d.h"
#include "src/codegen/riscv/common/constant-riscv-f.h"
#include "src/codegen/riscv/common/constant-riscv-v.h"
#include "src/codegen/riscv/common/constant-riscv-zicsr.h"
#include "src/codegen/riscv/common/constant-riscv-zifencei.h"
namespace v8 {
namespace internal {

// Actual value of root register is offset from the root array's start
// to take advantage of negative displacement values.
// TODO(sigurds): Choose best value.
constexpr int kRootRegisterBias = 256;
}  // namespace internal
}  // namespace v8
#endif  // V8_CODEGEN_RISCV32_CONSTANTS_RISCV32_H_
