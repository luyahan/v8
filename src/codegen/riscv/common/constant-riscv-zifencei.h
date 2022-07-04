
#ifndef V8_CODEGEN_RISCV_COMMON_CONSTANT_RISCV_ZIFENCEI_H_
#define V8_CODEGEN_RISCV_COMMON_CONSTANT_RISCV_ZIFENCEI_H_

#include "src/codegen/riscv/common/constant-riscv.h"
namespace v8 {
namespace internal {
enum OpcodeRISCVIFENCEI : uint32_t {
  RO_FENCE_I = MISC_MEM | (0b001 << kFunct3Shift),
};
}
}  // namespace v8
#endif