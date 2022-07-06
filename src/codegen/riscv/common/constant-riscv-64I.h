#ifndef V8_CODEGEN_RISCV_COMMON_CONSTANT_RISCV64I_H_
#define V8_CODEGEN_RISCV_COMMON_CONSTANT_RISCV64I_H_

#include "src/codegen/riscv/common/constant-riscv.h"
#include "src/codegen/riscv/common/constant-riscv-32I.h"
namespace v8 {
namespace internal {

enum OpcodeRISCV64I : uint32_t {
  // RV64I Base Instruction Set (in addition to RV32I)
  RO_LWU = LOAD | (0b110 << kFunct3Shift),
  RO_LD = LOAD | (0b011 << kFunct3Shift),
  RO_SD = STORE | (0b011 << kFunct3Shift),
  RO_ADDIW = OP_IMM_32 | (0b000 << kFunct3Shift),
  RO_SLLIW = OP_IMM_32 | (0b001 << kFunct3Shift),
  RO_SRLIW = OP_IMM_32 | (0b101 << kFunct3Shift),
  // RO_SRAIW = OP_IMM_32 | (0b101 << kFunct3Shift), // Same as SRLIW, use func7
  RO_ADDW = OP_32 | (0b000 << kFunct3Shift) | (0b0000000 << kFunct7Shift),
  RO_SUBW = OP_32 | (0b000 << kFunct3Shift) | (0b0100000 << kFunct7Shift),
  RO_SLLW = OP_32 | (0b001 << kFunct3Shift) | (0b0000000 << kFunct7Shift),
  RO_SRLW = OP_32 | (0b101 << kFunct3Shift) | (0b0000000 << kFunct7Shift),
  RO_SRAW = OP_32 | (0b101 << kFunct3Shift) | (0b0100000 << kFunct7Shift),
};
}
}  // namespace v8

#endif // V8_CODEGEN_RISCV_COMMON_CONSTANT_RISCV64I_H_