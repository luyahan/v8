#include "src/codegen/assembler.h"
#include "src/codegen/riscv/common/constant-riscv-m.h"
#include "src/codegen/riscv/common/register-riscv.h"
#include "src/codegen/riscv/common/base-assembler-riscv.h"
#ifndef V8_CODEGEN_RISCV_COMMON_ASSEMBLER_RISCVM_H_
#define V8_CODEGEN_RISCV_COMMON_ASSEMBLER_RISCVM_H_

namespace v8 {
namespace internal {
class AssemblerRISCVM : public AssemblerRiscvBase {
  // RV32M Standard Extension
public:
  void mul(Register rd, Register rs1, Register rs2);
  void mulh(Register rd, Register rs1, Register rs2);
  void mulhsu(Register rd, Register rs1, Register rs2);
  void mulhu(Register rd, Register rs1, Register rs2);
  void div(Register rd, Register rs1, Register rs2);
  void divu(Register rd, Register rs1, Register rs2);
  void rem(Register rd, Register rs1, Register rs2);
  void remu(Register rd, Register rs1, Register rs2);
#ifdef V8_TARGET_ARCH_RISCV64
  // RV64M Standard Extension (in addition to RV32M)
  void mulw(Register rd, Register rs1, Register rs2);
  void divw(Register rd, Register rs1, Register rs2);
  void divuw(Register rd, Register rs1, Register rs2);
  void remw(Register rd, Register rs1, Register rs2);
  void remuw(Register rd, Register rs1, Register rs2);
#endif
};
}
}
#endif