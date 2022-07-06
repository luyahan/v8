#include "src/codegen/assembler.h"
#include "src/codegen/riscv/common/constant-riscv-64I.h"
#include "src/codegen/riscv/common/extension-riscv-32I.h"
#include "src/codegen/riscv/common/register-riscv.h"
#include "src/codegen/riscv/common/base-assembler-riscv.h"

#ifndef V8_CODEGEN_RISCV_COMMON_ASSEMBLER_RISCV64I_H_
#define V8_CODEGEN_RISCV_COMMON_ASSEMBLER_RISCV64I_H_

namespace v8 {
namespace internal {
class AssemblerRISCV64I : public AssemblerRISCV32I {
public:
  void lwu(Register rd, Register rs1, int16_t imm12);
  void ld(Register rd, Register rs1, int16_t imm12);
  void sd(Register source, Register base, int16_t imm12);
  void addiw(Register rd, Register rs1, int16_t imm12);
  void slliw(Register rd, Register rs1, uint8_t shamt);
  void srliw(Register rd, Register rs1, uint8_t shamt);
  void sraiw(Register rd, Register rs1, uint8_t shamt);
  void addw(Register rd, Register rs1, Register rs2);
  void subw(Register rd, Register rs1, Register rs2);
  void sllw(Register rd, Register rs1, Register rs2);
  void srlw(Register rd, Register rs1, Register rs2);
  void sraw(Register rd, Register rs1, Register rs2);
  void negw(Register rd, Register rs) { subw(rd, zero_reg, rs); }
  void sext_w(Register rd, Register rs) { addiw(rd, rs, 0); }
  static bool IsAddiw(Instr instr);
  static bool IsLd(Instr instr);
  static int LdOffset(Instr instr);
};
}
}
#endif