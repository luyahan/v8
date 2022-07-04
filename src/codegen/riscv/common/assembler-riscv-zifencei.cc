#include "src/codegen/riscv/common/assembler-riscv-zifencei.h"
#include "src/codegen/riscv/common/assembler-riscv.h"


namespace v8 {
namespace internal {

void AssemblerRISCVZifencei::fence_i() {
  GenInstrI(0b001, MISC_MEM, ToRegister(0), ToRegister(0), 0);
}
}
}