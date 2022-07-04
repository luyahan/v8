#ifndef V8_CODEGEN_RISCV_COMMON_ASSEMBLER_ZIFENCEI_H_
#define V8_CODEGEN_RISCV_COMMON_ASSEMBLER_ZIFENCEI_H_
#include "src/codegen/assembler.h"
#include "src/codegen/riscv/common/constant-riscv32I.h"
#include "src/codegen/riscv/common/register-riscv.h"
#include "src/codegen/riscv/common/assembler-riscv.h"

namespace v8 {
namespace internal {
class AssemblerRISCVZifencei : public AssemblerRiscvBase {
public:
    void fence_i();
};
}
}
#endif