8f4f4573ca5 [riscv] Optimize Overflow check
c0fa2053e85 [riscv] Lower maximal code range size on riscv32 (2GB -> 256MB)
7d9d42fce0c [riscv] Optimize addi and signextend into addiw
08ec86ad3f1 [riscv][sandbox] Disallow implicit unchecked downcasts to trusted
b5bbc4cd23c [riscv][liftoff] Block trampoline pool in OOL stack frame setup
3b8bd6777fb [highway] fix compilation on riscv64
cbd055eb93b [riscv][maglev] Mark test as failing with pointer compression
792ce35f2cd [riscv][wasm] Reverse order of spilled parameters in frame setup
eac9239e181 [riscv] Allow trampoline blocking to generate code in jump table tests
7b054f5c5ed [riscv][turboshaft] Direct call for known functions
50c3402e588 [riscv] Fix alignment of jump table entries in assembler tests
da0fbfe7284 [riscv][maglev] Fix compilation
d1efe21cd2a [riscv] Handle indirect pointer slots when recording writes
c91339120e5 [riscv] Clean up MacroAssembler::StoreReturnAddressAndCall
8bf522c1d57 [riscv] Fix xnor simulator and test.
8fa34c08700 [riscv] Remove broken optimization in i8x16ReplaceLane
3edf0312e95 [riscv] Restore status registers after tests
8910b87ee1e [riscv] Fail in the simulator if the vector unit wasn't initialized
773983ad35e [riscv] Fix load-transforms to setup the vector unit first
6d3e1b14613 [riscv] Fix duplicated comment
a110c905b26 [riscv] Improve ifdef guards.
66acb08de91 [riscv] Fix typo introduced in 38819396.
aec9ff76444 [riscv] Don't use kSimd128RegZero in the code-generator
389d18c4205 [riscv] Avoid unnecessary moves
1c52c87ee86 [riscv] Use register constraints for I8x16Shuffle
501ea45eccd [riscv] Avoid temp and unique registers for ExtAddPairwise
8955dd8f9c1 [riscv] Remove register uniqueness constraints for some instructions
e3434c65ce6 [riscv] Avoid unique register in VisitRRIR
8e296198e46 [riscv] Move forward declarations of Set{Hi20|Lo12}Offset
b9bec749cd6 [riscv][wasm][growable-stacks] Record missing safepoint entry
cee7d98f955 [riscv][wasm][jspi][sandbox] Avoid writes to StackMemory from sandboxed code
0a62f7ea646 [riscv] Optimize Change[Truncate] and Change[SignExtend] IR emit.
7cff943adef [riscv] Implement register constraints for I32x4DotI8x16I7x16AddS
45dfe526c44 [riscv] Implement more register constraints
33ecfd25716 [riscv] Implement register constraints for more operations
5e4c84d3e18 [riscv] Add register constraints
ccde7828956 [riscv] Optimize emit of sext.w when CompareZero/WordShl/Word32Shr/Word32Sar
3f7ae316feb [riscv] Optimize SignExtend Opcode emit
12c1194cd0a [riscv] Delete unnecessary sign extend after And32/Or32/Xor32
e3529d09216 [riscv] Fix test expectations for floating point operations
d3c0a183e00 [riscv] Implement 'PatchInHeapNumberRequest'
1f1a8e32610 [riscv] Revert change-6605718
f0d3b70fb57 [riscv] Fix Smi to Word bitcast
8981e6aae4f [riscv][turbolev] Implement Math.sqrt turbolev
5cd07b34914 [riscv] Avoid unnecessary register move in SmiToInt32(dst, src)
d0a354b9ef7 [riscv] risc-v] Use sign-extension (via ) to replace Sll32
8c7f68402ca [riscv] Remove the zicond optimization in builtins
60a7a31d70c [riscv][builtins] Additional checks when computing baseline osr offsets
ad5254e63eb [riscv][simulator][arm64] Add missing ProbeMemory calls
e6c8095caaf [riscv] Use `Emit(...)` instead of `this->Emit(...)`
37a1a7f3f05 [riscv] Remove incorrect debug check in riscv32
025b8cb883f [riscv] Remove g_thread_in_wasm_code flag
181cba016b3 [riscv] Delete Unnecessary margin in liftoff
cd18df9b6ce [riscv] Remove dead code and unused instructions
be45c08e149 [riscv] Use lane-size bits in opcodes
757c51f3939 [riscv] Encode element width in opcode
f9478626c09 [riscv] Use C++ casts instead of C casts
81c589cf50d [riscv] Fix typo (SPECAIL -> SPECIAL)
a5c183c88f7 [riscv] Use auipc in ConstantPool Prologue
0e968773e70 [riscv] Refactor lane-size encoding
c5b8598ed96 [riscv] Move bitmask to the code generator
976de813525 [riscv] Implement protected_{load|store}_pc
3d0a73103b9 [riscv][liftoff] Use safepoint pc after a call
e1c93523b5e [riscv] Move ExtMul{Low|High}{S|U} to code generator
9991bda6399 [riscv] Merge ExtAddPairwise arch opcodes
2f17437e8d2 [riscv] Move ExtPairwise functions
19a0f69f4c4 [riscv][wasm][shared] Implement pause instruction
c04c9dded21 [riscv] Add support for Float64Ieee754Binary
bc42c1b9f78 [riscv][wasm][growable-stacks] Call wasm builtin through jump table
f52ba949d0e [riscv] Remove BIG-ENDIAN special casing
3b25013317a [riscv] Fix compilation
e01c1a9108e [riscv] Move Dot logic to code generator
36481b74416 [riscv] Move RoundingAverageU logic to code generator
d4ad0bc2459 [riscv] Move the logic of Simd convert functions to the code generator
b2cef6188af [riscv] Merge the F32x4{Min|Max} and F64x2{Min|Max} logic
cbb4b397f5d [riscv] Move F32x4{Min|Max} and F64x2{Min|Max} to code generator
497fc7a9315 [riscv] Block the constant pool when blocking the trampoline pool
afbc666fb94 [riscv] Move S128AndNot logic to code generator
57c11826caf [riscv] Use BlockTrampolinePoolScope in more places
144c142450d [riscv] Fix shared-everything/atomic-instructions case failed in pointer compression mode.
ff614c2a206 [riscv] Fix return value when deoptimizing after fast api call
de65a5245b7 [riscv] Mark compiler/fast-api-deopt/* tests as failing
6e602c22ccf [riscv] Revert check trampoline before emit constant pool.
45969631a0c [riscv] Remove debug output in simulator
fb5e968c859 [riscv] Merge the F32x4 and F64x2 comparison code
9588aaf1c6f [riscv] Fix build error about undefined symbol
c2359eb6a62 [riscv] Move F64x2 comp functions to code generator
1142c34d606 [riscv] Move F32x4 comp functions to code generator
ba2fa8f1739 [riscv] Add RwxMemoryWriteScope in Deoptimizer::PatchToJump
66e44632c7f [riscv][wasm][shared] struct/array.atomic.cmpxchg for references
9d0d393d659 [riscv][wasm][shared] Fix endianness in atomic ops
e383e898674 [riscv][deoptimizer][wasm] Enable wasm deopt tests
2b032687f56 [riscv] Remove rare, but broken optimization: auipc; jalr -> jal; nop
3ef9d4cc32d [riscv] Avoid most jumps around constant pools
2c6618f2d92 [riscv] Use pc_offset_for_safepoint instead of blocking trampolines
cb3c0f8d7f1 [riscv] Remove some dead code and comments from assemblers
057cfd32061 [riscv] Clear constant pools when aborting RegExp compilation
8ac81b9bb62 [riscv] Use constant pool size as block margin when emitting it
e9d18d55499 [riscv][wasm] Force emit constant pool entries in jump table test
4837b6f75ac [riscv] Fix spelling of Brachlong to BranchLong
037bb6653d4 [riscv][maglev] Add some peephole optimisations
ac15344a139 [riscv] Use byte-sized margin for trampoline pool checks
909ae92a695 [riscv] [wasm][sandbox] Avoid a trusted write in a JSPI builtin
394a8053b59 [riscv] Check trampoline before Constant pool in Release mode
7ca89feba16 [riscv] Fix incorrect sew() implementation
5c5dad4b1a1 Fix riscv64 simulator compilation on arm64
e3617294446 [riscv][maglev] Simple truncation pass
4b8aa8c8f77 [riscv][wasm][jspi] Move suspender object to trusted space
9656c3fbe24 [riscv] Propagate canonical NaNs
75db5c88d53 [riscv][wasm][shared] Implement struct/array.atomic.rmw.xchg
bbaae8e3616 Reland "[riscv] Fix Check failed in bind_to"
25f05096f5c [riscv] Optimize Comparezero
31f28b9d61b [riscv][wasm] Wasm code coverage: Support Liftoff
eb2765b00f8 [riscv] Implement non-canonical NaNs fadds in turbofan
d905e13e2ab [riscv][maglev][turboshaft] Fix more issues with HoleyFloat64 conversions
bf877f55ea4 [riscv] Adjust TemporaryRegisterScope to release kMaglevFlagsRegister quickly
9bd69ceadeb [riscv][turboshaft] Propagate non-canonical NaNs
2d2a176c9cd [riscv] improve calls/jumps to avoid RAS pollution
6c093feb492 [riscv] Fix add/sub overflow failed in pointer compression mode
263928e0faa [riscv] Implement JumpIfObjectType
89719bc239f [riscv][maglev] Improve StringCharCodeOrCodePointAt to use sh1add instruction on Zba hardware
ec2f506f97d [riscv][sandbox] Make sure we have a valid dispatch handle in optimized code
365fbc16c96 [riscv][turbofan] Remove InstructionSelectorAdapter
c626500c4bc Revert "[riscv] Fix Check failed in bind_to"
0b94a9fd23b [leaptiering] Fix BaselineOutOfLinePrologue builtin
fdb5de2c741 [riscv] Fix Check failed in bind_to
32f0ca97c3b [riscv][compiler] Handle deopt in the fast API
ea6e67b53b5 [riscv] Fix unittests failed about Uint32toUint64
05d85d73ee8 [riscv][wasm][shared] Implement array.atomic.set
c8312bbf9b5 [riscv][turbofan] Inline last few helpers from InstructionSelectorAdapter
b5ea8809e9e [riscv] Update MASM's GenSwitchTable and Switch to reduce code duplication
7cc4e8d397d [riscv] Fix AtomicStoreTaggedField use incorrect rs1 and rs2
5617e8223db [riscv] Fix scratch use
d8b0593eec8 [riscv][turbofan] Replace input_at in riscv instruction selector
29f4f230299 [riscv][wasm][shared] Implement struct.atomic.set for tagged fields
377443b16f9 [riscv32] Add extension-riscv-zfh.cc to build.gn
c7a10bdfd25 [riscv] Add extension zfh assembler
d5a42f3d881 [riscv][maglev] Monomorphise on seq one-byte strings
745b4ec4950 [riscv][wasm][shared] Implement struct.atomic.get for reference fields
e18eaf32720 [riscv][wasm][shared] Implement struct.atomic.get_[s|u]
eed6daba00c [riscv][wasm][growable-stacks] Increase stack limit margin
baec1ff7e73 [riscv] Load JS dispatch table from isolate.
9792d4fe887 [riscv] Fix typo of __riscv_zicond
495e5d6956b [wasm] Disable wasm deoptimizations on all unsupported platforms
feda5e190b9 [riscv] Fix jumptable segment fault
6a6701267fc [riscv] Fix segment fault when jit_allocation is nullptr
b7958af4e5f [riscv][csa] Support indexed loads via kRootRegister
7223a7e0a2f [riscv] Fix Segmentation fault in WritableRelocInfo::apply
bd0585f563b [riscv] fix scratch registers usage in OptimizeCodeOrTailCallOptimizedCodeSlot
f9db6511a10 [riscv]Reland [contexts] Add ContextCells
cbacf47a60f [riscv] Increase usage of the MacroAssembler's wrapper functions
cef18020106 [riscv][maglev|turbolev] Constant-folding around TypedArrays loads and stores
f2092a03b05 [riscv] Optimize RiscvCmpD/S code gen
b7f5523e6a8 [riscv] Fix float comparison flags and Implement simulator FP handling
1441665e0d8 [riscv] Fix the RISC-V build.
8f773cc37f4 [riscv][wasm][jspi] Remove WasmContinuationObjects
a131ece4715 [riscv] Replace t2 with t6 in RISC-V scratch registers to avoid Maglev scratch conflicts
fbdd0af0132 [riscv] Implement VisitUnaligned
e45b9f1fa01 [riscv] Port RegisterAllocator in builtins
02bf583aa3c [riscv] Optimize MulOverflow32 by moving sign-extension to codegen
d2dd267ea29 [riscv][wasm][growable-stacks] Define a safe point after stack grow event
9edab3eb9ed [riscv] Define use_aliases by default
8703b68a17a [riscv32][turbofan] Inline Adapter's Atomic views into instruction
3aec37351a0 [riscv][turbofan] Inline Adapter's Atomic views into instruction selectors
96186442998 [riscv]Skip flush-denormals tests
736c7bbbf90 [riscv] more scratches for AssertSmiOrHeapObjectInMainCompressionCage
d5838059fb2 [riscv][wasm][jspi] Validate the in-sandbox chain of stacks
8d0cd511692 [riscv][wasm][jspi] Run the unwinder on the central stack
0789383ea82 [riscv] Fix kWasmTrapHandlerFaultAddressRegister in uc_mcontext
610acbb885f [riscv] Added --use-aliases flag
facca4b99ff [riscv] Use t2/t4 in Unaligned Load/Store
53343a5fa79 [riscv][turbofan] Inline Adapter's DeoptimizeView into instruction selectors
f663261a71b [riscv][wasm][jspi] Remove jump buffer external pointer
dbf06536fc4 [riscv][cppgc][heap] Scan simulator stack and registers
30ec825beb1 [riscv] optimise type conversions
096fd927cd4 [riscv][wasm][jspi] Validate the in-sandbox chain of stacks
d939dffa73e [riscv] Port some patch about v8_enable_external_code_space and sandbox
8a9773d61db [riscv][regalloc] Add DCHECK Special Vector register
7454a3646b7 [riscv] Port JSPI to riscv32
03530757077 [riscv] Optimise mulOverflow32
bd3521f0f0a [riscv][turbofan] Inline Adapter's ConstantView into instruction selectors
7ff079b70c2 [riscv][turbofan] Untemplatize riscv instruction selector
8cb3fbc8f5e [riscv][maglev] Faster NewConsStringMap
6724dc58005 [riscv] Optimize the use of temporary registers
dede3641af8 [riscv] remove some unused maglev code
5283c8f59cb [riscv][maglev] better Return::GenerateCode
f6a824b9fb4 [sandbox] Port "Ensure we only OSR to osr code"
9cfdbe98ad1 [riscv] protect MacroAssembler::ByteSwap/UnalignedFLoadHelper from lack of scratch registers
caf23a3f3eb [riscv][maglev] replace wrong Branch instruction by Call
392ef11d9f9 [leaptiering][riscv] Port leaptiering  to riscv32
4d24761fae4 [riscv][leaptiering] Enable leaptiering support
e9e27efc592 [riscv] Support int f(double) builtins in simulators
b6bad891389 [riscv] Fix Debug check failed: is_int12(lo12).
b8ffcca4835 [riscv][maglev] Custom handling for TypedArray length loading
a173aac0492 [riscv] Fix DEBUG build
177d9a233bf [riscv] Fix invaliad trampoline pos
5c1dc9b477b [riscv] Refactor  set target address code
