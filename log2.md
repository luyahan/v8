luyahan@plct-c7:~/v8/v8$ git log HEAD..origin/main --oneline | tee log.txt
475bf460685 Revert "[sandbox] Use a protected pointer to reference Code from IStream"
ae36d6471f8 [sandbox] Use a protected pointer to reference Code from IStream
b67a2f5d905 [libsampler] Remove overzelous dcheck
750f7182fba [liftoff] Merge two implementations of signature checks
e646bf851a7 Update V8 DEPS (trusted)
01a71263b57 Support JCC Erratum mitigation for kX64Cmp and kX64Test
2777b495673 [sandbox] Keep trusted cage base in IsolateData
c6465eaa1e2 Introduce base::FatalOOM
27a78368d46 [turboshaft] Fix IsOpmask() on big endian
4a64c034197 Reland "[ic] Update LoadIC to convert holes only if we've seen one"
9d51880cdc3 [riscv] Use enum for Conditions in base-constants-riscv.h
50a10d046dc Revert "[csa] Add optional insertion index to AddToDictionary"
1d7118b0d2e [bazel] Fix building V8 with ICU
7640cf10859 [turboshaft] DCHECK that all IFs have a matching END_IF
73172d3eb52 [maglev] Fix deadlock while canceling compilation threads
1285ee44a9e [wasm] Check the cached memory for growability
d084010d950 [heap] Fix SimulateNewspaceFull
d105d9b10da [csa] Add optional insertion index to AddToDictionary
52d489f1641 Reland "[maglev][x64] Fix for TryDoubleToUInt32" and "[maglev][arm64] Fix for TryDoubleToUInt32"
6cfd2a028b8 [gm.py] Automatically run 'gcert' if needed
6379b98a877 [liftoff] Use static integer for the canonical sig id
73ae990c0a7 Release TRUSTED_TO_TRUSTED set when releasing MemoryChunk memory
ac2a5b54d8b [turboshaft] Disable front-end mjsunit test with concurrent inlining
ca32978c5ef Update V8 DEPS (trusted)
4f7cd6206d4 Enhance condition to compare 'length' for array [[DefineOwnProperty]]
6202ac15332 [test262] Roll test262
8cd1e89fae9 [sandbox] Move runtime-generated Code objects out of the sandbox
c40d25a064a [builtins] Fix new Set(setIterator) fast path
3ea32638704 Update V8 DEPS (trusted)
37263ad9fe4 Revert "[maglev][x64] Fix for TryDoubleToUInt32"
4781db4ca41 Revert "[maglev][arm64] Fix for TryDoubleToUInt32"
ac76610684a [maglev][arm64] Fix for TryDoubleToUInt32
9f862106401 [maglev][x64] Fix for TryDoubleToUInt32
1b60f3b3f6e [build] Fix reclient detection if gm.py is symlinked
cf6c8f28181 [wasm] Fix deadlock in EstimateCurrentMemoryConsumption
bed95642cb2 [turboshaft][wasm] Stage all official instruction selections
9ee049a251e [wasm-gc] Remove experimental wasm-gc flags from tests
182ebc57f23 [tools] Update gcmole
a765decfd6b [inspector] Track command line API functions with v8::PrimitiveArray
510f8034d48 Fix clang readability issues
3c83488f0b0 Reland "[regexp] Adding Captureless Lookbehinds in Experimental"
23d601dcf4f [gcmole] Make archives timestamp independent
f978b11c09b [test] Bump gcmole shards
630e0d8a0b5 [wasm] Update spec tests
fc91c4ee281 [loong64][mips64] Use typed enum for arch-specific Condition
728df915580 [riscv][wasm][liftoff] Optimize in-bounds atomic operations
bad
fccf5606913 Update V8 DEPS (trusted)
5218c4cf6e9 PPC/s390: [turboshaft] Add skeleton for graph builder from Maglev
e1e9d790534 [revec][wasm][turboshaft] Port wasm revectorization phase to turboshaft, part 1
5bc7b437d72 PPC/s390: fix atomic operations on liftoff
7f48756221e Update V8 DEPS (trusted)
253cdfab5f7 Fix promise chaining for Promise.race to match Promise.any
d3e5c3191fb [wasm][liftoff] Do not emit duplicate safepoints
5d964777d0a [turboshaft][wasm] Fix inlining budget for wasm-gc modules
b34bca075f1 [sandbox] Make InstructionStream a TrustedObject
fce6260dfa9 [gcmole] Update owners
f3308e90c94 [turboshaft][ia32] Instruction Selector part 4
1e6739a10c8 [tools] Update gcmole
a0e80747466 [turboshaft] Add skeleton for graph builder from Maglev
9fb92407592 Reland "[sandbox] Reference Code from InstructionStream via a code pointer"
373edce7728 [loong64][mips64][wasm][liftoff] Optimize in-bounds atomic operations
f23c983f15d [cleanup] Apply clang-tidy cleanups
7f807404771 [turboshaft][wasm] Add missing Word->Smi cast
96582b077ef [loong64][mips64][wasm-gc][liftoff] Use trapping null
8d317401ea0 Revert "[presubmit] Work around cpplint errors after python upgrade"
81758d0b2df Whitespace to test git watcher
bc99a57e788 [turboshaft][ia32] Instruction Selector part 3
bc34b7bc5ad Update V8 DEPS (trusted)
2cbcfaa44da Update V8 DEPS (trusted)
7819e183156 s390: [wasm][liftoff] Optimize in-bounds atomic operations
9cb8f2f41d1 Update V8 DEPS (trusted)
94bfe5ffcb5 [riscv] Implement InstructionAt
ff4d15ea1d5 [set-methods] Ship set methods
f114c716215 [heap] Fix OptimizedPretenuringNestedObjectLiterals test
e69744a58fe [turboshaft][ia32] Instruction Selector part 2
99c9261ab44 Update V8 DEPS (trusted)
7136b7fd2b7 [bazel] Support/Enable Maglev
90fbe41d458 [handles][torque] Use direct handles in generated methods, part 1
8753d9f32fb [maglev] Materialise Float64s as Smis if possible.
bad

1d859728e19 heap: Allocate old pages from the pool
c68d7fb0e8e [gc] Fix two more data races around EstimateCurrentMemoryConsumption
9b8cc2c271c skip Opmask tests on big endian
9f91aacc776 Bug: b/319667336 Test b/ integration
333587ea5fc [test] Suppress ODR violations in asan component builds
6fece1bf292 [wasm][liftoff] Optimize in-bounds atomic operations
977280947c5 [maglev] Use far jumps in CheckNumber generator when debug_code
1c64646491e [heap] Fix crash with MinorMS and --trace-gc-nvp
a845622314a Reland "[handles] Add LIFO check for handle scopes"
d4bf4c7b22b [turboshaft][ia32] Instruction Selector part 1
good
495fdcb8aef [test] Use separate extra_flags for d8
5a36ecf3589 [loong64][codegen] Load trusted pointer table via root register
8f1356bf563 [asm] Add source locations and colour to code comments
3f32f3e9c19 [presubmit] Work around cpplint errors after python upgrade
f6b62870abc [test] Skip test that's not predictable
2d17d914806 [gm.py] Improve handling of 'gn_args' target
0496ecc95ac [tools] Add a gerrit-based merge_to_branch
0964a936082 Update V8 DEPS (trusted)
c59b77476af Revert "[ic] Update LoadIC to convert holes only if we've seen one"
good
g GCC: explicitely cast NEON intrinsics type conversions
54d793a6fca [test262] Roll test262
b81d8c5231f [turboshaft] Unittest for Opmasks
1118bb1ee3e [wasm] Fix race conditions in WasmImportWrapperCache
good

977d72290b6 [factory] Migrate some indirect handles to direct
6e8266b16fc Run `npm audit fix --force` on tools directory
589c9eb924a Update V8 DEPS (trusted)
good
3d107a1d229 [import-attributes] Run test262 import attributes tests
6f871b1e98b [wasm] Remove outdated comment on WasmApiFunctionRef
aa2d8325a81 [wasm] Remove unused parameter on CallRef
0e2a6283384 [handles] Revise checks for direct handles
89930eed40c [wasm] Fix use-after-free in WasmFullDecoder
646b5214213 [ic] Update LoadIC to convert holes only if we've seen one
3065d3d9516 [turboshaft][wasm] Add inline implementation of table.get for funcref
good
efdc9cfc8cf Fix immediate_crash on AIX
389ea9be7d6 [runtime] Drop fast last-property deletion
6f98fbe86a0 [maglev] Fix deopt node printing
8c5bbf85409 Fix --heap-snapshot-on-oom for "ineffective mark-compact"
fe905733c25 [turboshaft] Disabled type assertion for LoadRootRegister
0918f3eafb5 [turboshaft][x64] Make sure Load/Store offset=0 for atomic Loads/Stores
0fdcdfb0662 [turboshaft][arm64] Duplicate some shifted inputs of memory operations
9fc3277c2fb [wasm][builtins] Simplify bounds checks for table access
95b9f932346 Add unit tests to importer
85616782bbd [wasm-gc][liftoff] Trapping null check for array.fill
0322f563983 [turboshaft] Remove the experimental status of some flags
e621e88ed0b Update V8 DEPS (trusted)
052e632c99b [interpreter] Add missing HoleElisionScope for derived ctor body
292cd5bf8c6 [turboshaft][wasm] Run MachineOptimizationReducer in WasmLowering phase
4a1cff34971 Update V8 DEPS (trusted)
3db6fcb66d4 Reland "[sandbox] Assert no trusted space objects are passed into CompareRoots"
3a34091edd0 [interpreter] Save accumulator for derived ctor return value check
8859593594f [api] Add use counters for shipped Wasm features
79d85c3df8d [tagged-ptr] Introduce FLEXIBLE_ARRAY_MEMBER macro
ad7450ad279 Revert "[sandbox] Assert no trusted space objects are passed into CompareRoots"
b4ad5c2effa [sandbox] Assert no trusted space objects are passed into CompareRoots
beeb6c89827 [wasm] Remove feature flags for shipping features
6b4d53e8408 [wasm][jspi] Simplify JS frames detection
66253e1b99a [build] Use a new google_benchmark location to avoid conflicts
6f7a8df6510 [wasm] atomics: Consistent order of errors for oob and misaligned
fd49c470799 [turboshaft][wasm] Add inline implementation of table.get
cb47d844cd5 [torque] Allow aliasing enum entries with @sameEnumValueAs
4c8c3e23d89 [maglev] Fix TypedArray length load to return IntPtr
bd9ce10affd [turboshaft][wasm] Only add phi inputs from reachable inlined blocks
9a54182913d [heap] Move incremental marking counters to GCTracer::Event
3089157cce7 [turboshaft] Framework for unit tests in Turboshaft
ee35421186d [heap] Improve trace-gc output
be27fc2222c Revert "[cleanup] Clean up extra inlined arguments frame"
ae1d91913bd Reland "[heap] Fix OOM in new space allocations"
e5ba85174f1 [cleanup] Clean up extra inlined arguments frame
89318585e28 [riscv][liftoff] Use trapping null
7161638e5ea Update V8 DEPS (trusted)
f05f0efb59f [turboshaft] Fix StructuralOptimizationReducer
c82365ef609 [riscv][wasm] Introduce WasmTrustedInstanceData
e22a4ea457a PPC/s390: [wasm-gc][liftoff] Use trapping null
5c937179556 PPC: fix reverse atomic load operations
e0cd4a26421 [build] Use gm.py in gen-static-roots.py
fb49d000e2f Update V8 DEPS (trusted)
f469cd0b523 Fix missing return in CompareRoot in x64 MacroAssembler
d7e78e0a08b PPC/s390: fix behaviour of immediate_crash
904e75f3505 Revert "[heap] Fix OOM in new space allocations"
8bedb95f32a [wasm] Skip alignment check for single-byte accesses
4a31b449133 [turboshaft] Use a single operation for Smi->Word32 bitcast
60b2956fe0f [maglev] Hoist detached check out of Load/StoreTypedArrayElement
2e671bb0033 [heap] Fix OOM in new space allocations
da0a9c45ac4 heap: Introduce page pool in V8
962b5fef018 Add lldb visualizer support
58b43c4a743 [wasm-gc][liftoff] Use trapping null
2d257c40534 [torque] Emit layout asserts in cc file
c95bcad3535 [loong64][mips64][wasm] Introduce WasmTrustedInstanceData
443adf1aa98 [wasm] Unsandboxify memory start address
2f230ab6888 cppgc: Clarify and check prefinalizer invariant
bf358800a4b Update V8 DEPS (trusted)
63e3c897e84 [turboshaft][arm] InstructionSelector: Enable behind --turboshaft-future
e256dae9ba9 [build] Detect reclient setting in gm.py
058a45d7e42 [wasm] Check for exact alignment for atomic operations at decoding
991dc47ce2b [exceptions] Relax VerifyBuiltinsResult wrt Termination
257ea3da7b9 [maglev] Fix DeoptFrameScope to not copy DeoptFrame
745c3801ddd [runtime] Add CHECK in Factory::ObjectLiteralMapFromCache
43396def577 [reclient] Make reclient work without download_remoteexec_cfg
fa61349c13b [objects] avoid overflow in midpoint calculation
edffd8e8b38 [wasm] Unsandboxify globals start
c3a84c3b553 [bazel] Add v8_enable_external_code_space
ff9dc695ffc [sandbox] Mark some trusted objects as allowed LO space objects
56b16eaf805 [sandbox] add a README.md for the sandbox
26c82937850 [maglev] Disable hoisting of OSR value phi untagging
8baf82c45a5 [turboshaft][arm64] Add missing ShiftOutZeros covering optimization
616af7ff7d7 [turboshaft] Optimize instructions generated for LoadFieldByIndex
09f50a88257 Revert "[api] Always clear internal exceptions on exit"
78dd4b31847 [maglev] Fix allocation folding in derived constructors
d8fd81812d5 [maglev] Add a Uint32Constant
7af6f795ff1 [maglev] Cache TypedArray length loads
0b5aabcd682 Revert "[wasm] Unsandboxify fields of WasmTrustedInstanceData"
d54643539ea [maglev] Fix polymorphic double field missing case.
f12d68db73f [static-roots] Revert accidental change to gen-static-roots.py
b2d9f9c6122 Update V8 DEPS (trusted)
643f50d139d Update V8 DEPS (trusted)
ef5c9efdf60 Update V8 DEPS (trusted)
c27b87c329c [wasm] Unsandboxify fields of WasmTrustedInstanceData
1afbc88750d [wasm][asm] Handle termination on asm entry
6aaf8e48184 Update V8 DEPS (trusted)
e0e454f06d4 [intl] Fix DisplayNames tests
978989e7ec9 [interpreter] Fix derived constructor return value check
fe3eb277ab1 PPC/s390: [sandbox] Reference Code from OSR feedback vector slots via its wrapper
d4bd2a3123a [maglev] Peephole optimise shifts by constant
21fa286b4e9 Update V8 DEPS (trusted)
db5660fe780 [maglev][x86] More efficient TryDoubleTo(U)Int32
d3067c7624c [maglev] Don't register GetUint32ElementIndex as uint32 phi use
67891bd05fc [maglev] re-enable Maglev on Android 32-bit future
4fa7784b10b [sandbox] Reference Code from OSR feedback vector slots via its wrapper
96cf03108a5 [compiler] Avoid materialising a HeapNumber for constant doubles
0d2a19cc251 Update V8 DEPS (trusted)
87d1d509d26 Add histogram for V8 Snapshot Decompression Time
80fb7673eb2 Reland "[iterator-helpers] Ship iterator helpers"
4eee7ba62a9 PPC/s390: [wasm] Introduce WasmTrustedInstanceData
5df830bd860 Update V8 DEPS (trusted)
7ffecf3b545 PPC/s390: [sandbox] Reference Code from FeedbackVector via code pointer
f4b3f6eb459 [compiler] support isolate compilation cache in CompileFunction()
59acab802a3 [wasm] Introduce WasmTrustedInstanceData
8cf17a14a78 [sandbox] Reference Code from FeedbackVector via code pointer
7e5399e8001 [sandbox] Improve stack overflow detection in crash filter
cbe5b067a3d [tools] Fix roll_merge_gerrit httplib2 issue
51aac5b5cb0 [compiler] Explicitly allow racy heap number reads
ae862c129c5 Tweak the implementation of the "soft" abort mode
5e1afae87be [infra] Get google_benchmark from DEPS
a654e27b50f [riscv] Optimize macroassembler with B extension
acbfa775ae2 [wasm] Move exception reachability analysis to the decoder
c7de69c8d62 Update V8 DEPS (trusted)
2c22471aca1 Enable bugprone-unique-ptr-array-mismatch clang-tidy check
f3e0190df00 Enable google-default-arguments clang-tidy check
194031388fe [static-roots] Supporting pass an argument for job count
f40b2179463 Revert "[handles] Add LIFO check for handle scopes"
90fd8c27e75 Update V8 DEPS (trusted)
f47af5e5df5 [sandbox] Move BytecodeArray::handler_table out of the sandbox
c3cb7f0cf05 Reland "[maglev] Bail early when we know a smi check must fail"
8e85f105f5d [sandbox] Implement basic ProtectedPointer support
3854feb3709 [maglev] Fix hoisting phi untagging and re-enable it
97a0ca2ac78 [maglev] Clear latest checkpoint after deopt frame scope
aae8ec28b2e [sandbox] Introduce CodeEntrypointTag
0c7d3813125 [handles] Add LIFO check for handle scopes
0a6d1dbe1b5 Update V8 DEPS (trusted)
0a195acabff Update V8 DEPS (trusted)
febee79c14b [test262] Roll test262
34dd7ec8a72 [test262] Exclude features.txt from git history based sync
8c9e8109ccc [cleanup] Clang Tidy: avoid flusing buffer on newlines
e8f2feb2266 [maglev] Disable hoisting of OSR value phi untagging
09a9d58971f [ic] Bug fix for invalidity validity cell
af9b649157c [json] Stringify: Handle holey arrays on fast path if possible
3acf703f7d8 Update V8 DEPS (trusted)
53c1c1e0f2c Update V8 DEPS (trusted)
7c0efbbe1fc Update V8 DEPS (trusted)
5ad66e9b9e0 Revert "[iterator-helpers] Ship iterator helpers"
ee03a511db0 [iterator-helpers] Ship iterator helpers
6219adfa94f Update V8 DEPS (trusted)
02951b84690 Update V8 DEPS (trusted)
56a4c6f9120 Update V8 DEPS (trusted)
970c2bf28dd Update V8 DEPS (trusted)
c9318228886 Update V8 DEPS (trusted)
87eb563dbc3 Update V8 DEPS (trusted)
luyahan@plct-c7:~/v8/v8$ 
