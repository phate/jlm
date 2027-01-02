/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_MLIR_TESTRVSDGS_HPP
#define JLM_MLIR_TESTRVSDGS_HPP

#include <jlm/llvm/TestRvsdgs.hpp>

namespace jlm::mlir
{

/** \brief LoadNonVolatileTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   uint32_t f(uint32_t * p)
 *   {
 *     return *p;
 *   }
 * \endcode
 *
 * It uses a single memory state and no I/O state.
 *
 * \see LoadVolatileTest
 */
class LoadNonVolatileTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * load;
};

/** \brief LoadVolatileTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   uint32_t f(uint32_t * p)
 *   {
 *     return * volatile p;
 *   }
 * \endcode
 *
 * In contrast to the non-volatile case, the load requires an I/O state that
 * sequentializes it with respect to other volatile memory accesses.
 *
 * \see LoadNonVolatileTest
 */
class LoadVolatileTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * load;
};

/** \brief StoreNonVolatileTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   void f(uint32_t * p, uint32_t v)
 *   {
 *     *p = v;
 *   }
 * \endcode
 *
 * It uses a single memory state and no I/O state.
 *
 * \see StoreVolatileTest
 */
class StoreNonVolatileTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * store;
};

/** \brief StoreVolatileTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   void f(uint32_t * p, uint32_t v)
 *   {
 *     * volatile p = v;
 *   }
 * \endcode
 *
 * In contrast to the non-volatile case, the store requires an I/O state that
 * sequentializes it with respect to other volatile memory accesses.
 *
 * \see StoreNonVolatileTest
 */
class StoreVolatileTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * store;
};

/** \brief MemoryHoistBarrierTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   uint32_t f(uint32_t * p)
 *   {
 *     return *p;
 *   }
 * \endcode
 *
 * The load's address is routed through a
 * \ref jlm::llvm::MemoryHoistBarrierOperation together with an I/O state.
 */
class MemoryHoistBarrierTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * memoryHoistBarrier;
};

/** \brief MemcpyVolatileTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   void f(char * dst, char * src)
 *   {
 *     volatile memcpy(dst, src, 16);
 *   }
 * \endcode
 *
 * In contrast to the non-volatile memcpys of \ref jlm::llvm::MemcpyTest, this requires an I/O
 * state that sequentializes the copy against other volatile accesses, which is the op's only
 * distinguishing feature and the only difference in how it is converted.
 *
 * \see jlm::llvm::MemcpyTest
 */
class MemcpyVolatileTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * memcpy;
};

/** \brief IntegerConversionTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   int32_t f(int32_t p)
 *   {
 *     return (int32_t)(int64_t)p;
 *   }
 * \endcode
 *
 * The sign extension widens the 32-bit argument to 64 bits, which is what makes it a real
 * conversion instead of a no-op, and the truncation narrows it back. Both operations are
 * chained so that the conversion is reachable from the lambda result.
 */
class IntegerConversionTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * sext;

  jlm::rvsdg::SimpleNode * trunc;
};

/** \brief PtrToIntTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   int64_t f(void * p)
 *   {
 *     return (int64_t) p + (int64_t)(int32_t) p;
 *   }
 * \endcode
 *
 * The pointer is converted to both 64 and 32 bits.
 *
 * \see jlm::llvm::Bits2PtrTest
 */
class PtrToIntTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * ptrToIntNarrow;

  jlm::rvsdg::SimpleNode * ptrToIntWide;
};

/** \brief FloatBinaryTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   void f(double a, double b, double * r1, double * r2, double * r3)
 *   {
 *     double s = a + b;
 *     double d = a - b;
 *     double m = a * b;
 *     double q = s / d;
 *     double r = m % s;
 *     *r1 = s + d;
 *     *r2 = m + q;
 *     *r3 = *r2 + r;
 *   }
 * \endcode
 *
 * All five \ref jlm::llvm::fpop values go through the same converter branch, so they are exercised
 * together. The lambda returns three of the values so that every binary operation is directly
 * reachable from a lambda result.
 *
 * \see FloatConversionTest
 */
class FloatBinaryTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;
};

/** \brief FloatConversionTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   double f(double a, float b, int64_t i)
 *   {
 *     double e = (double)b;   // floating point extension
 *     double n = -(e * 2.0);  // negation of a product with a floating point constant
 *     double t = (double)i;   // signed int to floating point
 *     double q = a * a + t;   // fused multiply-add
 *     return n + t, t + q;    // two results
 *   }
 * \endcode
 *
 * In contrast to the \ref FloatBinaryTest, every operation here takes its own branch in both
 * converters: a floating point constant, negation, floating point extension, signed conversion
 * and the multiply-add intrinsic.
 *
 * \see FloatBinaryTest
 */
class FloatConversionTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;
};

/** \brief ComparisonTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   int32_t f(double a, double b, int32_t * x, int32_t * y)
 *   {
 *     int32_t p = (a < b) ? 1 : 0;
 *     int32_t q = (x < y) ? 1 : 0;   // signed form, kept for the import contract
 *     int32_t r = (x >= y) ? 1 : 0;  // unsigned form, what C pointer compares lower to
 *     return p, q, r;
 *   }
 * \endcode
 *
 * It combines a floating point comparison, a pointer comparison in both signednesses and the
 * selects that consume their results. No comparison is covered by any other roundtrip graph.
 */
class ComparisonTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * fcmp;

  jlm::rvsdg::SimpleNode * ptrcmp;
};

/** \brief IOBarrierTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   uint32_t f(uint32_t x)
 *   {
 *     opaque(); // performs an externally visible side-effect
 *     return x + 1;
 *   }
 * \endcode
 *
 * The barrier sequentializes the addition after the side-effect by routing the operand through it.
 * The I/O state that carries the dependency is threaded through the lambda. Since this operation
 * has no LLVM counterpart it is only defined by the RVSDG, so it needs a graph of its own.
 *
 * \see StoreVolatileTest
 */
class IOBarrierTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * barrier;

  jlm::rvsdg::SimpleNode * add;
};

/** \brief ConstantDeltaTest class
 *
 * This class sets up an RVSDG representing the following declarations:
 *
 * \code{.c}
 *   __attribute__((section("mysection"))) int mutableGlobal = 1;
 *   __attribute__((section("mysection"))) const int constantGlobal = 1;
 * \endcode
 *
 * Both carry a section name, which distinguishes them from the deltas in the other graphs, and
 * only the second one is marked constant. Both attributes take part in the operation's equality.
 *
 * \see jlm::llvm::DeltaTest1
 */
class ConstantDeltaTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::DeltaNode * mutableDelta;

  jlm::rvsdg::DeltaNode * constantDelta;
};

/** \brief DeltaAlignmentTest class
 *
 * This class sets up an RVSDG representing the following declarations:
 *
 * \code{.c}
 *   __attribute__((aligned(16))) int narrowGlobal = 1;
 *   __attribute__((aligned(64))) int wideGlobal = 1;
 * \endcode
 *
 * We use alignments other than the default of 4, which is for all other deltas.
 *
 * \see ConstantDeltaTest
 */
class DeltaAlignmentTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::DeltaNode * narrowDelta;

  jlm::rvsdg::DeltaNode * wideDelta;
};

/** \brief GlobalArrayTest class
 *
 * This class sets up an RVSDG representing the following declarations:
 *
 * \code{.c}
 *   uint32_t initArray[2] = { 1, 2 };
 *   uint32_t zeroArray[2] = { 0, 0 };
 * \endcode
 *
 * The first array is initialized element-wise and the second one is zero-initialized, so each is
 * built by a different operation. Both are held in a delta to give them static storage duration.
 */
class GlobalArrayTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::DeltaNode * initDelta;

  jlm::rvsdg::DeltaNode * zeroDelta;

  jlm::rvsdg::SimpleNode * constantDataArray;

  jlm::rvsdg::SimpleNode * constantAggregateZero;
};

/** \brief ConstantDataVectorTest class
 *
 * Sets up two deltas holding the constant \c {1, 2, 3, 4} as a
 * \ref jlm::llvm::ConstantDataVectorOperation, one over a fixed vector type.
 */
class ConstantDataVectorTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::DeltaNode * fixedDelta;

  jlm::rvsdg::DeltaNode * scalableDelta;

  jlm::rvsdg::SimpleNode * fixedVector;

  jlm::rvsdg::SimpleNode * scalableVector;
};

/** \brief VectorOperationTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   typedef uint32_t uint32x4 __attribute__((__vector_size__(16)));
 *   uint32x4 f(uint32x4 a, uint32x4 b)
 *   {
 *     uint32x4 equality = (a == b);
 *     return equality, equality[0];
 *   }
 * \endcode
 *
 * \see ConstantDataVectorTest
 */
class VectorOperationTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * compare;

  jlm::rvsdg::SimpleNode * signExtend;

  jlm::rvsdg::SimpleNode * extractElement;
};

/** \brief VectorBitCastTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   typedef int64_t int64x2 __attribute__((__vector_size__(16)));
 *   typedef int32_t int32x2 __attribute__((__vector_size__(8)));
 *   typedef int32_t int32x4 __attribute__((__vector_size__(16)));
 *   int32x4 f(int64x2 v, int32x2 w)
 *   {
 *     return (int32x4) v, (int64_t) w;
 *   }
 * \endcode
 *
 * The casts are the two bitcast forms with a vector operand the c-tests use: vector to vector of
 * the same total width, and vector to scalar. The bit operand cases of the converters rewrite
 * those to extension and truncation, so only a bitcast with a vector operand survives as an
 * \ref jlm::llvm::BitCastOperation on both sides.
 *
 * \see VectorOperationTest
 */
class VectorBitCastTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * split;

  jlm::rvsdg::SimpleNode * combine;
};

/** \brief ConstantStructTest class
 *
 * This class sets up an RVSDG representing the following declarations:
 *
 * \code{.c}
 *   struct myStruct { int32_t first; void * second; } myConstantStruct = { 1, 0 };
 *   struct { int32_t first; int32_t second; } myLiteralStruct = { 1, 2 };
 * \endcode
 *
 * Both are built by \ref jlm::llvm::ConstantStructOperation, so the only difference between them is
 * the struct type's kind: the first is identified and carries a name, the second is literal. Both
 * kinds round-trip through an `LLVMStructType`, and the two kinds compare equal to each other on
 * element count and element types alone, so having one of each is what catches a struct that
 * round-trips back as the wrong kind.
 */
class ConstantStructTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::DeltaNode * identifiedDelta;

  jlm::rvsdg::DeltaNode * literalDelta;

  jlm::rvsdg::SimpleNode * identifiedStruct;

  jlm::rvsdg::SimpleNode * literalStruct;
};

/** \brief MatchAlternativesTest class
 *
 * This class sets up an RVSDG representing the dispatch of the following function:
 *
 * \code{.c}
 *   int32_t f(int32_t x)
 *   {
 *     switch (x) {
 *       case 0:
 *       case 1:
 *         return 1;
 *       default:
 *         return 0;
 *     }
 *   }
 * \endcode
 *
 * The lambda returns the switch's control value rather than lowering the arms: cases 0 and 1
 * select alternative 0, the default alternative 1, as the lowered switch produces. The MLIR match
 * op carries one rule per matched value plus the default, so the two cases sharing a destination
 * come back as three rules over two distinct destinations — counting rules instead of destinations
 * widens the control type from 2 to 3, which is what this graph catches.
 */
class MatchAlternativesTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::Node * match;
};

/** \brief ExtractValueTest class
 *
 * This class sets up an RVSDG with two int32_t globals:
 *
 * \code{.c}
 *   struct point { int32_t x; int32_t y; };
 *   int32_t y  = ((struct point) { 1, 2 }).y;
 *   int32_t py = ((struct point[2]) { { 1, 2 }, { 3, 4 } })[1].y;
 * \endcode
 *
 * The reads are \ref jlm::llvm::ExtractValueOperation nodes, whose indices the MLIR conversion
 * keeps in LLVM::ExtractValueOp's DenseI64ArrayAttr; the two depths pin a struct member and an
 * array element followed by a member. The extracts sit inside the deltas because a delta output is
 * an address, not an aggregate value.
 */
class ExtractValueTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::DeltaNode * pointDelta;

  jlm::rvsdg::DeltaNode * pointsDelta;

  jlm::rvsdg::SimpleNode * memberExtract;

  jlm::rvsdg::SimpleNode * elementMemberExtract;
};

/** \brief MixedArrayTest class
 *
 * This class sets up an RVSDG representing the following declarations:
 *
 * \code{.c}
 *   uint32_t array[2] = { 1, 2 };
 *   uint32_t dataArray[2] = { 3, 4 };
 * \endcode
 *
 * Both are arrays of two elements held in a delta, but they are built by different operations: the
 * aggregate \ref jlm::llvm::ConstantArrayOperation and the element-wise \ref
 * jlm::llvm::ConstantDataArrayOperation. The two carry the same operand and result signature, so
 * nothing in the types separates them; each maps to its own MLIR op and coming back as the wrong
 * one is what CompareOperations catches. The sibling \ref jlm::mlir::GlobalArrayTest covers the
 * types.
 *
 * \see jlm::mlir::GlobalArrayTest
 */
class MixedArrayTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::DeltaNode * arrayDelta;

  jlm::rvsdg::DeltaNode * dataDelta;

  jlm::rvsdg::SimpleNode * constantArray;

  jlm::rvsdg::SimpleNode * constantDataArray;
};

/** \brief WideMemoryNodesTest class
 *
 * This class sets up an RVSDG representing the following function:
 *
 * \code{.c}
 *   void * f(int64_t s)
 *   {
 *     uint64_t v;
 *     return malloc(s), &v;
 *   }
 * \endcode
 *
 * Both allocations carry wider types than the ones the memory graphs in \ref jlm::llvm::RvsdgTest
 * use: the malloc size is a 64-bit integer where they use a 32-bit one, and the alloca allocates a
 * 64-bit value rather than a pointer or a 32-bit value. Both widths live in the operations, so this
 * is what puts a 64-bit size and a 64-bit allocated type under the comparison.
 */
class WideMemoryNodesTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * malloc;

  jlm::rvsdg::SimpleNode * alloca;
};

/** \brief RootRegionNodesTest class
 *
 * This class sets up an RVSDG whose root region holds simple nodes directly, rather than inside a
 * lambda or a delta:
 *
 * \code{.c}
 *   int64_t constant = 16;
 *   va_list * argumentList = va_arg_list((int64_t)1, (int64_t)2);
 * \endcode
 *
 * Every other graph reaches the conversion through a lambda, so nothing else in the suite exercises
 * a node in the root region itself. That placement is a separate mapping path: the root region
 * becomes an \c Omega node, whose arguments are imports and whose terminator carries the export
 * names. The constants here are 64 bits wide, which is also what the per-operation tests used.
 */
class RootRegionNodesTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::SimpleNode * constant;

  jlm::rvsdg::SimpleNode * variadicArgumentList;
};

/** \brief UndefControlConstantTest class
 *
 * This class sets up an RVSDG representing a function that returns an undefined control value:
 *
 * \code
 *   control<3> f() { return undef_control<3>; }
 * \endcode
 *
 * The LLVM frontend creates \ref jlm::rvsdg::UndefControlConstantOperation as a placeholder for
 * continuation control variables of loops with multiple exits, so the MLIR roundtrip must preserve
 * the operation and its control type.
 */
class UndefControlConstantTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * undefControl;
};

/** \brief UndefValueTest class
 *
 * This class sets up an RVSDG representing a lambda that returns an undefined control value
 * created by a generic \ref jlm::llvm::UndefValueOperation, distinct from
 * \ref jlm::rvsdg::UndefControlConstantOperation.
 */
class UndefValueTest final : public jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override;

public:
  jlm::rvsdg::LambdaNode * lambda;

  jlm::rvsdg::SimpleNode * undefValue;
};

}

#endif
