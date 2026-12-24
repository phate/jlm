/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/hls/backend/rhls2firrtl/RhlsToFirrtlConverter.hpp>
#include <jlm/hls/ir/hls.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/MemoryStateOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/llvm/ir/types.hpp>
#include <jlm/rvsdg/bitstring/type.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/lambda.hpp>
#include <jlm/rvsdg/TestOperations.hpp>

#include <mlir/IR/OwningOpRef.h>

using namespace jlm::hls;
using namespace jlm::rvsdg;
using namespace jlm::llvm;

namespace jlm::hls
{
class TestableRhlsToFirrtlConverter : public RhlsToFirrtlConverter
{
public:
  bool
  TestIsIdentityMapping(const llvm::MatchOperation & op)
  {
    return IsIdentityMapping(op);
  }

  circt::firrtl::CircuitOp
  TestMlirGen(const rvsdg::LambdaNode * lambdaNode)
  {
    return MlirGen(lambdaNode);
  }
};
}

/* ================================================================== */
/*  Base fixture: module + assert helpers                             */
/* ================================================================== */

class FirrtlTestBase : public ::testing::Test
{
protected:
  std::unique_ptr<LlvmRvsdgModule> Module_{};
  LambdaNode * Lambda_ = nullptr;

  template<typename OpT>
  bool
  AssertFirrtlOpExists(mlir::Operation * circuit)
  {
    bool found = false;
    circuit->walk(
        [&found](mlir::Operation * op)
        {
          if (::mlir::isa<OpT>(op))
            found = true;
        });
    return found;
  }

  template<typename OpT>
  bool
  AssertFirrtlOpExists(mlir::OwningOpRef<circt::firrtl::CircuitOp> & circuit)
  {
    return AssertFirrtlOpExists<OpT>(circuit->getOperation());
  }

  void
  SetUp() override
  {
    Module_ = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
    Lambda_ = nullptr;
  }
};

/* ================================================================== */
/*  Fixture: default lambda with 2x32-bit inputs, 32-bit output       */
/* ================================================================== */

class FirrtlConversionTest : public FirrtlTestBase
{
protected:
  LambdaNode *
  CreateLambda(
      const std::vector<std::shared_ptr<const Type>> & inputs,
      const std::vector<std::shared_ptr<const Type>> & outputs)
  {
    auto functionType = FunctionType::Create(inputs, outputs);
    Lambda_ = LambdaNode::Create(
        Module_->Rvsdg().GetRootRegion(),
        HlsLambdaOperation::Create(functionType, "test"));
    return Lambda_;
  }

  template<typename OpT>
  void
  ExpectFirrtlOp()
  {
    TestableRhlsToFirrtlConverter converter;
    mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
    EXPECT_TRUE(AssertFirrtlOpExists<OpT>(circuit->getOperation()));
  }

  void
  SetUp() override
  {
    FirrtlTestBase::SetUp();
    CreateLambda({ BitType::Create(32), BitType::Create(32) }, { BitType::Create(32) });
  }
};

/* ================================================================== */
/*  IsIdentityMapping tests                                           */
/* ================================================================== */

class IdentityMappingTest : public ::testing::Test
{
protected:
  std::unique_ptr<LlvmRvsdgModule> Module_{};
  TestableRhlsToFirrtlConverter Converter_;

  const jlm::llvm::MatchOperation *
  CreateMatchOp(const std::unordered_map<uint64_t, uint64_t> & mapping, uint64_t nalternatives)
  {
    auto * predicate =
        IntegerConstantOperation::createNode(Module_->Rvsdg().GetRootRegion(), 2, 0).output(0);
    auto & node = jlm::llvm::MatchOperation::CreateNode(*predicate, mapping, 0, nalternatives);
    return dynamic_cast<const jlm::llvm::MatchOperation *>(&node.GetOperation());
  }

  void
  SetUp() override
  {
    Module_ = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  }
};

TEST_F(IdentityMappingTest, IdentityMapping)
{
  auto * matchOp = CreateMatchOp({ { 0, 0 }, { 1, 1 }, { 2, 2 } }, 3);
  EXPECT_TRUE(Converter_.TestIsIdentityMapping(*matchOp));
}

TEST_F(IdentityMappingTest, NonIdentityMapping)
{
  auto * matchOp = CreateMatchOp({ { 0, 1 }, { 1, 0 } }, 2);
  EXPECT_FALSE(Converter_.TestIsIdentityMapping(*matchOp));
}

TEST_F(IdentityMappingTest, EmptyMapping)
{
  auto * matchOp = CreateMatchOp({}, 2);
  EXPECT_TRUE(Converter_.TestIsIdentityMapping(*matchOp));
}

TEST_F(IdentityMappingTest, MixedMappingOneViolates)
{
  auto * matchOp = CreateMatchOp({ { 0, 0 }, { 1, 2 } }, 3);
  EXPECT_FALSE(Converter_.TestIsIdentityMapping(*matchOp));
}

/* ================================================================== */
/*  MatchOperation semantic tests                                     */
/* ================================================================== */

TEST_F(IdentityMappingTest, MappedAlternative)
{
  auto * matchOp = CreateMatchOp({ { 0, 1 }, { 1, 3 }, { 2, 0 } }, 4);
  EXPECT_EQ(matchOp->alternative(0), 1u);
  EXPECT_EQ(matchOp->alternative(1), 3u);
  EXPECT_EQ(matchOp->alternative(2), 0u);
}

TEST_F(IdentityMappingTest, DefaultAlternative)
{
  auto * predicate =
      IntegerConstantOperation::createNode(Module_->Rvsdg().GetRootRegion(), 4, 0).output(0);
  auto & node = jlm::llvm::MatchOperation::CreateNode(*predicate, { { 0, 1 }, { 2, 3 } }, 7, 8);
  auto * matchOp = dynamic_cast<const jlm::llvm::MatchOperation *>(&node.GetOperation());
  EXPECT_EQ(matchOp->alternative(1), 7u);
  EXPECT_EQ(matchOp->alternative(3), 7u);
}

TEST_F(IdentityMappingTest, DefaultAlternativeAccessor)
{
  auto * matchOp = CreateMatchOp({ { 0, 1 } }, 4);
  EXPECT_EQ(matchOp->default_alternative(), 0u);
}

TEST_F(IdentityMappingTest, Nalternatives)
{
  auto * matchOp = CreateMatchOp({ { 0, 0 }, { 1, 1 } }, 16);
  EXPECT_EQ(matchOp->nalternatives(), 16u);
}

TEST_F(IdentityMappingTest, Nbits)
{
  auto * predicate =
      IntegerConstantOperation::createNode(Module_->Rvsdg().GetRootRegion(), 32, 0).output(0);
  auto & node = jlm::llvm::MatchOperation::CreateNode(*predicate, { { 0, 0 } }, 0, 2);
  auto * matchOp = dynamic_cast<const jlm::llvm::MatchOperation *>(&node.GetOperation());
  EXPECT_EQ(matchOp->nbits(), 32u);
}

TEST_F(IdentityMappingTest, IteratorTraversal)
{
  auto * matchOp = CreateMatchOp({ { 0, 10 }, { 1, 20 }, { 2, 30 } }, 3);
  std::unordered_map<uint64_t, uint64_t> collected;
  for (auto it = matchOp->begin(); it != matchOp->end(); ++it)
    collected[it->first] = it->second;
  EXPECT_EQ(collected.size(), 3u);
  EXPECT_EQ(collected.at(0), 10u);
  EXPECT_EQ(collected.at(1), 20u);
  EXPECT_EQ(collected.at(2), 30u);
}

TEST_F(IdentityMappingTest, Equality)
{
  auto * matchOp1 = CreateMatchOp({ { 0, 1 }, { 1, 0 } }, 3);
  auto * matchOp2 = CreateMatchOp({ { 0, 1 }, { 1, 0 } }, 3);
  EXPECT_EQ(*matchOp1, *matchOp2);
}

TEST_F(IdentityMappingTest, Inequality)
{
  auto * matchOp1 = CreateMatchOp({ { 0, 0 }, { 1, 1 } }, 2);
  auto * matchOp2 = CreateMatchOp({ { 0, 1 }, { 1, 0 } }, 2);
  EXPECT_NE(*matchOp1, *matchOp2);
}

/* ================================================================== */
/*  Binary operation FIRRTL conversion tests                          */
/* ================================================================== */

TEST_F(FirrtlConversionTest, AddOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & addNode = jlm::llvm::createIntegerBinaryNodeWithBitBridges<jlm::llvm::IntegerAddOperation>(
      32,
      arg0,
      arg1);
  Lambda_->finalize({ addNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::AddPrimOp>();
}

TEST_F(FirrtlConversionTest, SubOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & subNode = jlm::llvm::createIntegerBinaryNodeWithBitBridges<jlm::llvm::IntegerSubOperation>(
      32,
      arg0,
      arg1);
  Lambda_->finalize({ subNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::SubPrimOp>();
}

TEST_F(FirrtlConversionTest, MulOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & mulNode = jlm::llvm::createIntegerBinaryNodeWithBitBridges<jlm::llvm::IntegerMulOperation>(
      32,
      arg0,
      arg1);
  Lambda_->finalize({ mulNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::MulPrimOp>();
}

TEST_F(FirrtlConversionTest, AndOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & andNode = createIntegerBinaryNodeWithBitBridges<IntegerAndOperation>(32, arg0, arg1);
  Lambda_->finalize({ andNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::AndPrimOp>();
}

TEST_F(FirrtlConversionTest, OrOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & orNode = createIntegerBinaryNodeWithBitBridges<IntegerOrOperation>(32, arg0, arg1);
  Lambda_->finalize({ orNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::OrPrimOp>();
}

TEST_F(FirrtlConversionTest, XorOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & xorNode = createIntegerBinaryNodeWithBitBridges<IntegerXorOperation>(32, arg0, arg1);
  Lambda_->finalize({ xorNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::XorPrimOp>();
}

/* ================================================================== */
/*  Shift operation FIRRTL conversion tests                           */
/* ================================================================== */

TEST_F(FirrtlConversionTest, ShlOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & shlNode = createIntegerBinaryNodeWithBitBridges<IntegerShlOperation>(32, arg0, arg1);
  Lambda_->finalize({ shlNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::DShlPrimOp>();
}

TEST_F(FirrtlConversionTest, LShrOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & lshrNode = createIntegerBinaryNodeWithBitBridges<IntegerLShrOperation>(32, arg0, arg1);
  Lambda_->finalize({ lshrNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::DShrPrimOp>();
}

/* ================================================================== */
/*  Signed arithmetic operation FIRRTL conversion tests               */
/* ================================================================== */

TEST_F(FirrtlConversionTest, SDivOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & sdivNode = createIntegerBinaryNodeWithBitBridges<IntegerSDivOperation>(32, arg0, arg1);
  Lambda_->finalize({ sdivNode.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::DivPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsUIntPrimOp>(circuit));
}

TEST_F(FirrtlConversionTest, AShrOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & ashrNode = createIntegerBinaryNodeWithBitBridges<IntegerAShrOperation>(32, arg0, arg1);
  Lambda_->finalize({ ashrNode.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::DShrPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsUIntPrimOp>(circuit));
}

TEST_F(FirrtlConversionTest, SRemOperation)
{
  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & sremNode = createIntegerBinaryNodeWithBitBridges<IntegerSRemOperation>(32, arg0, arg1);
  Lambda_->finalize({ sremNode.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::RemPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsUIntPrimOp>(circuit));
}

/* ================================================================== */
/*  Comparison operation FIRRTL conversion tests                      */
/* ================================================================== */

TEST_F(FirrtlConversionTest, ComparisonEqualOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & eqNode = createIntegerBinaryNodeWithBitInputBridges<IntegerEqOperation>(32, 1, arg0, arg1);
  Lambda_->finalize({ eqNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::EQPrimOp>();
}

TEST_F(FirrtlConversionTest, ComparisonNotEqualOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & neqNode =
      createIntegerBinaryNodeWithBitInputBridges<IntegerNeOperation>(32, 1, arg0, arg1);
  Lambda_->finalize({ neqNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::NEQPrimOp>();
}

TEST_F(FirrtlConversionTest, ComparisonSgtOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & sgtNode =
      createIntegerBinaryNodeWithBitInputBridges<IntegerSgtOperation>(32, 1, arg0, arg1);
  Lambda_->finalize({ sgtNode.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::GTPrimOp>(circuit));
}

TEST_F(FirrtlConversionTest, ComparisonSltOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & sltNode =
      createIntegerComparisonNodeWithBitInputBridges<IntegerSltOperation>(32, arg0, arg1);
  Lambda_->finalize({ sltNode.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::LTPrimOp>(circuit));
}

TEST_F(FirrtlConversionTest, ComparisonSleOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & sleNode =
      createIntegerBinaryNodeWithBitInputBridges<IntegerSleOperation>(32, 1, arg0, arg1);
  Lambda_->finalize({ sleNode.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::LEQPrimOp>(circuit));
}

TEST_F(FirrtlConversionTest, ComparisonSgeOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & sgeNode =
      createIntegerBinaryNodeWithBitInputBridges<IntegerSgeOperation>(32, 1, arg0, arg1);
  Lambda_->finalize({ sgeNode.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::GEQPrimOp>(circuit));
}

TEST_F(FirrtlConversionTest, ComparisonUltOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & ultNode =
      createIntegerComparisonNodeWithBitInputBridges<IntegerUltOperation>(32, arg0, arg1);
  Lambda_->finalize({ ultNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::LTPrimOp>();
}

TEST_F(FirrtlConversionTest, ComparisonUleOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & uleNode =
      createIntegerComparisonNodeWithBitInputBridges<IntegerUleOperation>(32, arg0, arg1);
  Lambda_->finalize({ uleNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::LEQPrimOp>();
}

TEST_F(FirrtlConversionTest, ComparisonUgtOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & ugtNode =
      createIntegerComparisonNodeWithBitInputBridges<IntegerUgtOperation>(32, arg0, arg1);
  Lambda_->finalize({ ugtNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::GTPrimOp>();
}

TEST_F(FirrtlConversionTest, ComparisonUgeOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32), BitType::Create(32) }, { IntegerType::create(1) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & ugeNode =
      createIntegerComparisonNodeWithBitInputBridges<IntegerUgeOperation>(32, arg0, arg1);
  Lambda_->finalize({ ugeNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::GEQPrimOp>();
}

/* ================================================================== */
/*  Unary operation FIRRTL conversion tests                           */
/* ================================================================== */

TEST_F(FirrtlConversionTest, UnaryTruncOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32) }, { BitType::Create(16) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & integerInput = BitToIntegerTypeOperation::createNode(arg0, IntegerType::create(32));
  auto & truncOutput = TruncOperation::create(16, *integerInput.output(0));
  auto & bitOutput = IntegerToBitTypeOperation::createNode(truncOutput, BitType::Create(16));
  Lambda_->finalize({ bitOutput.output(0) });

  ExpectFirrtlOp<circt::firrtl::BitsPrimOp>();
}

TEST_F(FirrtlConversionTest, UnarySExtOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(16) }, { BitType::Create(32) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & integerInput = BitToIntegerTypeOperation::createNode(arg0, IntegerType::create(16));
  auto & sextOutput = SExtOperation::create(32, *integerInput.output(0));
  auto & bitOutput = IntegerToBitTypeOperation::createNode(sextOutput, BitType::Create(32));
  Lambda_->finalize({ bitOutput.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::PadPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsUIntPrimOp>(circuit));
}

/* ================================================================== */
/*  Constant operation FIRRTL conversion tests                         */
/* ================================================================== */

TEST_F(FirrtlConversionTest, ConstantIntegerOperation)
{
  Lambda_ = CreateLambda({}, { IntegerType::create(32) });

  auto & constantNode = IntegerConstantOperation::createNode(*Lambda_->subregion(), 32, 42);
  Lambda_->finalize({ constantNode.output(0) });

  ExpectFirrtlOp<circt::firrtl::ConstantOp>();
}

TEST_F(FirrtlConversionTest, ConstantUndefValueOperation)
{
  Lambda_ = CreateLambda({}, { BitType::Create(32) });

  auto * undefOutput = UndefValueOperation::Create(*Lambda_->subregion(), BitType::Create(32));
  Lambda_->finalize({ undefOutput });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::InvalidValueOp>(circuit));
}

/* ================================================================== */
/*  Pass-through operation FIRRTL conversion tests                    */
/* ================================================================== */

TEST_F(FirrtlConversionTest, PassThroughBitCastOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(32) }, { BitType::Create(32) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto * bitcastOutput = BitCastOperation::create(&arg0, BitType::Create(32));
  Lambda_->finalize({ bitcastOutput });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(circuit);
}

TEST_F(FirrtlConversionTest, PassThroughZExtOperation)
{
  Lambda_ = CreateLambda({ BitType::Create(16) }, { BitType::Create(32) });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & integerInput = BitToIntegerTypeOperation::createNode(arg0, IntegerType::create(16));
  auto & zextOutput = ZExtOperation::create(32, *integerInput.output(0));
  auto & bitOutput = IntegerToBitTypeOperation::createNode(zextOutput, BitType::Create(32));
  Lambda_->finalize({ bitOutput.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(circuit);
}

/* ================================================================== */
/*  IntegerToPointerOperation FIRRTL conversion test                  */
/* ================================================================== */

TEST_F(FirrtlConversionTest, IntegerToPointerOperation)
{
  auto ptrType = jlm::llvm::PointerType::Create();
  Lambda_ = CreateLambda({ BitType::Create(32) }, { ptrType });

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & integerInput = BitToIntegerTypeOperation::createNode(arg0, IntegerType::create(32));
  auto * itopOutput = IntToPtrOperation::create(integerInput.output(0));
  Lambda_->finalize({ itopOutput });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(circuit);
}

/* ================================================================== */
/*  MatchOperation non-identity FIRRTL conversion tests               */
/* ================================================================== */

class FirrtlMatchConversionTest : public FirrtlTestBase
{
protected:
  LambdaNode *
  CreateMatchLambda(int predicateBits, int outBits)
  {
    auto functionType = FunctionType::Create(
        { IntegerType::create(predicateBits) },
        { ControlType::Create(outBits) });
    Lambda_ = LambdaNode::Create(
        Module_->Rvsdg().GetRootRegion(),
        HlsLambdaOperation::Create(functionType, "test"));
    return Lambda_;
  }
};

TEST_F(FirrtlMatchConversionTest, MatchOperationNonIdentityMapping)
{
  CreateMatchLambda(32, 4);

  auto & predicate = *Lambda_->GetFunctionArguments()[0];
  auto & node = jlm::llvm::MatchOperation::CreateNode(
      predicate,
      std::unordered_map<uint64_t, uint64_t>{ { 0, 3 }, { 1, 2 }, { 2, 1 }, { 3, 0 } },
      0,
      4);
  Lambda_->finalize({ node.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::EQPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::MuxPrimOp>(circuit));
}

TEST_F(FirrtlMatchConversionTest, MatchOperationPartialMapping)
{
  CreateMatchLambda(32, 4);

  auto & predicate = *Lambda_->GetFunctionArguments()[0];
  auto & node = jlm::llvm::MatchOperation::CreateNode(
      predicate,
      std::unordered_map<uint64_t, uint64_t>{ { 0, 5 }, { 2, 3 } },
      7,
      4);
  Lambda_->finalize({ node.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::EQPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::MuxPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::ConstantOp>(circuit));
}

TEST_F(FirrtlMatchConversionTest, MatchOperationIdentityWithTruncation)
{
  CreateMatchLambda(32, 4);

  auto & predicate = *Lambda_->GetFunctionArguments()[0];
  auto & node = jlm::llvm::MatchOperation::CreateNode(
      predicate,
      std::unordered_map<uint64_t, uint64_t>{},
      0,
      4);
  Lambda_->finalize({ node.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::BitsPrimOp>(circuit));
}

TEST_F(FirrtlMatchConversionTest, MatchOperationIdentityEqualSizes)
{
  auto functionType = FunctionType::Create({ IntegerType::create(2) }, { ControlType::Create(4) });
  Lambda_ = LambdaNode::Create(
      Module_->Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(functionType, "test"));

  auto & predicate = *Lambda_->GetFunctionArguments()[0];
  auto & node = jlm::llvm::MatchOperation::CreateNode(
      predicate,
      std::unordered_map<uint64_t, uint64_t>{},
      0,
      4);
  Lambda_->finalize({ node.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(circuit);
  EXPECT_FALSE(AssertFirrtlOpExists<circt::firrtl::BitsPrimOp>(circuit));
  EXPECT_FALSE(AssertFirrtlOpExists<circt::firrtl::EQPrimOp>(circuit));
  EXPECT_FALSE(AssertFirrtlOpExists<circt::firrtl::MuxPrimOp>(circuit));
}

/* ================================================================== */
/*  ControlConstantOperation FIRRTL conversion test                   */
/* ================================================================== */

class FirrtlControlConstantTest : public FirrtlTestBase
{
protected:
  void
  SetUp() override
  {
    FirrtlTestBase::SetUp();
    auto functionType = FunctionType::Create({}, { ControlType::Create(4) });
    Lambda_ = LambdaNode::Create(
        Module_->Rvsdg().GetRootRegion(),
        HlsLambdaOperation::Create(functionType, "test"));
  }
};

TEST_F(FirrtlControlConstantTest, ControlConstantOperation)
{
  auto & controlValue = ControlConstantOperation::create(*Lambda_->subregion(), 4, 2);
  Lambda_->finalize({ &controlValue });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::ConstantOp>(circuit));
}

/* ================================================================== */
/*  Memory state pass-through FIRRTL conversion tests                 */
/* ================================================================== */

TEST_F(FirrtlTestBase, MemoryStateMergeOperation)
{
  auto memoryStateType = jlm::llvm::MemoryStateType::Create();
  auto functionType =
      FunctionType::Create({ memoryStateType, memoryStateType }, { memoryStateType });
  Lambda_ = LambdaNode::Create(
      Module_->Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(functionType, "test"));

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto * mergeOutput =
      MemoryStateMergeOperation::Create(std::vector<jlm::rvsdg::Output *>{ &arg0, &arg1 });
  Lambda_->finalize({ mergeOutput });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(circuit);
}

TEST_F(FirrtlTestBase, LambdaExitMemoryStateMergeOperation)
{
  auto memoryStateType = jlm::llvm::MemoryStateType::Create();
  auto functionType =
      FunctionType::Create({ memoryStateType, memoryStateType }, { memoryStateType });
  Lambda_ = LambdaNode::Create(
      Module_->Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(functionType, "test"));

  auto & arg0 = *Lambda_->GetFunctionArguments()[0];
  auto & arg1 = *Lambda_->GetFunctionArguments()[1];
  auto & mergeOutput = jlm::llvm::LambdaExitMemoryStateMergeOperation::CreateNode(
      *Lambda_->subregion(),
      { &arg0, &arg1 },
      { 0, 1 });
  Lambda_->finalize({ mergeOutput.output(0) });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(circuit);
}

/* ================================================================== */
/*  Error handling tests                                              */
/* ================================================================== */

TEST_F(FirrtlTestBase, UnimplementedSimpleNodeThrows)
{
  auto bitType = BitType::Create(32);
  auto functionType = FunctionType::Create({}, { bitType });
  Lambda_ = LambdaNode::Create(
      Module_->Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(functionType, "test"));

  auto * testNode = jlm::rvsdg::TestOperation::createNode(Lambda_->subregion(), {}, { bitType });
  Lambda_->finalize({ testNode->output(0) });

  TestableRhlsToFirrtlConverter converter;
  bool exceptionThrown = false;

  try
  {
    converter.TestMlirGen(Lambda_);
  }
  catch (const std::logic_error &)
  {
    exceptionThrown = true;
  }

  EXPECT_TRUE(exceptionThrown);
}

/* ================================================================== */
/*  MuxOperation FIRRTL conversion tests                               */
/* ================================================================== */

TEST_F(FirrtlTestBase, MuxOperationTwoAlternatives)
{
  auto controlType = ControlType::Create(2);
  auto bitType = BitType::Create(32);
  auto functionType = FunctionType::Create({ controlType, bitType, bitType }, { bitType });
  Lambda_ = LambdaNode::Create(
      Module_->Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(functionType, "test"));

  auto & predicate = *Lambda_->GetFunctionArguments()[0];
  auto & value0 = *Lambda_->GetFunctionArguments()[1];
  auto & value1 = *Lambda_->GetFunctionArguments()[2];
  auto muxOutputs = MuxOperation::create(predicate, { &value0, &value1 }, true, false);
  Lambda_->finalize({ muxOutputs[0] });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::WhenOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::EQPrimOp>(circuit));
}

TEST_F(FirrtlTestBase, MuxOperationThreeAlternatives)
{
  auto controlType = ControlType::Create(3);
  auto bitType = BitType::Create(32);
  auto functionType = FunctionType::Create({ controlType, bitType, bitType, bitType }, { bitType });
  Lambda_ = LambdaNode::Create(
      Module_->Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(functionType, "test"));

  auto & predicate = *Lambda_->GetFunctionArguments()[0];
  auto & value0 = *Lambda_->GetFunctionArguments()[1];
  auto & value1 = *Lambda_->GetFunctionArguments()[2];
  auto & value2 = *Lambda_->GetFunctionArguments()[3];
  auto muxOutputs = MuxOperation::create(predicate, { &value0, &value1, &value2 }, true, false);
  Lambda_->finalize({ muxOutputs[0] });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::WhenOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::EQPrimOp>(circuit));
}

/* ================================================================== */
/*  GetElementPtrOperation FIRRTL conversion test                     */
/* ================================================================== */

TEST_F(FirrtlTestBase, GetElementPtrOperationArrayType)
{
  auto ptrType = PointerType::Create();
  auto bitType = BitType::Create(32);
  auto arrayType = ArrayType::Create(bitType, 10);
  auto functionType = FunctionType::Create({ ptrType, IntegerType::create(32) }, { ptrType });
  Lambda_ = LambdaNode::Create(
      Module_->Rvsdg().GetRootRegion(),
      HlsLambdaOperation::Create(functionType, "test"));

  auto & ptr = *Lambda_->GetFunctionArguments()[0];
  auto & index = *Lambda_->GetFunctionArguments()[1];
  auto * gepOutput = GetElementPtrOperation::create(&ptr, { &index }, arrayType);
  Lambda_->finalize({ gepOutput });

  TestableRhlsToFirrtlConverter converter;
  mlir::OwningOpRef<circt::firrtl::CircuitOp> circuit(converter.TestMlirGen(Lambda_));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::CvtPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AsSIntPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::MulPrimOp>(circuit));
  EXPECT_TRUE(AssertFirrtlOpExists<circt::firrtl::AddPrimOp>(circuit));
}
