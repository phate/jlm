/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/AggregateOperations.hpp>
#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/IOBarrier.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/Load.hpp>
#include <jlm/llvm/ir/operators/MemoryStateOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/operators/SpecializedArithmeticIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/StdLibIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/Store.hpp>
#include <jlm/llvm/TestRvsdgs.hpp>
#include <jlm/mlir/TestRvsdgs.hpp>
#include <jlm/rvsdg/control.hpp>
#include <jlm/rvsdg/graph.hpp>
#include <jlm/rvsdg/lambda.hpp>

namespace jlm::mlir
{

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
LoadNonVolatileTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto fcttype = rvsdg::FunctionType::Create(
      { PointerType::Create(), ioStateType, memStateType },
      { IntegerType::create(32), ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(fcttype, "f", Linkage::externalLinkage));
  auto pointerArgument = fct->GetFunctionArguments()[0];
  auto & ioStateArgument = LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memoryStateArgument = LlvmLambdaOperation::getMemoryStateArgument(*fct);

  auto load = LoadNonVolatileOperation::Create(
      pointerArgument,
      { &memoryStateArgument },
      IntegerType::create(32),
      4);

  fct->finalize({
      load[0],
      &ioStateArgument,
      load[1],
  });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->load = rvsdg::TryGetOwnerNode<SimpleNode>(*load[0]);

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
LoadVolatileTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto fcttype = rvsdg::FunctionType::Create(
      { PointerType::Create(), ioStateType, memStateType },
      { IntegerType::create(32), ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(fcttype, "f", Linkage::externalLinkage));
  auto & pointerArgument = *fct->GetFunctionArguments()[0];
  auto & iOStateArgument = LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memoryStateArgument = LlvmLambdaOperation::getMemoryStateArgument(*fct);

  auto & loadNode = LoadVolatileOperation::CreateNode(
      pointerArgument,
      iOStateArgument,
      { &memoryStateArgument },
      IntegerType::create(32),
      4);

  fct->finalize({ loadNode.output(0), loadNode.output(1), loadNode.output(2) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->load = &loadNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
StoreNonVolatileTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto fcttype = rvsdg::FunctionType::Create(
      { PointerType::Create(), IntegerType::create(32), ioStateType, memStateType },
      { ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(fcttype, "f", Linkage::externalLinkage));
  auto pointerArgument = fct->GetFunctionArguments()[0];
  auto valueArgument = fct->GetFunctionArguments()[1];
  auto & ioStateArgument = LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memoryStateArgument = LlvmLambdaOperation::getMemoryStateArgument(*fct);

  auto store = StoreNonVolatileOperation::Create(
      pointerArgument,
      valueArgument,
      { &memoryStateArgument },
      4);

  fct->finalize({ &ioStateArgument, store[0] });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->store = rvsdg::TryGetOwnerNode<SimpleNode>(*store[0]);

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
StoreVolatileTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto fcttype = rvsdg::FunctionType::Create(
      { PointerType::Create(), IntegerType::create(32), ioStateType, memStateType },
      { ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(fcttype, "f", Linkage::externalLinkage));
  auto pointerArgument = fct->GetFunctionArguments()[0];
  auto valueArgument = fct->GetFunctionArguments()[1];
  auto & ioStateArgument = LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memoryStateArgument = LlvmLambdaOperation::getMemoryStateArgument(*fct);

  auto & storeNode = StoreVolatileOperation::CreateNode(
      *pointerArgument,
      *valueArgument,
      ioStateArgument,
      { &memoryStateArgument },
      4);

  fct->finalize({ storeNode.output(0), storeNode.output(1) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->store = &storeNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
MemoryHoistBarrierTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto fcttype = rvsdg::FunctionType::Create(
      { PointerType::Create(), ioStateType, memStateType },
      { IntegerType::create(32), ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(fcttype, "f", Linkage::externalLinkage));
  auto pointerArgument = fct->GetFunctionArguments()[0];
  auto & ioStateArgument = LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memoryStateArgument = LlvmLambdaOperation::getMemoryStateArgument(*fct);

  // A non-volatile load, but one whose address is sequentialized by a memory hoist barrier.
  auto & memoryHoistBarrierNode =
      MemoryHoistBarrierOperation::createNode(*pointerArgument, ioStateArgument, 4);

  auto load = LoadNonVolatileOperation::Create(
      memoryHoistBarrierNode.output(0),
      { &memoryStateArgument },
      IntegerType::create(32),
      4);

  fct->finalize({ load[0], &ioStateArgument, load[1] });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->memoryHoistBarrier = &memoryHoistBarrierNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
MemcpyVolatileTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto fcttype = rvsdg::FunctionType::Create(
      { PointerType::Create(), PointerType::Create(), ioStateType, memStateType },
      { ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(fcttype, "f", Linkage::externalLinkage));
  auto & destinationArgument = *fct->GetFunctionArguments()[0];
  auto & sourceArgument = *fct->GetFunctionArguments()[1];
  auto & ioStateArgument = LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memoryStateArgument = LlvmLambdaOperation::getMemoryStateArgument(*fct);

  auto length = IntegerConstantOperation::createNode(*fct->subregion(), 64, 16).output(0);

  auto & memcpyNode = MemCpyVolatileOperation::CreateNode(
      destinationArgument,
      sourceArgument,
      *length,
      ioStateArgument,
      { &memoryStateArgument });

  fct->finalize({ memcpyNode.output(0), memcpyNode.output(1) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->memcpy = &memcpyNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
IntegerConversionTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto integerType32 = IntegerType::create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { integerType32, ioStateType, memStateType },
      { integerType32, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto valueArgument = fct->GetFunctionArguments()[0];

  auto & sextNode =
      rvsdg::CreateOpNode<SExtOperation>({ valueArgument }, integerType32, IntegerType::create(64));
  auto & truncNode = TruncOperation::createNode(*sextNode.output(0), integerType32);

  fct->finalize({ truncNode.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->sext = &sextNode;
  this->trunc = &truncNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
PtrToIntTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto integerType32 = IntegerType::create(32);
  auto integerType64 = IntegerType::create(64);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { PointerType::Create(), ioStateType, memStateType },
      { integerType64, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto pointerArgument = fct->GetFunctionArguments()[0];

  auto & wideNode = rvsdg::CreateOpNode<PtrToIntOperation>(
      { pointerArgument },
      std::dynamic_pointer_cast<const PointerType>(pointerArgument->Type()),
      integerType64);
  auto & narrowNode = rvsdg::CreateOpNode<PtrToIntOperation>(
      { pointerArgument },
      std::dynamic_pointer_cast<const PointerType>(pointerArgument->Type()),
      integerType32);
  auto & sextNode =
      rvsdg::CreateOpNode<SExtOperation>({ narrowNode.output(0) }, integerType32, integerType64);
  auto & addNode =
      rvsdg::CreateOpNode<IntegerAddOperation>({ wideNode.output(0), sextNode.output(0) }, 64);

  fct->finalize({ addNode.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->ptrToIntNarrow = &narrowNode;
  this->ptrToIntWide = &wideNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
FloatBinaryTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto floatType = FloatingPointType::Create(fpsize::dbl);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { floatType, floatType, ioStateType, memStateType },
      { floatType, floatType, floatType, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto lhsArgument = fct->GetFunctionArguments()[0];
  auto rhsArgument = fct->GetFunctionArguments()[1];

  auto & sum = CreateOpNode<FBinaryOperation>({ lhsArgument, rhsArgument }, fpop::add, floatType);
  auto & difference =
      CreateOpNode<FBinaryOperation>({ lhsArgument, rhsArgument }, fpop::sub, floatType);
  auto & product =
      CreateOpNode<FBinaryOperation>({ lhsArgument, rhsArgument }, fpop::mul, floatType);
  auto & quotient =
      CreateOpNode<FBinaryOperation>({ sum.output(0), difference.output(0) }, fpop::div, floatType);
  auto & remainder =
      CreateOpNode<FBinaryOperation>({ product.output(0), sum.output(0) }, fpop::mod, floatType);

  auto & first =
      CreateOpNode<FBinaryOperation>({ sum.output(0), difference.output(0) }, fpop::add, floatType);
  auto & second = CreateOpNode<FBinaryOperation>(
      { product.output(0), quotient.output(0) },
      fpop::add,
      floatType);
  auto & third = CreateOpNode<FBinaryOperation>(
      { second.output(0), remainder.output(0) },
      fpop::add,
      floatType);

  fct->finalize({ first.output(0),
                  second.output(0),
                  third.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
FloatConversionTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto doubleType = FloatingPointType::Create(fpsize::dbl);
  auto floatType = FloatingPointType::Create(fpsize::flt);
  auto integerType64 = IntegerType::create(64);
  auto integerType32 = IntegerType::create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { doubleType, floatType, integerType64, ioStateType, memStateType },
      { doubleType,
        doubleType,
        floatType,
        integerType32,
        integerType32,
        doubleType,
        ioStateType,
        memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto doubleArgument = fct->GetFunctionArguments()[0];
  auto floatArgument = fct->GetFunctionArguments()[1];
  auto integerArgument = fct->GetFunctionArguments()[2];

  auto & constant = CreateOpNode<ConstantFP>(*fct->subregion(), fpsize::dbl, ::llvm::APFloat(2.0));

  auto & extended = CreateOpNode<FPExtOperation>({ floatArgument }, floatType, doubleType);

  auto & sum = CreateOpNode<FBinaryOperation>(
      { extended.output(0), constant.output(0) },
      fpop::add,
      doubleType);

  auto & negated = CreateOpNode<FNegOperation>({ sum.output(0) }, doubleType);

  auto & converted = SIToFPOperation::createNode(*integerArgument, doubleType);

  auto & fused = CreateOpNode<FMulAddIntrinsicOperation>(
      { doubleArgument, doubleArgument, converted.output(0) },
      doubleType);

  auto & first = CreateOpNode<FBinaryOperation>(
      { negated.output(0), converted.output(0) },
      fpop::add,
      doubleType);
  auto & second = CreateOpNode<FBinaryOperation>(
      { converted.output(0), fused.output(0) },
      fpop::add,
      doubleType);

  auto & truncated = CreateOpNode<FPTruncOperation>({ doubleArgument }, doubleType, floatType);

  auto & toSignedInteger =
      CreateOpNode<FPToSIOperation>({ floatArgument }, floatType, integerType32);
  auto & toUnsignedInteger =
      CreateOpNode<FPToUIOperation>({ doubleArgument }, doubleType, integerType32);

  auto & unsignedConverted = UIToFPOperation::createNode(*integerArgument, doubleType);

  fct->finalize({ first.output(0),
                  second.output(0),
                  truncated.output(0),
                  toSignedInteger.output(0),
                  toUnsignedInteger.output(0),
                  unsignedConverted.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
ComparisonTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto doubleType = FloatingPointType::Create(fpsize::dbl);
  auto pointerType = PointerType::Create();
  auto integerType32 = IntegerType::create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { doubleType, doubleType, pointerType, pointerType, ioStateType, memStateType },
      { integerType32, integerType32, integerType32, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto lhsArgument = fct->GetFunctionArguments()[0];
  auto rhsArgument = fct->GetFunctionArguments()[1];
  auto lhsPointerArgument = fct->GetFunctionArguments()[2];
  auto rhsPointerArgument = fct->GetFunctionArguments()[3];

  auto & floatCompareNode = FCmpOperation::createNode(fpcmp::olt, *lhsArgument, *rhsArgument);

  auto & zero = IntegerConstantOperation::createNode(*fct->subregion(), { 32, 0 });
  auto & one = IntegerConstantOperation::createNode(*fct->subregion(), { 32, 1 });

  auto & firstSelect =
      SelectOperation::createNode(*floatCompareNode.output(0), *one.output(0), *zero.output(0));

  auto & pointerCompareNode =
      PtrCmpOperation::createNode(ICmpPredicate::Slt, *lhsPointerArgument, *rhsPointerArgument);

  auto & secondSelect =
      SelectOperation::createNode(*pointerCompareNode.output(0), *one.output(0), *zero.output(0));

  auto & unsignedPointerCompareNode =
      PtrCmpOperation::createNode(ICmpPredicate::Uge, *lhsPointerArgument, *rhsPointerArgument);

  auto & thirdSelect = SelectOperation::createNode(
      *unsignedPointerCompareNode.output(0),
      *one.output(0),
      *zero.output(0));

  fct->finalize({ firstSelect.output(0),
                  secondSelect.output(0),
                  thirdSelect.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->fcmp = &floatCompareNode;
  this->ptrcmp = &pointerCompareNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
IOBarrierTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto integerType32 = IntegerType::create(32);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { integerType32, ioStateType, memStateType },
      { integerType32, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto valueArgument = fct->GetFunctionArguments()[0];
  auto & ioStateArgument = llvm::LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memStateArgument = llvm::LlvmLambdaOperation::getMemoryStateArgument(*fct);

  auto & barrierNode = IOBarrierOperation::createNode(*valueArgument, ioStateArgument);

  auto & constant = IntegerConstantOperation::createNode(*fct->subregion(), 32, 1);
  auto & addNode =
      rvsdg::CreateOpNode<IntegerAddOperation>({ barrierNode.output(0), constant.output(0) }, 32);

  fct->finalize({ addNode.output(0), &ioStateArgument, &memStateArgument });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->barrier = &barrierNode;
  this->add = rvsdg::TryGetOwnerNode<SimpleNode>(*addNode.output(0));

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
ConstantDeltaTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto integerType32 = IntegerType::create(32);

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto mutableDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          integerType32,
          "mutableGlobal",
          Linkage::externalLinkage,
          "mysection",
          false,
          4));
  auto mutableConstant =
      IntegerConstantOperation::createNode(*mutableDelta->subregion(), 32, 1).output(0);
  auto & mutableOutput = mutableDelta->finalize(mutableConstant);
  GraphExport::Create(mutableOutput, "mutableGlobal");

  auto constantDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          integerType32,
          "constantGlobal",
          Linkage::externalLinkage,
          "mysection",
          true,
          4));
  auto constantConstant =
      IntegerConstantOperation::createNode(*constantDelta->subregion(), 32, 1).output(0);
  auto & constantOutput = constantDelta->finalize(constantConstant);
  GraphExport::Create(constantOutput, "constantGlobal");

  this->mutableDelta = mutableDelta;
  this->constantDelta = constantDelta;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
DeltaAlignmentTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto integerType32 = IntegerType::create(32);

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto narrowDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          integerType32,
          "narrowGlobal",
          Linkage::externalLinkage,
          "",
          false,
          16));
  auto narrowConstant =
      IntegerConstantOperation::createNode(*narrowDelta->subregion(), 32, 1).output(0);
  auto & narrowOutput = narrowDelta->finalize(narrowConstant);
  GraphExport::Create(narrowOutput, "narrowGlobal");

  auto wideDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          integerType32,
          "wideGlobal",
          Linkage::externalLinkage,
          "",
          false,
          64));
  auto wideConstant =
      IntegerConstantOperation::createNode(*wideDelta->subregion(), 32, 1).output(0);
  auto & wideOutput = wideDelta->finalize(wideConstant);
  GraphExport::Create(wideOutput, "wideGlobal");

  this->narrowDelta = narrowDelta;
  this->wideDelta = wideDelta;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
GlobalArrayTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto arrayType = ArrayType::Create(IntegerType::create(32), 2);

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto initDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(arrayType, "initArray", Linkage::externalLinkage, "", false, 4));
  auto & constantDataArray =
      ConstantDataArrayOperation::createI32Node(*initDelta->subregion(), { 1, 2 });
  auto & initOutput = initDelta->finalize(constantDataArray.output(0));
  GraphExport::Create(initOutput, "initArray");

  auto zeroDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(arrayType, "zeroArray", Linkage::externalLinkage, "", false, 4));
  auto constantAggregateZero =
      ConstantAggregateZeroOperation::Create(*zeroDelta->subregion(), arrayType);
  auto & zeroOutput = zeroDelta->finalize(constantAggregateZero);
  GraphExport::Create(zeroOutput, "zeroArray");

  this->initDelta = initDelta;
  this->zeroDelta = zeroDelta;
  this->constantDataArray = rvsdg::TryGetOwnerNode<SimpleNode>(*constantDataArray.output(0));
  this->constantAggregateZero = rvsdg::TryGetOwnerNode<SimpleNode>(*constantAggregateZero);

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
ConstantDataVectorTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto integerType32 = IntegerType::create(32);
  auto fixedType = FixedVectorType::Create(integerType32, 4);
  auto scalableType = ScalableVectorType::Create(integerType32, 4);

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fixedDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(fixedType, "fixedVector", Linkage::externalLinkage, "", false, 4));
  std::vector<rvsdg::Output *> fixedElements;
  for (size_t i = 0; i < 4; i++)
  {
    fixedElements.push_back(IntegerConstantOperation::createNode(
                                *fixedDelta->subregion(),
                                32,
                                static_cast<int64_t>(i + 1))
                                .output(0));
  }
  auto & fixedConstant =
      ConstantDataVectorOperation::createNode(*fixedDelta->subregion(), fixedElements, fixedType);
  auto & fixedOutput = fixedDelta->finalize(fixedConstant.output(0));
  GraphExport::Create(fixedOutput, "fixedVector");

  auto scalableDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          scalableType,
          "scalableVector",
          Linkage::externalLinkage,
          "",
          false,
          4));
  std::vector<rvsdg::Output *> scalableElements;
  for (size_t i = 0; i < 4; i++)
  {
    scalableElements.push_back(IntegerConstantOperation::createNode(
                                   *scalableDelta->subregion(),
                                   32,
                                   static_cast<int64_t>(i + 1))
                                   .output(0));
  }
  auto & scalableConstant = ConstantDataVectorOperation::createNode(
      *scalableDelta->subregion(),
      scalableElements,
      scalableType);
  auto & scalableOutput = scalableDelta->finalize(scalableConstant.output(0));
  GraphExport::Create(scalableOutput, "scalableVector");

  this->fixedDelta = fixedDelta;
  this->scalableDelta = scalableDelta;
  this->fixedVector = &fixedConstant;
  this->scalableVector = &scalableConstant;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
VectorOperationTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto vectorType = FixedVectorType::Create(IntegerType::create(32), 4);
  auto integerVectorType = FixedVectorType::Create(IntegerType::create(32), 4);
  auto integerResultVectorType = FixedVectorType::Create(IntegerType::create(1), 4);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { vectorType, vectorType, ioStateType, memStateType },
      { vectorType, IntegerType::create(32), ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto lhsArgument = fct->GetFunctionArguments()[0];
  auto rhsArgument = fct->GetFunctionArguments()[1];

  auto & laneWiseCompare = rvsdg::SimpleNode::Create(
      *fct->subregion(),
      std::make_unique<VectorBinaryOperation>(
          IntegerEqOperation(32),
          vectorType,
          vectorType,
          integerResultVectorType),
      { lhsArgument, rhsArgument });
  auto & signExtended = rvsdg::SimpleNode::Create(
      *fct->subregion(),
      std::make_unique<VectorUnaryOperation>(
          SExtOperation(IntegerType::create(1), IntegerType::create(32)),
          integerResultVectorType,
          integerVectorType),
      { laneWiseCompare.output(0) });

  auto & index = IntegerConstantOperation::createNode(*fct->subregion(), 32, 0);
  auto & extracted = rvsdg::CreateOpNode<ExtractElementOperation>(
      { signExtended.output(0), index.output(0) },
      vectorType,
      IntegerType::create(32));

  fct->finalize({ signExtended.output(0),
                  extracted.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->compare = &laneWiseCompare;
  this->signExtend = &signExtended;
  this->extractElement = &extracted;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
VectorBitCastTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto longVectorType = FixedVectorType::Create(IntegerType::create(64), 2);
  auto intVectorType = FixedVectorType::Create(IntegerType::create(32), 4);
  auto pairVectorType = FixedVectorType::Create(IntegerType::create(32), 2);
  auto longType = IntegerType::create(64);
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { longVectorType, pairVectorType, ioStateType, memStateType },
      { intVectorType, longType, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto longVectorArgument = fct->GetFunctionArguments()[0];
  auto pairVectorArgument = fct->GetFunctionArguments()[1];

  auto & splitNode = rvsdg::CreateOpNode<llvm::BitCastOperation>(
      { longVectorArgument },
      longVectorType,
      intVectorType);
  auto & combineNode =
      rvsdg::CreateOpNode<llvm::BitCastOperation>({ pairVectorArgument }, pairVectorType, longType);

  fct->finalize({ splitNode.output(0),
                  combineNode.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->split = &splitNode;
  this->combine = &combineNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
ConstantStructTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto identifiedType = StructType::CreateIdentified(
      "myStruct",
      { IntegerType::create(32), PointerType::Create() },
      false);
  auto literalType =
      StructType::CreateLiteral({ IntegerType::create(32), IntegerType::create(32) }, false);

  auto identifiedDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          identifiedType,
          "identifiedStruct",
          Linkage::externalLinkage,
          "",
          false,
          4));
  auto & first = IntegerConstantOperation::createNode(*identifiedDelta->subregion(), 32, 1);
  auto second = &ConstantPointerNullOperation::createNode(*identifiedDelta->subregion());
  auto & identifiedConstant = ConstantStructOperation::Create(
      *identifiedDelta->subregion(),
      { first.output(0), second->output(0) },
      identifiedType);
  auto & identifiedOutput = identifiedDelta->finalize(&identifiedConstant);
  GraphExport::Create(identifiedOutput, "identifiedStruct");

  auto literalDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          literalType,
          "literalStruct",
          Linkage::externalLinkage,
          "",
          false,
          4));
  auto & literalFirst = IntegerConstantOperation::createNode(*literalDelta->subregion(), 32, 1);
  auto & literalSecond = IntegerConstantOperation::createNode(*literalDelta->subregion(), 32, 2);
  auto & literalConstant = ConstantStructOperation::Create(
      *literalDelta->subregion(),
      { literalFirst.output(0), literalSecond.output(0) },
      literalType);
  auto & literalOutput = literalDelta->finalize(&literalConstant);
  GraphExport::Create(literalOutput, "literalStruct");

  this->identifiedDelta = identifiedDelta;
  this->literalDelta = literalDelta;
  this->identifiedStruct = TryGetOwnerNode<SimpleNode>(identifiedConstant);
  this->literalStruct = TryGetOwnerNode<SimpleNode>(literalConstant);

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
MatchAlternativesTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { IntegerType::create(32), ioStateType, memStateType },
      { ControlType::Create(2), ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto argument = fct->GetFunctionArguments()[0];

  // Cases 0 and 1 share alternative 0, the default is alternative 1: two rules, two distinct
  // destinations, as the lowered switch produces.
  std::unordered_map<uint64_t, uint64_t> mapping = { { 0, 0 }, { 1, 0 } };
  auto & matchNode = llvm::MatchOperation::CreateNode(*argument, mapping, 1, 2);

  fct->finalize({ matchNode.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->match = &matchNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
ExtractValueTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto pointType =
      StructType::CreateLiteral({ IntegerType::create(32), IntegerType::create(32) }, false);

  // A global int32_t whose initializer builds struct point { 1, 2 } and reads member y.
  auto pointDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          IntegerType::create(32),
          "y",
          Linkage::externalLinkage,
          "",
          false,
          4));
  auto & x = IntegerConstantOperation::createNode(*pointDelta->subregion(), 32, 1);
  auto & y = IntegerConstantOperation::createNode(*pointDelta->subregion(), 32, 2);
  auto & pointConstant = ConstantStructOperation::Create(
      *pointDelta->subregion(),
      { x.output(0), y.output(0) },
      pointType);
  auto & memberExtract = CreateOpNode<llvm::ExtractValueOperation>(
      std::vector<rvsdg::Output *>{ &pointConstant },
      pointType,
      std::vector<unsigned>{ 1 });
  auto & pointOutput = pointDelta->finalize(memberExtract.output(0));
  GraphExport::Create(pointOutput, "y");

  // The same for points[1].y: build struct point[2] { { 1, 2 }, { 3, 4 } } and read [1].y, which
  // exercises the two-index form of the extract.
  auto pointsDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          IntegerType::create(32),
          "py",
          Linkage::externalLinkage,
          "",
          false,
          4));
  auto & firstX = IntegerConstantOperation::createNode(*pointsDelta->subregion(), 32, 1);
  auto & firstY = IntegerConstantOperation::createNode(*pointsDelta->subregion(), 32, 2);
  auto & secondX = IntegerConstantOperation::createNode(*pointsDelta->subregion(), 32, 3);
  auto & secondY = IntegerConstantOperation::createNode(*pointsDelta->subregion(), 32, 4);
  auto & firstConstant = ConstantStructOperation::Create(
      *pointsDelta->subregion(),
      { firstX.output(0), firstY.output(0) },
      pointType);
  auto & secondConstant = ConstantStructOperation::Create(
      *pointsDelta->subregion(),
      { secondX.output(0), secondY.output(0) },
      pointType);
  std::vector<rvsdg::Output *> pointElements = { &firstConstant, &secondConstant };
  auto pointsConstant = ConstantArrayOperation::Create(pointElements);
  auto & elementMemberExtract = CreateOpNode<llvm::ExtractValueOperation>(
      std::vector<rvsdg::Output *>{ pointsConstant },
      ArrayType::Create(pointType, 2),
      std::vector<unsigned>{ 1, 1 });
  auto & pointsOutput = pointsDelta->finalize(elementMemberExtract.output(0));
  GraphExport::Create(pointsOutput, "py");

  this->pointDelta = pointDelta;
  this->pointsDelta = pointsDelta;
  this->memberExtract = &memberExtract;
  this->elementMemberExtract = &elementMemberExtract;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
MixedArrayTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto arrayType = ArrayType::Create(IntegerType::create(32), 2);
  auto dataArrayType = ArrayType::Create(IntegerType::create(32), 2);

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto arrayDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(arrayType, "array", Linkage::externalLinkage, "", false, 4));
  auto & one = IntegerConstantOperation::createNode(*arrayDelta->subregion(), 32, 1);
  auto & two = IntegerConstantOperation::createNode(*arrayDelta->subregion(), 32, 2);
  auto constantArray = ConstantArrayOperation::Create({ one.output(0), two.output(0) });
  auto & arrayOutput = arrayDelta->finalize(constantArray);
  GraphExport::Create(arrayOutput, "array");

  auto dataDelta = DeltaNode::Create(
      &graph->GetRootRegion(),
      LlvmDeltaOperation::Create(
          dataArrayType,
          "dataArray",
          Linkage::externalLinkage,
          "",
          false,
          4));
  auto & constantDataArray =
      ConstantDataArrayOperation::createI32Node(*dataDelta->subregion(), { 3, 4 });
  auto & dataOutput = dataDelta->finalize(constantDataArray.output(0));
  GraphExport::Create(dataOutput, "dataArray");

  this->arrayDelta = arrayDelta;
  this->dataDelta = dataDelta;
  this->constantArray = rvsdg::TryGetOwnerNode<SimpleNode>(*constantArray);
  this->constantDataArray = rvsdg::TryGetOwnerNode<SimpleNode>(*constantDataArray.output(0));

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
WideMemoryNodesTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto integerType64 = IntegerType::create(64);
  auto pointerType = PointerType::Create();
  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { pointerType, pointerType, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));
  auto & ioStateArgument = LlvmLambdaOperation::getIOStateArgument(*fct);
  auto & memoryStateArgument = LlvmLambdaOperation::getMemoryStateArgument(*fct);

  auto & size = IntegerConstantOperation::createNode(*fct->subregion(), 64, 128);
  auto & mallocNode = MallocOperation::createNode(*size.output(0), ioStateArgument);

  auto & count = IntegerConstantOperation::createNode(*fct->subregion(), 32, 1);
  auto & allocaNode = AllocaOperation::createNode(integerType64, *count.output(0), 8);

  auto memoryState = MemoryStateMergeOperation::Create(
      std::vector<jlm::rvsdg::Output *>{ &memoryStateArgument,
                                         &MallocOperation::memoryStateOutput(mallocNode),
                                         &AllocaOperation::getMemoryStateOutput(allocaNode) });

  fct->finalize({ &MallocOperation::addressOutput(mallocNode),
                  allocaNode.output(0),
                  &MallocOperation::ioStateOutput(mallocNode),
                  memoryState });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->malloc = &mallocNode;
  this->alloca = &allocaNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
RootRegionNodesTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto & constant = IntegerConstantOperation::createNode(graph->GetRootRegion(), 64, 16);
  GraphExport::Create(*constant.output(0), "constant");

  auto & first = IntegerConstantOperation::createNode(graph->GetRootRegion(), 64, 1);
  auto & second = IntegerConstantOperation::createNode(graph->GetRootRegion(), 64, 2);
  auto variadicArgumentList = VariadicArgumentListOperation::Create(
      graph->GetRootRegion(),
      { first.output(0), second.output(0) });
  GraphExport::Create(*variadicArgumentList, "argumentList");

  this->constant = rvsdg::TryGetOwnerNode<SimpleNode>(*constant.output(0));
  this->variadicArgumentList = rvsdg::TryGetOwnerNode<SimpleNode>(*variadicArgumentList);

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
UndefControlConstantTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto controlType = ControlType::Create(3);
  auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { controlType, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto & undefControlNode =
      rvsdg::CreateOpNode<rvsdg::UndefControlConstantOperation>(*fct->subregion(), controlType);

  fct->finalize({ undefControlNode.output(0),
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->undefControl = &undefControlNode;

  return module;
}

std::unique_ptr<jlm::llvm::LlvmRvsdgModule>
UndefValueTest::SetupRvsdg()
{
  using namespace jlm::llvm;
  using namespace jlm::rvsdg;

  auto ioStateType = IOStateType::Create();
  auto memStateType = MemoryStateType::Create();
  auto controlType = ControlType::Create(3);
  auto functionType = FunctionType::Create(
      { ioStateType, memStateType },
      { controlType, ioStateType, memStateType });

  auto module = LlvmRvsdgModule::Create(jlm::util::FilePath(""), "", "");
  auto graph = &module->Rvsdg();

  auto fct = rvsdg::LambdaNode::Create(
      graph->GetRootRegion(),
      llvm::LlvmLambdaOperation::Create(functionType, "f", Linkage::externalLinkage));

  auto * undefValue = UndefValueOperation::Create(*fct->subregion(), controlType);

  fct->finalize({ undefValue,
                  &LlvmLambdaOperation::getIOStateArgument(*fct),
                  &LlvmLambdaOperation::getMemoryStateArgument(*fct) });

  GraphExport::Create(*fct->output(), "f");

  this->lambda = fct;
  this->undefValue = rvsdg::TryGetOwnerNode<SimpleNode>(*undefValue);

  return module;
}

}
