/*
 * Copyright 2026 Magnus Sjalanader
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

#include <jlm/llvm/frontend/LlvmModuleConversion.hpp>
#include <jlm/llvm/ir/InterProceduralGraphModule.hpp>
#include <jlm/llvm/ir/operators/BitManipulationIntrinsicOperations.hpp>

TEST(BitManipulationIntrinsicOperationsTests, BitReverseArbitraryWidth)
{
  using namespace llvm;

  LLVMContext context;
  Module llvmModule("module", context);

  auto type = Type::getIntNTy(context, 24);
  auto functionType = FunctionType::get(type, { type }, false);
  auto function = Function::Create(functionType, GlobalValue::ExternalLinkage, "f", &llvmModule);
  auto basicBlock = BasicBlock::Create(context, "basicBlock", function);

  IRBuilder builder(basicBlock);
  auto result = builder.CreateIntrinsic(Intrinsic::bitreverse, { type }, { function->getArg(0) });
  builder.CreateRet(result);

  const auto ipgModule = jlm::llvm::ConvertLlvmModule(llvmModule);

  const auto controlFlowGraph =
      dynamic_cast<const jlm::llvm::FunctionNode *>(ipgModule->ipgraph().find("f"))->cfg();
  const auto basicBlockIr =
      dynamic_cast<const jlm::llvm::BasicBlock *>(controlFlowGraph->entry()->OutEdge(0)->sink());

  bool found = false;
  for (const auto & tac : *basicBlockIr)
    found |= jlm::llvm::is<jlm::llvm::BitReverseOperation>(tac);
  EXPECT_TRUE(found);
}
