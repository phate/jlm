/*
 * Copyright 2020 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <gtest/gtest.h>

#include <jlm/llvm/frontend/LlvmModuleConversion.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>

#include <llvm/IR/BasicBlock.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

template<class OP>
static bool
contains(const jlm::llvm::InterProceduralGraphModule & module, const std::string & fctname)
{
  using namespace jlm::llvm;

  bool has_select = false;
  auto cfg = dynamic_cast<const FunctionNode *>(module.ipgraph().find(fctname))->cfg();
  auto bb = dynamic_cast<const BasicBlock *>(cfg->entry()->OutEdge(0)->sink());
  for (auto tac : *bb)
    has_select = has_select || is<OP>(tac);

  return has_select;
}

TEST(SelectTests, test_scalar_select)
{
  auto setup = [](llvm::LLVMContext & ctx)
  {
    using namespace llvm;

    std::unique_ptr<Module> module(new Module("module", ctx));

    auto int1 = Type::getIntNTy(ctx, 1);
    auto int64 = Type::getIntNTy(ctx, 64);

    auto fctargs = std::vector<Type *>({ int1, int64, int64 });
    auto fcttype = FunctionType::get(int64, fctargs, false);
    auto fct = Function::Create(fcttype, GlobalValue::ExternalLinkage, "f", module.get());

    auto bb = BasicBlock::Create(ctx, "bb", fct);

    IRBuilder<> builder(bb);
    auto r = builder.CreateSelect(fct->arg_begin(), fct->arg_begin() + 1, fct->arg_begin() + 2);
    builder.CreateRet(r);

    return module;
  };

  llvm::LLVMContext ctx;
  auto llvmModule = setup(ctx);
  llvmModule->print(llvm::errs(), nullptr);

  auto ipgmod = jlm::llvm::ConvertLlvmModule(*llvmModule);
  std::cout << jlm::llvm::InterProceduralGraph::toAscii(ipgmod->ipgraph()) << std::endl;

  EXPECT_TRUE(contains<jlm::llvm::SelectOperation>(*ipgmod, "f"));
}

TEST(SelectTests, test_vector_select)
{
  auto setup = [](llvm::LLVMContext & ctx)
  {
    using namespace llvm;

    std::unique_ptr<Module> module(new Module("module", ctx));

    auto vint1 = VectorType::get(Type::getIntNTy(ctx, 1), 4, false);
    auto vint64 = VectorType::get(Type::getIntNTy(ctx, 64), 4, false);

    auto fctargs = std::vector<Type *>({ vint1, vint64, vint64 });
    auto fcttype = FunctionType::get(vint64, fctargs, false);
    auto fct = Function::Create(fcttype, GlobalValue::ExternalLinkage, "f", module.get());

    auto bb = BasicBlock::Create(ctx, "bb", fct);

    IRBuilder<> builder(bb);
    auto r = builder.CreateSelect(fct->arg_begin(), fct->arg_begin() + 1, fct->arg_begin() + 2);
    builder.CreateRet(r);

    return module;
  };

  llvm::LLVMContext ctx;
  auto llvmModule = setup(ctx);
  llvmModule->print(llvm::errs(), nullptr);

  auto ipgmod = jlm::llvm::ConvertLlvmModule(*llvmModule);
  std::cout << jlm::llvm::InterProceduralGraph::toAscii(ipgmod->ipgraph()) << std::endl;

  auto cfg = dynamic_cast<const jlm::llvm::FunctionNode *>(ipgmod->ipgraph().find("f"))->cfg();
  auto bb = dynamic_cast<const jlm::llvm::BasicBlock *>(cfg->entry()->OutEdge(0)->sink());
  const jlm::llvm::ThreeAddressCode * conversionTac = nullptr;
  const jlm::llvm::ThreeAddressCode * vectorSelectTac = nullptr;
  for (auto tac : *bb)
  {
    if (jlm::llvm::is<jlm::llvm::BitToIntegerTypeOperation>(tac))
      conversionTac = tac;
    if (jlm::llvm::is<jlm::llvm::VectorSelectOperation>(tac))
      vectorSelectTac = tac;
  }

  ASSERT_NE(conversionTac, nullptr);
  ASSERT_NE(vectorSelectTac, nullptr);
  EXPECT_EQ(vectorSelectTac->operand(0), conversionTac->result(0));
  EXPECT_TRUE(jlm::llvm::isVectorOf<jlm::rvsdg::BitType>(conversionTac->operand(0)->type()));
  const auto predicateVectorType =
      dynamic_cast<const jlm::llvm::VectorType *>(&vectorSelectTac->operand(0)->type());
  ASSERT_NE(predicateVectorType, nullptr);
  const auto predicateIntegerType =
      dynamic_cast<const jlm::llvm::IntegerType *>(&predicateVectorType->type());
  ASSERT_NE(predicateIntegerType, nullptr);
  EXPECT_EQ(predicateIntegerType->numBits(), 1u);
}

TEST(SelectTests, test_scalar_condition_selecting_vector)
{
  auto setup = [](llvm::LLVMContext & ctx)
  {
    using namespace llvm;

    std::unique_ptr<Module> module(new Module("module", ctx));

    auto int1 = Type::getIntNTy(ctx, 1);
    auto int64 = Type::getIntNTy(ctx, 64);
    auto vint64 = VectorType::get(int64, 4, false);

    auto fctargs = std::vector<Type *>({ int1, vint64, vint64 });
    auto fcttype = FunctionType::get(vint64, fctargs, false);
    auto fct = Function::Create(fcttype, GlobalValue::ExternalLinkage, "f", module.get());

    auto bb = BasicBlock::Create(ctx, "bb", fct);

    IRBuilder<> builder(bb);
    auto r = builder.CreateSelect(fct->arg_begin(), fct->arg_begin() + 1, fct->arg_begin() + 2);
    builder.CreateRet(r);

    return module;
  };

  llvm::LLVMContext ctx;
  auto llvmModule = setup(ctx);
  auto ipgModule = jlm::llvm::ConvertLlvmModule(*llvmModule);

  EXPECT_TRUE(contains<jlm::llvm::SelectOperation>(*ipgModule, "f"));
  EXPECT_FALSE(contains<jlm::llvm::VectorSelectOperation>(*ipgModule, "f"));
}
