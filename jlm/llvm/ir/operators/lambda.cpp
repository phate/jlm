/*
 * Copyright 2018 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/rvsdg/theta.hpp>
#include <jlm/rvsdg/type.hpp>
#include <memory>
#include <stdexcept>

namespace jlm::llvm
{

LlvmLambdaOperation::~LlvmLambdaOperation() = default;

LlvmLambdaOperation::LlvmLambdaOperation(
    std::shared_ptr<const jlm::rvsdg::FunctionType> type,
    std::string name,
    const jlm::llvm::Linkage & linkage,
    jlm::llvm::CallingConvention callingConvention,
    jlm::llvm::AttributeList attributeList)
    : rvsdg::LambdaOperation(std::move(type)),
      name_(std::move(name)),
      linkage_(linkage),
      callingConvention_(callingConvention),
      attributeList_(std::move(attributeList))
{
  checkFunctionType();
}

std::string
LlvmLambdaOperation::debug_string() const
{
  return util::strfmt("LAMBDA[", name(), "]");
}

bool
LlvmLambdaOperation::operator==(const Operation & other) const noexcept
{
  auto op = dynamic_cast<const LlvmLambdaOperation *>(&other);
  return op && op->type() == type() && op->name() == name() && op->linkage() == linkage()
      && op->callingConvention() == callingConvention() && op->attributeList() == attributeList();
}

std::unique_ptr<rvsdg::Operation>
LlvmLambdaOperation::copy() const
{
  return std::make_unique<LlvmLambdaOperation>(*this);
}

void
LlvmLambdaOperation::checkFunctionType()
{
  // Checks that the list of types conforms to the pattern
  // [0-N value types] [1 IO State] [1 Memory State]
  const auto checkTypes = [](const std::vector<std::shared_ptr<const rvsdg::Type>> & types)
  {
    if (types.size() < 2)
      throw std::logic_error("Function type must at least have the memory and IO state type");

    const auto & ioStateType = types[types.size() - 2];
    const auto & memoryStateType = types[types.size() - 1];

    if (!rvsdg::is<IOStateType>(ioStateType))
      throw std::logic_error("Expected IOStateType in function signature");

    if (!rvsdg::is<MemoryStateType>(memoryStateType))
      throw std::logic_error("Expected MemoryStateType in function signature");
  };

  checkTypes(Type()->Arguments());
  checkTypes(Type()->Results());
}

rvsdg::Output &
LlvmLambdaOperation::getIOStateArgument(const rvsdg::LambdaNode & lambdaNode) noexcept
{
  JLM_ASSERT(rvsdg::is<LlvmLambdaOperation>(&lambdaNode));
  const auto functionArguments = lambdaNode.GetFunctionArguments();
  const auto ioStateArgument = functionArguments[functionArguments.size() - 2];
  JLM_ASSERT(rvsdg::is<IOStateType>(ioStateArgument->Type()));
  return *ioStateArgument;
}

rvsdg::Output &
LlvmLambdaOperation::getMemoryStateArgument(const rvsdg::LambdaNode & lambdaNode) noexcept
{
  JLM_ASSERT(rvsdg::is<LlvmLambdaOperation>(&lambdaNode));
  const auto functionArguments = lambdaNode.GetFunctionArguments();
  const auto memStateArgument = functionArguments[functionArguments.size() - 1];
  JLM_ASSERT(rvsdg::is<MemoryStateType>(memStateArgument->Type()));
  return *memStateArgument;
}

rvsdg::Input &
LlvmLambdaOperation::getMemoryStateResult(const rvsdg::LambdaNode & lambdaNode) noexcept
{
  JLM_ASSERT(rvsdg::is<LlvmLambdaOperation>(&lambdaNode));
  const auto functionResults = lambdaNode.GetFunctionResults();
  const auto memStateResult = functionResults[functionResults.size() - 1];
  JLM_ASSERT(rvsdg::is<MemoryStateType>(memStateResult->Type()));
  return *memStateResult;
}

}
