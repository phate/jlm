/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/llvm/opt/NodeNormalizations.hpp>

namespace jlm::llvm
{

std::optional<std::vector<rvsdg::Output *>>
NodeNormalizations::tryFoldMatchConstant(
    const MatchOperation & matchOperation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  auto * tracedOperand = &llvm::traceOutput(operand, true);
  if (const auto [conversionNode, conversionOperation] =
          rvsdg::TryGetSimpleNodeAndOptionalOp<BitToIntegerTypeOperation>(*tracedOperand);
      conversionOperation)
  {
    tracedOperand = &llvm::traceOutput(*conversionNode->input(0)->origin(), true);
  }

  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(*tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  const auto controlAlternative =
      matchOperation.alternative(constantOperation->Representation().to_uint());

  auto & controlConstantResult = rvsdg::ControlConstantOperation::create(
      *operand.region(),
      matchOperation.nalternatives(),
      controlAlternative);

  return std::vector({ &controlConstantResult });
}

std::optional<std::vector<rvsdg::Output *>>
NodeNormalizations::tryFoldSExtConstant(
    const SExtOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  const auto & resultRepresentation =
      constantOperation->Representation().sext(operation.ndstbits() - operation.nsrcbits());

  auto & result = IntegerConstantOperation::createNode(*operand.region(), resultRepresentation);
  return std::vector<rvsdg::Output *>({ result.output(0) });
}

std::optional<std::vector<rvsdg::Output *>>
NodeNormalizations::tryFoldZExtConstant(
    const ZExtOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  const auto & resultRepresentation =
      constantOperation->Representation().zext(operation.ndstbits() - operation.nsrcbits());

  auto & result = IntegerConstantOperation::createNode(*operand.region(), resultRepresentation);
  return std::vector<rvsdg::Output *>({ result.output(0) });
}

}
