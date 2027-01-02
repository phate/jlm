/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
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

  auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<IntegerConstantOperation>(tracedOperand);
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

std::optional<std::vector<rvsdg::Output *>>
NodeNormalizations::tryFoldTruncConstant(
    const TruncOperation & operation,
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
      constantOperation->Representation().trunc(operation.ndstbits());

  auto & result = IntegerConstantOperation::createNode(*operand.region(), resultRepresentation);
  return std::vector<rvsdg::Output *>({ result.output(0) });
}

static const ::llvm::fltSemantics &
mapToLlvmFltSemantics(const fpsize size)
{
  switch (size)
  {
  case fpsize::half:
    return ::llvm::APFloat::IEEEhalf();
  case fpsize::bfloat:
    return ::llvm::APFloat::BFloat();
  case fpsize::flt:
    return ::llvm::APFloat::IEEEsingle();
  case fpsize::dbl:
    return ::llvm::APFloat::IEEEdouble();
  case fpsize::x86fp80:
    return ::llvm::APFloat::x87DoubleExtended();
  case fpsize::fp128:
    return ::llvm::APFloat::IEEEquad();
  default:
    JLM_UNREACHABLE("Unknown float size");
  }
}

std::optional<std::vector<rvsdg::Output *>>
NodeNormalizations::tryFoldFPExtConstant(
    const FPExtOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<ConstantFP>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  bool ignored = false;
  ::llvm::APFloat resultRepresentation = constantOperation->constant();
  resultRepresentation.convert(
      mapToLlvmFltSemantics(operation.dstsize()),
      ::llvm::APFloat::rmNearestTiesToEven,
      &ignored);

  auto & resultNode =
      ConstantFP::createNode(*operand.region(), operation.dstsize(), resultRepresentation);

  return std::vector<rvsdg::Output *>({ resultNode.output(0) });
}

std::optional<std::vector<rvsdg::Output *>>
NodeNormalizations::tryFoldFPTruncConstant(
    const FPTruncOperation & operation,
    const std::vector<rvsdg::Output *> & operands)
{
  JLM_ASSERT(operands.size() == 1);
  auto & operand = *operands[0];

  const auto & tracedOperand = llvm::traceOutput(operand, true);
  auto [constantNode, constantOperation] =
      rvsdg::TryGetSimpleNodeAndOptionalOp<ConstantFP>(tracedOperand);
  if (!constantOperation)
    return std::nullopt;

  bool ignored = false;
  ::llvm::APFloat resultRepresentation = constantOperation->constant();
  resultRepresentation.convert(
      mapToLlvmFltSemantics(operation.dstsize()),
      ::llvm::APFloat::rmNearestTiesToEven,
      &ignored);

  auto & resultNode =
      ConstantFP::createNode(*operand.region(), operation.dstsize(), resultRepresentation);

  return std::vector<rvsdg::Output *>({ resultNode.output(0) });
}

}
