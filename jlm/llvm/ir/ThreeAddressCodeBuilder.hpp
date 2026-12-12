/*
 * Copyright 2026 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_LLVM_IR_THREE_ADDRESS_CODE_BUILDER_HPP
#define JLM_LLVM_IR_THREE_ADDRESS_CODE_BUILDER_HPP

#include <jlm/llvm/ir/operators/AggregateOperations.hpp>
#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/ArithmeticWithOverflowIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/BitManipulationIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
#include <jlm/llvm/ir/operators/FloatingPointMinMaxIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/FloatingPointTestIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/GeneralIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/IOBarrier.hpp>
#include <jlm/llvm/ir/operators/Load.hpp>
#include <jlm/llvm/ir/operators/MatchOperation.hpp>
#include <jlm/llvm/ir/operators/MemoryStateOperations.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/operators/SpecializedArithmeticIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/StdLibIntrinsicOperations.hpp>
#include <jlm/llvm/ir/operators/Store.hpp>

#include <utility>

namespace jlm::llvm
{

/**
 * Named access to the three-address-code factories provided by LLVM operations.
 */
class ThreeAddressCodeBuilder final
{
public:
  ThreeAddressCodeBuilder() = delete;

  static std::unique_ptr<ThreeAddressCode>
  createExtractValueTac(const Variable * aggregate, const std::vector<unsigned> & indices)
  {
    auto op = std::make_unique<ExtractValueOperation>(aggregate->Type(), indices);
    return ThreeAddressCode::create(std::move(op), { aggregate });
  }

  static std::unique_ptr<ThreeAddressCode>
  createInsertValueTac(
      const Variable & aggregateOperand,
      const Variable & valueOperand,
      std::vector<unsigned> indices)
  {
    auto insertValueOperation = InsertValueOperation::create(
        aggregateOperand.Type(),
        valueOperand.Type(),
        std::move(indices));
    return ThreeAddressCode::create(
        std::move(insertValueOperation),
        { &aggregateOperand, &valueOperand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createSAddWithOverflowTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<SAddWithOverflowOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createUAddWithOverflowTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<UAddWithOverflowOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createSSubWithOverflowTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<SSubWithOverflowOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createSMulWithOverflowTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<SMulWithOverflowOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createUMulWithOverflowTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<UMulWithOverflowOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createFShlTac(const Variable & operand1, const Variable & operand2, const Variable & operand3)
  {
    auto operation = std::make_unique<FShlOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2, &operand3 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createBSwapTac(const Variable & operand)
  {
    auto operation = std::make_unique<BSwapOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createCtlzTac(const Variable & operand, const Variable & isZeroPoison)
  {
    auto operation = std::make_unique<CtlzOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand, &isZeroPoison });
  }

  static std::unique_ptr<ThreeAddressCode>
  createCttzTac(const Variable & operand, const Variable & isZeroPoison)
  {
    auto operation = std::make_unique<CttzOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand, &isZeroPoison });
  }

  static std::unique_ptr<ThreeAddressCode>
  createCtpopTac(const Variable & operand)
  {
    auto operation = std::make_unique<CtpopOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createBitCastTac(const Variable * operand, std::shared_ptr<const jlm::rvsdg::Type> type)
  {
    auto op = std::make_unique<BitCastOperation>(operand->Type(), std::move(type));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createSExtTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & type)
  {
    auto operation = std::make_unique<SExtOperation>(operand->Type(), std::move(type));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createZExtTac(const Variable * operand, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto operation = std::make_unique<ZExtOperation>(operand->Type(), std::move(type));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createTruncTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    auto truncOperation = std::make_unique<TruncOperation>(operand->Type(), resultType);
    return ThreeAddressCode::create(std::move(truncOperation), { operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createBitToIntegerTypeTac(const Variable * operand)
  {
    auto operation = std::make_unique<BitToIntegerTypeOperation>(operand->Type());
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createIntegerToBitTypeTac(const Variable * operand)
  {
    auto operation = std::make_unique<IntegerToBitTypeOperation>(operand->Type());
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createPtrToIntTac(const Variable * argument, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto pt = std::dynamic_pointer_cast<const PointerType>(argument->Type());
    if (!pt)
      throw util::Error("expected pointer type.");

    auto bt = std::dynamic_pointer_cast<const jlm::rvsdg::BitType>(type);
    if (!bt)
      throw util::Error("expected bitstring type.");

    auto op = std::make_unique<PtrToIntOperation>(std::move(pt), std::move(bt));
    return ThreeAddressCode::create(std::move(op), { argument });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createFPExtTac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    auto op = std::make_unique<FPExtOperation>(operand->Type(), resultType);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createFPTruncTac(const Variable * operand, std::shared_ptr<const jlm::rvsdg::Type> resultType)
  {
    auto op = std::make_unique<FPTruncOperation>(operand->Type(), resultType);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createUIToFPTac(const Variable * operand, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto st = std::dynamic_pointer_cast<const jlm::rvsdg::BitType>(operand->Type());
    if (!st)
      throw util::Error("expected bits type.");

    auto rt = std::dynamic_pointer_cast<const FloatingPointType>(type);
    if (!rt)
      throw util::Error("expected floating point type.");

    auto op = std::make_unique<UIToFPOperation>(std::move(st), std::move(rt));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createSIToFPTac(const Variable * operand, const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto st = std::dynamic_pointer_cast<const jlm::rvsdg::BitType>(operand->Type());
    if (!st)
      throw util::Error("expected bits type.");

    auto rt = std::dynamic_pointer_cast<const FloatingPointType>(type);
    if (!rt)
      throw util::Error("expected floating point type.");

    auto op = std::make_unique<SIToFPOperation>(std::move(st), std::move(rt));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createIntToPtrTac(const Variable * argument)
  {
    const auto operandType = std::dynamic_pointer_cast<const rvsdg::BitType>(argument->Type());
    if (!operandType)
      throw std::logic_error("expected bitstring type.");
    auto op = std::make_unique<IntToPtrOperation>(operandType);
    return ThreeAddressCode::create(std::move(op), { argument });
  }

  static std::unique_ptr<ThreeAddressCode>
  createFPToUITac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & type)
  {
    auto operandType = std::dynamic_pointer_cast<const FloatingPointType>(operand->Type());
    if (!operandType)
      throw std::logic_error("Expected floating point type.");
    auto integerType = std::dynamic_pointer_cast<const IntegerType>(type);
    if (!integerType)
      throw std::logic_error("Expected integer type.");
    auto operation =
        std::make_unique<FPToUIOperation>(std::move(operandType), std::move(integerType));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createFPToSITac(const Variable * operand, const std::shared_ptr<const rvsdg::Type> & type)
  {
    auto operandType = std::dynamic_pointer_cast<const FloatingPointType>(operand->Type());
    if (!operandType)
      throw std::logic_error("Expected floating point type.");
    auto integerType = std::dynamic_pointer_cast<const IntegerType>(type);
    if (!integerType)
      throw std::logic_error("Expected integer type.");
    auto op = std::make_unique<FPToSIOperation>(std::move(operandType), std::move(integerType));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createControlToIntTac(
      const Variable * operand,
      const std::shared_ptr<const rvsdg::Type> & resultType)
  {
    auto controlType = std::dynamic_pointer_cast<const rvsdg::ControlType>(operand->Type());
    if (!controlType)
      throw util::Error("expected control type.");

    auto integerType = std::dynamic_pointer_cast<const IntegerType>(resultType);
    if (!integerType)
      throw util::Error("expected integer type.");

    auto operation =
        std::make_unique<ControlToIntOperation>(std::move(controlType), std::move(integerType));
    return ThreeAddressCode::create(std::move(operation), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createFunctionToPointerTac(const Variable * operand)
  {
    const auto functionType = std::dynamic_pointer_cast<const rvsdg::FunctionType>(operand->Type());
    if (!functionType)
      throw util::Error("expected function type.");

    auto op = std::make_unique<FunctionToPointerOperation>(functionType);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createPointerToFunctionTac(
      const Variable * operand,
      std::shared_ptr<const rvsdg::FunctionType> functionType)
  {
    auto op = std::make_unique<PointerToFunctionOperation>(std::move(functionType));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createFloorTac(const Variable & operand)
  {
    auto operation = std::make_unique<FloorOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createCeilTac(const Variable & operand)
  {
    auto operation = std::make_unique<CeilOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createRoundTac(const Variable & operand)
  {
    auto operation = std::make_unique<RoundOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createTruncIntrinsicTac(const Variable & operand)
  {
    auto operation = std::make_unique<TruncIntrinsicOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createCopysignTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<CopysignOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createRIntTac(const Variable & operand)
  {
    auto operation = std::make_unique<RIntOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createIsFPClassTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<IsFPClassOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createIsConstantTac(const Variable & operand)
  {
    auto operation = std::make_unique<IsConstantOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createPtrMaskTac(const Variable & ptrOperand, const Variable & maskOperand)
  {
    auto operation = std::make_unique<PtrMaskOperation>(ptrOperand.Type(), maskOperand.Type());
    return ThreeAddressCode::create(std::move(operation), { &ptrOperand, &maskOperand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createGetElementPtrTac(
      const Variable * baseAddress,
      const std::vector<const Variable *> & offsets,
      std::shared_ptr<const rvsdg::Type> gepType)
  {
    std::vector<std::shared_ptr<const rvsdg::Type>> indexTypes;
    indexTypes.reserve(offsets.size());
    for (const auto * offset : offsets)
      indexTypes.push_back(offset->Type());

    auto operation = GetElementPtrOperation::createOperation(
        baseAddress->Type(),
        indexTypes,
        std::move(gepType));
    std::vector<const Variable *> operands(1, baseAddress);
    operands.insert(operands.end(), offsets.begin(), offsets.end());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createIOBarrierTac(const Variable * value, const Variable * ioState)
  {
    auto op = std::make_unique<IOBarrierOperation>(value->Type());
    return ThreeAddressCode::create(std::move(op), { value, ioState });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createMemoryHoistBarrierTac(
      const Variable * address,
      const Variable * ioState,
      const std::size_t dereferenceableSize)
  {
    auto op = std::make_unique<MemoryHoistBarrierOperation>(dereferenceableSize);
    return ThreeAddressCode::create(std::move(op), { address, ioState });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createIntegerConstantTac(IntegerValueRepresentation representation)
  {
    auto op = std::make_unique<IntegerConstantOperation>(std::move(representation));
    return ThreeAddressCode::create(std::move(op), {});
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createLoadVolatileTac(
      const Variable * address,
      const Variable * iOState,
      const Variable * memoryState,
      std::shared_ptr<const rvsdg::Type> loadedType,
      size_t alignment)
  {
    auto operation = std::make_unique<LoadVolatileOperation>(std::move(loadedType), 1, alignment);
    return ThreeAddressCode::create(std::move(operation), { address, iOState, memoryState });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createLoadNonVolatileTac(
      const Variable * address,
      const Variable * state,
      std::shared_ptr<const rvsdg::Type> loadedType,
      size_t alignment)
  {
    auto operation =
        std::make_unique<LoadNonVolatileOperation>(std::move(loadedType), 1, alignment);
    return ThreeAddressCode::create(std::move(operation), { address, state });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createMatchTac(
      const Variable * predicate,
      std::shared_ptr<const IntegerType> integerType,
      const std::unordered_map<uint64_t, uint64_t> & mapping,
      uint64_t defaultAlternative,
      size_t numAlternatives)
  {
    auto op = std::make_unique<MatchOperation>(
        std::move(integerType),
        mapping,
        defaultAlternative,
        numAlternatives);
    return ThreeAddressCode::create(std::move(op), { predicate });
  }

  static std::unique_ptr<ThreeAddressCode>
  createMemoryStateMergeTac(const std::vector<const Variable *> & operands)
  {
    if (operands.empty())
      throw util::Error("Insufficient number of operands.");

    auto operation = std::make_unique<MemoryStateMergeOperation>(operands.size());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<ThreeAddressCode>
  createFMulAddIntrinsicTac(
      const Variable & multiplier,
      const Variable & multiplicand,
      const Variable & summand)
  {
    auto operation = std::make_unique<FMulAddIntrinsicOperation>(multiplier.Type());
    return ThreeAddressCode::create(std::move(operation), { &multiplier, &multiplicand, &summand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createMemCpyNonVolatileTac(
      const Variable * destination,
      const Variable * source,
      const Variable * length,
      const std::vector<const Variable *> & memoryStates)
  {
    std::vector<const Variable *> operands = { destination, source, length };
    operands.insert(operands.end(), memoryStates.begin(), memoryStates.end());

    auto operation =
        std::make_unique<MemCpyNonVolatileOperation>(length->Type(), memoryStates.size());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createMemCpyVolatileTac(
      const Variable & destination,
      const Variable & source,
      const Variable & length,
      const Variable & ioState,
      const std::vector<const Variable *> & memoryStates)
  {
    std::vector<const Variable *> operands = { &destination, &source, &length, &ioState };
    operands.insert(operands.end(), memoryStates.begin(), memoryStates.end());

    auto operation = std::make_unique<MemCpyVolatileOperation>(length.Type(), memoryStates.size());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<ThreeAddressCode>
  createMemSetNonVolatileTac(
      const Variable & destination,
      const Variable & value,
      const Variable & length,
      const std::vector<const Variable *> & memoryStates)
  {
    std::vector operands = { &destination, &value, &length };
    operands.insert(operands.end(), memoryStates.begin(), memoryStates.end());

    auto operation =
        std::make_unique<MemSetNonVolatileOperation>(length.Type(), memoryStates.size());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<ThreeAddressCode>
  createMemSetVolatileTac(
      const Variable & destination,
      const Variable & value,
      const Variable & length,
      const Variable & ioState,
      const std::vector<const Variable *> & memoryStates)
  {
    std::vector operands = { &destination, &value, &length, &ioState };
    operands.insert(operands.end(), memoryStates.begin(), memoryStates.end());

    auto operation = std::make_unique<MemSetVolatileOperation>(length.Type(), memoryStates.size());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<ThreeAddressCode>
  createMemMoveNonVolatileTac(
      const Variable & dest,
      const Variable & src,
      const Variable & length,
      const std::vector<const Variable *> & memoryStates)
  {
    std::vector operands = { &dest, &src, &length };
    operands.insert(operands.end(), memoryStates.begin(), memoryStates.end());

    auto operation =
        std::make_unique<MemMoveNonVolatileOperation>(length.Type(), memoryStates.size());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<ThreeAddressCode>
  createUMaxTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<UMaxOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createSMinTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<SMinOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createUMinTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<UMinOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createFAbsTac(const Variable & operand)
  {
    auto operation = std::make_unique<FAbsOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createAbsTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<AbsOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createSMaxTac(const Variable & operand1, const Variable & operand2)
  {
    auto operation = std::make_unique<SMaxOperation>(operand1.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand1, &operand2 });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createStoreNonVolatileTac(
      const Variable * address,
      const Variable * value,
      const Variable * state,
      size_t alignment)
  {
    auto storedType = value->Type();
    if (storedType->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("Expected value type");

    auto op = std::make_unique<StoreNonVolatileOperation>(storedType, 1, alignment);
    return ThreeAddressCode::create(std::move(op), { address, value, state });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createStoreVolatileTac(
      const Variable * address,
      const Variable * value,
      const Variable * ioState,
      const Variable * memoryState,
      size_t alignment)
  {
    auto storedType = value->Type();
    if (storedType->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("Expected value type");

    auto op = std::make_unique<StoreVolatileOperation>(storedType, 1, alignment);
    return ThreeAddressCode::create(std::move(op), { address, value, ioState, memoryState });
  }

  static std::unique_ptr<ThreeAddressCode>
  createAllocaTac(
      std::shared_ptr<const rvsdg::Type> allocatedType,
      const Variable * count,
      size_t alignment)
  {
    auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(count->Type());
    if (!bitType)
      throw util::Error("Expected bits type.");

    auto op =
        std::make_unique<AllocaOperation>(std::move(allocatedType), std::move(bitType), alignment);
    return ThreeAddressCode::create(std::move(op), { count });
  }

  static std::unique_ptr<ThreeAddressCode>
  createCallTac(
      const Variable * function,
      std::shared_ptr<const rvsdg::FunctionType> functionType,
      CallingConvention callingConvention,
      AttributeList attributes,
      const std::vector<const Variable *> & arguments)
  {
    auto op = std::make_unique<CallOperation>(
        std::move(functionType),
        callingConvention,
        std::move(attributes));
    std::vector<const Variable *> operands({ function });
    operands.insert(operands.end(), arguments.begin(), arguments.end());
    return ThreeAddressCode::create(std::move(op), operands);
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createSsaPhiTac(
      const std::vector<std::pair<const Variable *, ControlFlowGraphNode *>> & arguments,
      std::shared_ptr<const jlm::rvsdg::Type> type)
  {
    std::vector<ControlFlowGraphNode *> basicBlocks;
    std::vector<const Variable *> operands;
    for (const auto & argument : arguments)
    {
      basicBlocks.push_back(argument.second);
      operands.push_back(argument.first);
    }

    auto phi = std::make_unique<SsaPhiOperation>(std::move(basicBlocks), std::move(type));
    return ThreeAddressCode::create(std::move(phi), operands);
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createAssignmentTac(const Variable * rhs, const Variable * lhs)
  {
    if (rhs->type() != lhs->type())
      throw util::Error("LHS and RHS of assignment must have same type.");

    auto operation = std::make_unique<AssignmentOperation>(rhs->Type());
    return ThreeAddressCode::create(std::move(operation), { lhs, rhs });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createSelectTac(const llvm::Variable * p, const llvm::Variable * t, const llvm::Variable * f)
  {
    auto op = std::make_unique<SelectOperation>(t->Type());
    return ThreeAddressCode::create(std::move(op), { p, t, f });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createVectorSelectTac(const Variable * p, const Variable * t, const Variable * f)
  {
    auto operation = std::make_unique<VectorSelectOperation>(p, t);
    return ThreeAddressCode::create(std::move(operation), { p, t, f });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createBranchTac(size_t nalternatives, const Variable * operand)
  {
    auto op = std::make_unique<BranchOperation>(rvsdg::ControlType::Create(nalternatives));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<ThreeAddressCode>
  createConstantPointerNullTac()
  {
    return ThreeAddressCode::create(std::make_unique<ConstantPointerNullOperation>(), {});
  }

  static std::unique_ptr<ThreeAddressCode>
  createConstantDataArrayTac(
      const std::shared_ptr<const rvsdg::Type> & elementType,
      size_t numElements,
      std::vector<std::uint8_t> data)
  {
    auto op =
        std::make_unique<ConstantDataArrayOperation>(elementType, numElements, std::move(data));
    return ThreeAddressCode::create(std::move(op), {});
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createPtrCmpTac(ICmpPredicate predicateKind, const Variable * op1, const Variable * op2)
  {
    auto pt = std::dynamic_pointer_cast<const PointerType>(op1->Type());
    if (!pt)
      throw util::Error("expected pointer type.");

    auto op = std::make_unique<PtrCmpOperation>(std::move(pt), predicateKind);
    return ThreeAddressCode::create(std::move(op), { op1, op2 });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createConstantFPTac(
      const ::llvm::APFloat & constant,
      const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    return ThreeAddressCode::create(ConstantFP::create(constant, type), {});
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createFCmpTac(const fpcmp & cmp, const Variable * op1, const Variable * op2)
  {
    auto ft = std::dynamic_pointer_cast<const FloatingPointType>(op1->Type());
    if (!ft)
      throw util::Error("expected floating point type.");

    auto op = std::make_unique<FCmpOperation>(cmp, std::move(ft));
    return ThreeAddressCode::create(std::move(op), { op1, op2 });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createPoisonValueTac(const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto valueType = type;
    if (valueType->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("Expected value type.");

    auto operation = std::make_unique<PoisonValueOperation>(std::move(valueType));
    return ThreeAddressCode::create(std::move(operation), {});
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createFreezeTac(const Variable & operand)
  {
    auto operation = std::make_unique<FreezeOperation>(operand.Type());
    return ThreeAddressCode::create(std::move(operation), { &operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createFBinaryTac(const llvm::fpop & fpop, const Variable * op1, const Variable * op2)
  {
    auto ft = std::dynamic_pointer_cast<const FloatingPointType>(op1->Type());
    if (!ft)
      throw util::Error("expected floating point type.");

    auto op = std::make_unique<FBinaryOperation>(fpop, ft);
    return ThreeAddressCode::create(std::move(op), { op1, op2 });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createFNegTac(const Variable * operand)
  {
    auto type = std::dynamic_pointer_cast<const FloatingPointType>(operand->Type());
    if (!type)
      throw util::Error("expected floating point type.");

    auto op = std::make_unique<FNegOperation>(std::move(type));
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createVariadicArgumentListTac(const std::vector<const Variable *> & arguments)
  {
    std::vector<std::shared_ptr<const jlm::rvsdg::Type>> operands;
    for (const auto & argument : arguments)
      operands.push_back(argument->Type());

    auto op = std::make_unique<VariadicArgumentListOperation>(std::move(operands));
    return ThreeAddressCode::create(std::move(op), arguments);
  }

  static std::unique_ptr<ThreeAddressCode>
  createConstantStructTac(
      const std::vector<const Variable *> & elements,
      const std::shared_ptr<const rvsdg::Type> & type)
  {
    auto structType = CheckAndExtractStructType(type);

    auto op = std::make_unique<ConstantStructOperation>(std::move(structType));
    return ThreeAddressCode::create(std::move(op), elements);
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createConstantArrayTac(const std::vector<const Variable *> & elements)
  {
    if (elements.size() == 0)
      throw util::Error("expected at least one element.\n");

    auto vt = elements[0]->Type();
    if (vt->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("expected value Type.\n");

    auto op = std::make_unique<ConstantArrayOperation>(vt, elements.size());
    return ThreeAddressCode::create(std::move(op), elements);
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createConstantAggregateZeroTac(std::shared_ptr<const jlm::rvsdg::Type> type)
  {
    auto op = std::make_unique<ConstantAggregateZeroOperation>(std::move(type));
    return ThreeAddressCode::create(std::move(op), {});
  }

  static inline std::unique_ptr<llvm::ThreeAddressCode>
  createExtractElementTac(const llvm::Variable * vector, const llvm::Variable * index)
  {
    auto vt = std::dynamic_pointer_cast<const VectorType>(vector->Type());
    if (!vt)
      throw util::Error("expected vector type.");

    auto bt = std::dynamic_pointer_cast<const jlm::rvsdg::BitType>(index->Type());
    if (!bt)
      throw util::Error("expected bit type.");

    auto op = std::make_unique<ExtractElementOperation>(vt, bt);
    return ThreeAddressCode::create(std::move(op), { vector, index });
  }

  static std::unique_ptr<llvm::ThreeAddressCode>
  createShuffleVectorTac(const Variable * v1, const Variable * v2, const std::vector<int> & mask)
  {
    if (is<FixedVectorType>(v1->type()) && is<FixedVectorType>(v2->type()))
    {
      auto vt = std::static_pointer_cast<const FixedVectorType>(v1->Type());
      auto op = std::make_unique<ShuffleVectorOperation>(vt, mask);
      return ThreeAddressCode::create(std::move(op), { v1, v2 });
    }

    if (is<ScalableVectorType>(v1->type()) && is<ScalableVectorType>(v2->type()))
    {
      auto vt = std::static_pointer_cast<const ScalableVectorType>(v1->Type());
      auto op = std::make_unique<ShuffleVectorOperation>(vt, mask);
      return ThreeAddressCode::create(std::move(op), { v1, v2 });
    }

    throw util::Error("Expected vector types as operands.");
  }

  static inline std::unique_ptr<llvm::ThreeAddressCode>
  createConstantVectorTac(
      const std::vector<const Variable *> & operands,
      const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto vt = std::dynamic_pointer_cast<const VectorType>(type);
    if (!vt)
      throw util::Error("expected vector type.");

    auto op = std::make_unique<ConstantVectorOperation>(vt);
    return ThreeAddressCode::create(std::move(op), operands);
  }

  static inline std::unique_ptr<llvm::ThreeAddressCode>
  createInsertElementTac(
      const llvm::Variable * vector,
      const llvm::Variable * value,
      const llvm::Variable * index)
  {
    auto vct = std::dynamic_pointer_cast<const VectorType>(vector->Type());
    if (!vct)
      throw util::Error("expected vector type.");

    auto vt = value->Type();
    if (vt->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("expected value type.");

    auto bt = std::dynamic_pointer_cast<const jlm::rvsdg::BitType>(index->Type());
    if (!bt)
      throw util::Error("expected bit type.");

    auto op = std::make_unique<InsertElementOperation>(vct, vt, bt);
    return ThreeAddressCode::create(std::move(op), { vector, value, index });
  }

  static inline std::unique_ptr<llvm::ThreeAddressCode>
  createVectorUnaryTac(
      const rvsdg::UnaryOperation & unop,
      const llvm::Variable * operand,
      const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto vct1 = std::dynamic_pointer_cast<const VectorType>(operand->Type());
    auto vct2 = std::dynamic_pointer_cast<const VectorType>(type);
    if (!vct1 || !vct2)
      throw util::Error("expected vector type.");

    auto op = std::make_unique<VectorUnaryOperation>(unop, vct1, vct2);
    return ThreeAddressCode::create(std::move(op), { operand });
  }

  static inline std::unique_ptr<llvm::ThreeAddressCode>
  createVectorBinaryTac(
      const rvsdg::BinaryOperation & binop,
      const llvm::Variable * op1,
      const llvm::Variable * op2,
      const std::shared_ptr<const jlm::rvsdg::Type> & type)
  {
    auto vct1 = std::dynamic_pointer_cast<const VectorType>(op1->Type());
    auto vct2 = std::dynamic_pointer_cast<const VectorType>(op2->Type());
    auto vct3 = std::dynamic_pointer_cast<const VectorType>(type);
    if (!vct1 || !vct2 || !vct3)
      throw util::Error("expected vector type.");

    auto op = std::make_unique<VectorBinaryOperation>(binop, vct1, vct2, vct3);
    return ThreeAddressCode::create(std::move(op), { op1, op2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createConstantDataVectorTac(const std::vector<const Variable *> & elements)
  {
    if (elements.empty())
      throw util::Error("Expected at least one element.");

    auto vt = elements[0]->Type();
    if (vt->Kind() != rvsdg::TypeKind::Value)
      throw util::Error("Expected value type.");

    auto op = std::unique_ptr<ConstantDataVectorOperation>(
        new ConstantDataVectorOperation(FixedVectorType::Create(vt, elements.size())));
    return ThreeAddressCode::create(std::move(op), elements);
  }

  static std::unique_ptr<ThreeAddressCode>
  createMallocTac(const Variable * size, const Variable * ioState)
  {
    auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(size->Type());
    if (!bitType)
      throw std::runtime_error("Expected bits type.");
    auto op = std::make_unique<MallocOperation>(std::move(bitType));
    return ThreeAddressCode::create(std::move(op), { size, ioState });
  }

  static std::unique_ptr<ThreeAddressCode>
  createFreeTac(
      const Variable * pointer,
      const Variable * iOState,
      const std::vector<const Variable *> & memoryStates)
  {
    std::vector<const Variable *> operands;
    operands.push_back(pointer);
    operands.push_back(iOState);
    operands.insert(operands.end(), memoryStates.begin(), memoryStates.end());

    auto operation = std::make_unique<FreeOperation>(memoryStates.size());
    return ThreeAddressCode::create(std::move(operation), operands);
  }

  static std::unique_ptr<ThreeAddressCode>
  createUndefValueTac(std::shared_ptr<const jlm::rvsdg::Type> type)
  {
    auto operation = std::make_unique<UndefValueOperation>(std::move(type));
    return ThreeAddressCode::create(std::move(operation), {});
  }

  static std::unique_ptr<ThreeAddressCode>
  createUndefValueTac(std::shared_ptr<const jlm::rvsdg::Type> type, const std::string & name)
  {
    auto operation = std::make_unique<UndefValueOperation>(std::move(type));
    return ThreeAddressCode::create(std::move(operation), {}, { name });
  }

  static std::unique_ptr<ThreeAddressCode>
  createUndefValueTac(std::unique_ptr<ThreeAddressCodeVariable> result)
  {
    auto & type = result->Type();

    std::vector<std::unique_ptr<ThreeAddressCodeVariable>> results;
    results.push_back(std::move(result));

    auto operation = std::make_unique<UndefValueOperation>(type);
    return ThreeAddressCode::create(std::move(operation), {}, std::move(results));
  }

  static std::unique_ptr<ThreeAddressCode>
  createIntegerAddTac(const Variable * operand1, const Variable * operand2)
  {
    const auto & type = *util::assertedCast<const rvsdg::BitType>(operand1->Type().get());
    auto operation = std::make_unique<IntegerAddOperation>(type.nbits());
    return ThreeAddressCode::create(std::move(operation), { operand1, operand2 });
  }

  static std::unique_ptr<ThreeAddressCode>
  createIntegerAddTac(const Variable & operand1, const Variable & operand2)
  {
    return createIntegerAddTac(&operand1, &operand2);
  }
};

}

#endif
