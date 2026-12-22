/*
 * Copyright 2024 Louis Maurin <louis7maurin@gmail.com>
 * Copyright 2023 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/operators/AggregateOperations.hpp>
#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/ConversionOperations.hpp>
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
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/mlir/frontend/MlirToJlmConverter.hpp>
#include <jlm/mlir/MLIRAttributes.hpp>
#include <jlm/mlir/MLIRConverterCommon.hpp>
#include <jlm/rvsdg/bitstring/constant.hpp>
#include <jlm/rvsdg/FunctionType.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/util/common.hpp>

#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/Verifier.h>
#include <mlir/Parser/Parser.h>
#include <mlir/Transforms/TopologicalSortUtils.h>

#include <unordered_map>

namespace jlm::mlir
{

namespace
{

rvsdg::Output *
convertBitOutputToInteger(rvsdg::Output & output)
{
  if (const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(output.Type()))
  {
    return llvm::BitToIntegerTypeOperation::createNode(
               output,
               llvm::IntegerType::create(bitType->nbits()))
        .output(0);
  }

  return &output;
}

}

std::unique_ptr<llvm::LlvmRvsdgModule>
MlirToJlmConverter::ReadAndConvertMlir(const util::FilePath & filePath)
{
  auto config = ::mlir::ParserConfig(Context_.get());
  std::unique_ptr<::mlir::Block> block = std::make_unique<::mlir::Block>();
  auto result = ::mlir::parseSourceFile(filePath.to_str(), block.get(), config);
  if (result.failed())
  {
    // Parsing reports the error through the MLIRContext's diagnostic handler, so this is the only
    // report the caller gets.
    throw util::Error("Parsing MLIR input file failed.");
  }
  return ConvertMlir(block);
}

std::unique_ptr<llvm::LlvmRvsdgModule>
MlirToJlmConverter::ConvertMlir(std::unique_ptr<::mlir::Block> & block)
{
  // The conversion below assumes a verified graph
  std::string message;
  ::mlir::ScopedDiagnosticHandler handler(
      Context_.get(),
      [&](::mlir::Diagnostic & diagnostic)
      {
        message = diagnostic.str();
        return ::mlir::success();
      });
  for (auto & operation : block->getOperations())
  {
    if (failed(::mlir::verify(&operation)))
    {
      throw util::Error(util::strfmt("MLIR verification failed: ", message));
    }
  }

  auto & topNode = block->front();
  if (auto module = ::mlir::dyn_cast<::mlir::ModuleOp>(topNode))
  {
    auto & newTopNode = module.getBodyRegion().front().front();
    auto omegaNode = ::mlir::dyn_cast<::mlir::rvsdg::OmegaNode>(newTopNode);
    if (!omegaNode)
    {
      JLM_UNREACHABLE("frontend : Top node in module op is not an OmegaNode.");
    }
    return ConvertOmega(omegaNode);
  }
  auto omegaNode = ::mlir::dyn_cast<::mlir::rvsdg::OmegaNode>(topNode);
  if (!omegaNode)
  {
    JLM_UNREACHABLE("frontend : Top node is not an OmegaNode.");
  }
  return ConvertOmega(omegaNode);
}

std::unique_ptr<llvm::LlvmRvsdgModule>
MlirToJlmConverter::ConvertOmega(::mlir::rvsdg::OmegaNode & omegaNode)
{
  auto rvsdgModule =
      llvm::LlvmRvsdgModule::Create(util::FilePath(""), std::string(), std::string());
  auto & graph = rvsdgModule->Rvsdg();
  auto & root = graph.GetRootRegion();

  // Convert all operations in the omega's region.
  auto resultOutputs = ConvertRegion(omegaNode.getRegion(), root);

  // Get the OmegaResult terminator to extract export names.
  auto & omegaBlock = omegaNode.getRegion().front();
  ::mlir::Operation * terminator = omegaBlock.getTerminator();
  auto omegaResult = ::mlir::dyn_cast<::mlir::rvsdg::OmegaResult>(terminator);
  JLM_ASSERT(omegaResult != nullptr);

  // Get the exported names from OmegaResult
  auto exportNames = omegaResult.getExportNames();
  // All omega results should have an exported name
  JLM_ASSERT(resultOutputs.size() == exportNames.size());

  // Register OmegaResult outputs as RVSDG root region exports (GraphExport).
  // The resultOutputs vector is populated by ConvertBlock() which extracts the operands
  // from the OmegaResult terminator operation.
  for (size_t i = 0; i < resultOutputs.size(); ++i)
  {
    if (auto nameAttr = exportNames[i].dyn_cast_or_null<::mlir::StringAttr>())
    {
      rvsdg::GraphExport::Create(*resultOutputs[i], nameAttr.getValue().str());
    }
    else
    {
      JLM_UNREACHABLE("All omega results should have a name.");
    }
  }

  return rvsdgModule;
}

::llvm::SmallVector<jlm::rvsdg::Output *>
MlirToJlmConverter::ConvertRegion(::mlir::Region & region, rvsdg::Region & rvsdgRegion)
{
  // MLIR use blocks as the innermost "container"
  // In the RVSDG Dialect a region should contain one and only one block
  JLM_ASSERT(region.getBlocks().size() == 1);
  return ConvertBlock(region.front(), rvsdgRegion);
}

::llvm::SmallVector<jlm::rvsdg::Output *>
MlirToJlmConverter::GetConvertedInputs(
    ::mlir::Operation & mlirOp,
    const std::unordered_map<void *, rvsdg::Output *> & outputMap)
{
  ::llvm::SmallVector<jlm::rvsdg::Output *> inputs;
  for (::mlir::Value operand : mlirOp.getOperands())
  {
    auto key = operand.getAsOpaquePointer();
    JLM_ASSERT(outputMap.find(key) != outputMap.end());
    inputs.push_back(outputMap.at(key));
  }
  return inputs;
}

::llvm::SmallVector<jlm::rvsdg::Output *>
MlirToJlmConverter::ConvertBlock(::mlir::Block & block, rvsdg::Region & rvsdgRegion)
{
  ::mlir::sortTopologically(&block);

  // Create an RVSDG node for each MLIR operation and store the mapping from
  // MLIR values to RVSDG outputs in a hash map for easy lookup
  std::unordered_map<void *, rvsdg::Output *> outputMap;

  for (size_t i = 0; i < block.getNumArguments(); i++)
  {
    auto arg = block.getArgument(i);
    auto key = arg.getAsOpaquePointer();
    outputMap[key] = rvsdgRegion.argument(i);
  }

  for (auto & mlirOp : block.getOperations())
  {
    if (auto argument = ::mlir::dyn_cast<::mlir::rvsdg::OmegaArgument>(mlirOp))
    {
      auto valueType = argument.getValueType();
      auto importedType = argument.getImportedValue().getType();
      auto jlmValueType = ConvertType(valueType);
      auto jlmImportedType = ConvertType(importedType);

      auto name = argument.getNameAttr().cast<::mlir::StringAttr>().str();
      auto linkage =
          llvm::linkageFromString(argument.getLinkageAttr().cast<::mlir::StringAttr>().str());
      // FIXME: Calling convention, constantness and alignment are currently
      // not supported in the MLIR dialect.
      rvsdg::Output * jlmArgument = [&]() -> rvsdg::Output *
      {
        if (auto functionType =
                std::dynamic_pointer_cast<const rvsdg::FunctionType>(jlmImportedType))
        {
          return &llvm::LlvmFunctionImport::create(
              *rvsdgRegion.graph(),
              std::move(functionType),
              std::move(name),
              linkage,
              llvm::CallingConvention::Default,
              llvm::AttributeList::createEmptyList());
        }

        return &llvm::LlvmGlobalVariableImport::create(
            *rvsdgRegion.graph(),
            std::move(jlmValueType),
            std::move(jlmImportedType),
            std::move(name),
            linkage,
            false,
            1);
      }();

      auto key = argument.getResult().getAsOpaquePointer();
      outputMap[key] = jlmArgument;
    }
    else if (::mlir::isa<::mlir::rvsdg::OmegaResult>(mlirOp))
    {
      // OmegaResult is handled as the block terminator in ConvertBlock.
      // Skip it here to avoid processing it as a regular operation.
      continue;
    }
    else
    {
      ::llvm::SmallVector<jlm::rvsdg::Output *> inputs = GetConvertedInputs(mlirOp, outputMap);

      auto outputs = ConvertOperation(mlirOp, rvsdgRegion, inputs);
      for (size_t i = 0; i < mlirOp.getNumResults(); i++)
      {
        auto result = mlirOp.getResult(i);
        auto key = result.getAsOpaquePointer();
        outputMap[key] = outputs[i];
      }
    }
  }

  // The results of the region/block are encoded in the terminator operation
  ::mlir::Operation * terminator = block.getTerminator();

  return GetConvertedInputs(*terminator, outputMap);
}

rvsdg::Node *
MlirToJlmConverter::ConvertCmpIOp(
    ::mlir::arith::CmpIOp & CompOp,
    const ::llvm::SmallVector<rvsdg::Output *> & inputs,
    size_t nbits)
{
  if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::eq)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerEqOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::ne)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerNeOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::sge)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerSgeOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::sgt)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerSgtOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::sle)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerSleOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::slt)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerSltOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::uge)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerUgeOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::ugt)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerUgtOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::ule)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerUleOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else if (CompOp.getPredicate() == ::mlir::arith::CmpIPredicate::ult)
  {
    auto & comparisonNode =
        jlm::llvm::IntegerUltOperation::createNode(nbits, *inputs[0], *inputs[1]);
    return &jlm::llvm::IntegerToBitTypeOperation::createNode(
        *comparisonNode.output(0),
        rvsdg::BitType::Create(1));
  }
  else
  {
    JLM_UNREACHABLE("frontend : Unknown comparison predicate.");
  }
}

static std::unique_ptr<rvsdg::BinaryOperation>
ConvertVectorICmpPredicate(const ::mlir::LLVM::ICmpPredicate predicate, const size_t numBits)
{
  switch (predicate)
  {
  case ::mlir::LLVM::ICmpPredicate::eq:
    return std::make_unique<jlm::llvm::IntegerEqOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::ne:
    return std::make_unique<jlm::llvm::IntegerNeOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::sge:
    return std::make_unique<jlm::llvm::IntegerSgeOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::sgt:
    return std::make_unique<jlm::llvm::IntegerSgtOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::sle:
    return std::make_unique<jlm::llvm::IntegerSleOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::slt:
    return std::make_unique<jlm::llvm::IntegerSltOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::uge:
    return std::make_unique<jlm::llvm::IntegerUgeOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::ugt:
    return std::make_unique<jlm::llvm::IntegerUgtOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::ule:
    return std::make_unique<jlm::llvm::IntegerUleOperation>(numBits);
  case ::mlir::LLVM::ICmpPredicate::ult:
    return std::make_unique<jlm::llvm::IntegerUltOperation>(numBits);
  default:
    throw util::Error("frontend : Unknown llvm.icmp predicate.");
  }
}

static rvsdg::Node *
ConvertVectorICmpOp(
    ::mlir::LLVM::ICmpOp & operation,
    const llvm::VectorType & operandType,
    const ::llvm::SmallVector<rvsdg::Output *> & inputs)
{
  // The LLVM frontend converts the bit operands to the integer type, compares lane-wise, and
  // converts the comparison result back, so recreate that structure.
  const auto numBits = std::dynamic_pointer_cast<const rvsdg::BitType>(operandType.Type())->nbits();
  const auto size = operandType.size();

  std::shared_ptr<const llvm::VectorType> integerVectorType;
  std::shared_ptr<const llvm::VectorType> integerResultVectorType;
  std::shared_ptr<const llvm::VectorType> bitResultVectorType;
  if (dynamic_cast<const llvm::FixedVectorType *>(&operandType))
  {
    integerVectorType = llvm::FixedVectorType::Create(llvm::IntegerType::create(numBits), size);
    integerResultVectorType = llvm::FixedVectorType::Create(llvm::IntegerType::create(1), size);
    bitResultVectorType = llvm::FixedVectorType::Create(rvsdg::BitType::Create(1), size);
  }
  else
  {
    integerVectorType = llvm::ScalableVectorType::Create(llvm::IntegerType::create(numBits), size);
    integerResultVectorType = llvm::ScalableVectorType::Create(llvm::IntegerType::create(1), size);
    bitResultVectorType = llvm::ScalableVectorType::Create(rvsdg::BitType::Create(1), size);
  }

  auto & bitToInteger1 = llvm::BitToIntegerTypeOperation::createNode(*inputs[0], integerVectorType);
  auto & bitToInteger2 = llvm::BitToIntegerTypeOperation::createNode(*inputs[1], integerVectorType);

  auto predicateOperation = ConvertVectorICmpPredicate(operation.getPredicate(), numBits);
  auto & laneWiseCompare = rvsdg::SimpleNode::Create(
      *inputs[0]->region(),
      std::make_unique<llvm::VectorBinaryOperation>(
          *predicateOperation,
          integerVectorType,
          integerVectorType,
          integerResultVectorType),
      { bitToInteger1.output(0), bitToInteger2.output(0) });

  return &llvm::IntegerToBitTypeOperation::createNode(
      *laneWiseCompare.output(0),
      bitResultVectorType);
}

rvsdg::Node *
MlirToJlmConverter::ConvertICmpOp(
    ::mlir::LLVM::ICmpOp & operation,
    rvsdg::Region &,
    const ::llvm::SmallVector<rvsdg::Output *> & inputs)
{
  /*
   * LLVM IR compares integers and pointers with the same icmp instruction, and the LLVM dialect
   * mirrors that, so the operand type alone says which comparison an icmp encodes. Route on it
   * rather than assume: integer operands convert to the integer comparison operations, pointer
   * operands to a PtrCmpOperation. The backend pairs with this by emitting an icmp only for
   * pointer comparisons, but the instruction is the dialect's canonical integer comparison too,
   * so input this converter did not produce may use it either way.
   */
  if (rvsdg::is<llvm::PointerType>(inputs[0]->Type())
      != rvsdg::is<llvm::PointerType>(inputs[1]->Type()))
  {
    throw util::Error("frontend : llvm.icmp operands have different types.");
  }

  if (!rvsdg::is<llvm::PointerType>(inputs[0]->Type()))
  {
    if (auto vectorType = std::dynamic_pointer_cast<const llvm::VectorType>(inputs[0]->Type()))
    {
      return ConvertVectorICmpOp(operation, *vectorType, inputs);
    }

    auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(inputs[0]->Type());
    if (!bitType)
    {
      throw util::Error(util::strfmt(
          "frontend : llvm.icmp operand type '",
          inputs[0]->Type()->debug_string(),
          "' is neither a pointer nor an integer."));
    }

    const auto nbits = bitType->nbits();
    if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::eq)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerEqOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::ne)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerNeOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::sge)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerSgeOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::sgt)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerSgtOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::sle)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerSleOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::slt)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerSltOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::uge)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerUgeOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::ugt)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerUgtOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::ule)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerUleOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else if (operation.getPredicate() == ::mlir::LLVM::ICmpPredicate::ult)
    {
      auto & comparisonNode =
          jlm::llvm::IntegerUltOperation::createNode(nbits, *inputs[0], *inputs[1]);
      return &jlm::llvm::IntegerToBitTypeOperation::createNode(
          *comparisonNode.output(0),
          rvsdg::BitType::Create(1));
    }
    else
    {
      JLM_UNREACHABLE("frontend : Unknown comparison predicate.");
    }
  }

  static const std::unordered_map<::mlir::LLVM::ICmpPredicate, llvm::ICmpPredicate> predicates = {
    { ::mlir::LLVM::ICmpPredicate::eq, llvm::ICmpPredicate::Eq },
    { ::mlir::LLVM::ICmpPredicate::ne, llvm::ICmpPredicate::Ne },
    { ::mlir::LLVM::ICmpPredicate::sge, llvm::ICmpPredicate::Sge },
    { ::mlir::LLVM::ICmpPredicate::sgt, llvm::ICmpPredicate::Sgt },
    { ::mlir::LLVM::ICmpPredicate::sle, llvm::ICmpPredicate::Sle },
    { ::mlir::LLVM::ICmpPredicate::slt, llvm::ICmpPredicate::Slt },
    { ::mlir::LLVM::ICmpPredicate::ult, llvm::ICmpPredicate::Ult },
    { ::mlir::LLVM::ICmpPredicate::ule, llvm::ICmpPredicate::Ule },
    { ::mlir::LLVM::ICmpPredicate::ugt, llvm::ICmpPredicate::Ugt },
    { ::mlir::LLVM::ICmpPredicate::uge, llvm::ICmpPredicate::Uge },
  };
  const auto predicate = predicates.at(operation.getPredicate());
  return &llvm::PtrCmpOperation::createNode(predicate, *inputs[0], *inputs[1]);
}

rvsdg::Node *
MlirToJlmConverter::ConvertFPBinaryNode(
    const ::mlir::Operation & mlirOperation,
    const ::llvm::SmallVector<rvsdg::Output *> & inputs)
{
  if (inputs.size() != 2)
    return nullptr;
  auto op = llvm::fpop::add;
  auto size = llvm::fpsize::half;
  if (auto castedOp = ::mlir::dyn_cast<::mlir::arith::AddFOp>(&mlirOperation))
  {
    op = llvm::fpop::add;
    size = ConvertFPSize(castedOp.getType().cast<::mlir::FloatType>().getWidth());
  }
  else if (auto castedOp = ::mlir::dyn_cast<::mlir::arith::SubFOp>(&mlirOperation))
  {
    op = llvm::fpop::sub;
    size = ConvertFPSize(castedOp.getType().cast<::mlir::FloatType>().getWidth());
  }
  else if (auto castedOp = ::mlir::dyn_cast<::mlir::arith::MulFOp>(&mlirOperation))
  {
    op = llvm::fpop::mul;
    size = ConvertFPSize(castedOp.getType().cast<::mlir::FloatType>().getWidth());
  }
  else if (auto castedOp = ::mlir::dyn_cast<::mlir::arith::DivFOp>(&mlirOperation))
  {
    op = llvm::fpop::div;
    size = ConvertFPSize(castedOp.getType().cast<::mlir::FloatType>().getWidth());
  }
  else if (auto castedOp = ::mlir::dyn_cast<::mlir::arith::RemFOp>(&mlirOperation))
  {
    op = llvm::fpop::mod;
    size = ConvertFPSize(castedOp.getType().cast<::mlir::FloatType>().getWidth());
  }
  else
  {
    return nullptr;
  }
  return &rvsdg::CreateOpNode<llvm::FBinaryOperation>({ inputs[0], inputs[1] }, op, size);
}

llvm::fpcmp
MlirToJlmConverter::TryConvertFPCMP(const ::mlir::arith::CmpFPredicate & op)
{
  const auto & map = GetFpCmpPredicateMap();
  return map.LookupKey(op);
}

rvsdg::Node *
MlirToJlmConverter::ConvertBitBinaryNode(
    ::mlir::Operation & mlirOperation,
    const ::llvm::SmallVector<rvsdg::Output *> & inputs)
{
  if (inputs.size() != 2 || mlirOperation.getNumResults() != 1)
    return nullptr;

  auto type = mlirOperation.getResult(0).getType();

  size_t width = 0;
  if (type.isa<::mlir::IntegerType>())
  {
    auto integerType = type.cast<::mlir::IntegerType>();
    width = integerType.getWidth();
  }
  else if (type.isIndex())
  {
    width = MlirToJlmConverter::GetIndexBitWidth();
  }
  else
  {
    return nullptr;
  }

  if (::mlir::isa<::mlir::arith::AddIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerAddOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::SubIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerSubOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::MulIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerMulOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::DivSIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerSDivOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::DivUIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerUDivOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::RemSIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerSRemOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::RemUIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerURemOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::LLVM::ShlOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerShlOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::LLVM::AShrOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerAShrOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::LLVM::LShrOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerLShrOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::AndIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerAndOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::OrIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerOrOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else if (::mlir::isa<::mlir::arith::XOrIOp>(mlirOperation))
  {
    return &jlm::llvm::IntegerXorOperation::createNode(width, *inputs[0], *inputs[1]);
  }
  else
  {
    return nullptr;
  }
}

static std::vector<llvm::MemoryNodeId>
arrayAttrToMemoryNodeIds(::mlir::ArrayAttr arrayAttr)
{
  std::vector<llvm::MemoryNodeId> memoryNodeIds;
  for (auto memoryNodeId : arrayAttr)
  {
    memoryNodeIds.push_back(memoryNodeId.cast<::mlir::IntegerAttr>().getInt());
  }
  return memoryNodeIds;
}

std::vector<jlm::rvsdg::Output *>
MlirToJlmConverter::ConvertOperation(
    ::mlir::Operation & mlirOperation,
    rvsdg::Region & rvsdgRegion,
    const ::llvm::SmallVector<rvsdg::Output *> & inputs)
{

  // ** region Arithmetic Integer Operation **
  auto convertedBitBinaryNode = ConvertBitBinaryNode(mlirOperation, inputs);
  // If the operation was converted it means it has been casted to a bit binary operation
  if (convertedBitBinaryNode)
  {
    return rvsdg::outputs(convertedBitBinaryNode);
  }
  // ** endregion Arithmetic Integer Operation **

  // ** region Arithmetic Float Operation **
  auto convertedFloatBinaryNode = ConvertFPBinaryNode(mlirOperation, inputs);
  // If the operation was converted it means it has been casted to a fp binary operation
  if (convertedFloatBinaryNode)
  {
    return rvsdg::outputs(convertedFloatBinaryNode);
  }

  if (::mlir::isa<::mlir::LLVM::FMulAddOp>(&mlirOperation))
  {
    return rvsdg::outputs(
        &llvm::FMulAddIntrinsicOperation::CreateNode(*inputs[0], *inputs[1], *inputs[2]));
  }
  // ** endregion Arithmetic Float Operation **

  if (auto castedOp = ::mlir::dyn_cast<::mlir::arith::ExtUIOp>(&mlirOperation))
  {
    ::mlir::Type type = castedOp.getType();
    return {
      &llvm::ZExtOperation::create(type.cast<::mlir::IntegerType>().getWidth(), *inputs[0])
    };
  }
  else if (auto castedOp = ::mlir::dyn_cast<::mlir::arith::ExtSIOp>(&mlirOperation))
  {
    return { &llvm::SExtOperation::create(
        castedOp.getType().cast<::mlir::IntegerType>().getWidth(),
        *inputs[0]) };
  }
  else if (auto sextOp = ::mlir::dyn_cast<::mlir::LLVM::SExtOp>(&mlirOperation))
  {
    if (auto srcVectorType = std::dynamic_pointer_cast<const llvm::VectorType>(inputs[0]->Type()))
    {
      const auto dstVectorType =
          std::dynamic_pointer_cast<const llvm::VectorType>(ConvertType(sextOp.getType()));
      const auto srcBits =
          std::dynamic_pointer_cast<const rvsdg::BitType>(srcVectorType->Type())->nbits();
      const auto dstBits =
          std::dynamic_pointer_cast<const rvsdg::BitType>(dstVectorType->Type())->nbits();

      std::shared_ptr<const llvm::VectorType> srcIntegerVectorType;
      std::shared_ptr<const llvm::VectorType> dstIntegerVectorType;
      if (dynamic_cast<const llvm::FixedVectorType *>(srcVectorType.get()))
      {
        srcIntegerVectorType = llvm::FixedVectorType::Create(
            llvm::IntegerType::create(srcBits),
            srcVectorType->size());
        dstIntegerVectorType = llvm::FixedVectorType::Create(
            llvm::IntegerType::create(dstBits),
            srcVectorType->size());
      }
      else
      {
        srcIntegerVectorType = llvm::ScalableVectorType::Create(
            llvm::IntegerType::create(srcBits),
            srcVectorType->size());
        dstIntegerVectorType = llvm::ScalableVectorType::Create(
            llvm::IntegerType::create(dstBits),
            srcVectorType->size());
      }

      auto & bitToInteger =
          llvm::BitToIntegerTypeOperation::createNode(*inputs[0], srcIntegerVectorType);
      auto & sext = rvsdg::CreateOpNode<llvm::VectorUnaryOperation>(
          { bitToInteger.output(0) },
          llvm::SExtOperation(
              llvm::IntegerType::create(srcBits),
              llvm::IntegerType::create(dstBits)),
          srcIntegerVectorType,
          dstIntegerVectorType);
      return {
        llvm::IntegerToBitTypeOperation::createNode(*sext.output(0), dstVectorType).output(0)
      };
    }

    return { &llvm::SExtOperation::create(
        sextOp.getType().cast<::mlir::IntegerType>().getWidth(),
        *inputs[0]) };
  }
  else if (auto extractElementOp = ::mlir::dyn_cast<::mlir::LLVM::ExtractElementOp>(&mlirOperation))
  {
    const auto vectorType = std::dynamic_pointer_cast<const llvm::VectorType>(inputs[0]->Type());
    auto index = inputs[1];
    if (const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(index->Type()))
    {
      index = llvm::BitToIntegerTypeOperation::createNode(
                  *index,
                  llvm::IntegerType::create(bitType->nbits()))
                  .output(0);
    }
    const auto indexType = std::dynamic_pointer_cast<const llvm::IntegerType>(index->Type());
    if (!indexType)
      throw util::Error("expected integer index type.");
    return { rvsdg::CreateOpNode<llvm::ExtractElementOperation>(
                 { inputs[0], index },
                 vectorType,
                 indexType)
                 .output(0) };
  }
  else if (auto sitofpOp = ::mlir::dyn_cast<::mlir::arith::SIToFPOp>(&mlirOperation))
  {
    auto mlirOutputType = sitofpOp.getType();
    auto rt = std::dynamic_pointer_cast<const llvm::FloatingPointType>(ConvertType(mlirOutputType));

    return rvsdg::outputs(&llvm::SIToFPOperation::createNode(*inputs[0], std::move(rt)));
  }

  else if (::mlir::isa<::mlir::rvsdg::OmegaNode>(&mlirOperation))
  {
    // Omega doesn't have a corresponding RVSDG node, so we return an empty vector
    return {};
  }
  else if (::mlir::isa<::mlir::rvsdg::LambdaNode>(&mlirOperation))
  {
    return rvsdg::outputs(ConvertLambda(mlirOperation, rvsdgRegion, inputs));
  }
  else if (auto callOp = ::mlir::dyn_cast<::mlir::jlm::Call>(&mlirOperation))
  {
    std::vector<std::shared_ptr<const rvsdg::Type>> argumentTypes;
    for (auto arg : callOp.getArgs())
    {
      auto type = arg.getType();
      argumentTypes.push_back(ConvertType(type));
    }
    argumentTypes.push_back(llvm::IOStateType::Create());
    argumentTypes.push_back(llvm::MemoryStateType::Create());

    std::vector<std::shared_ptr<const rvsdg::Type>> resultTypes;
    for (auto res : callOp.getResults())
    {
      auto type = res.getType();
      resultTypes.push_back(ConvertType(type));
    }

    if (inputs.size() != 1 + argumentTypes.size())
      throw std::runtime_error("Function call should take target and parameters as input");
    const auto functionType = rvsdg::FunctionType::Create(argumentTypes, resultTypes);

    const auto target = inputs[0];
    const auto arguments = std::vector(std::next(inputs.begin()), inputs.end());

    auto convertType = [this](const ::mlir::Type & type)
    {
      return ConvertType(type);
    };
    auto parameterAttributes = DeserializeArgumentAttributes(callOp.getArgAttrsAttr(), convertType);
    auto attributeList = llvm::AttributeList(
        DeserializeFunctionAttributes(mlirOperation, convertType),
        DeserializeReturnAttributes(callOp.getResAttrsAttr(), convertType),
        std::move(parameterAttributes));

    return llvm::CallOperation::Create(
        target,
        std::move(functionType),
        DeserializeCallingConventionString(callOp.getCconvAttr()),
        std::move(attributeList),
        arguments);
  }
  else if (auto constant = ::mlir::dyn_cast<::mlir::arith::ConstantIntOp>(&mlirOperation))
  {
    auto type = constant.getType();
    JLM_ASSERT(type.getTypeID() == ::mlir::IntegerType::getTypeID());
    auto integerType = ::mlir::cast<::mlir::IntegerType>(type);

    return rvsdg::outputs(&jlm::llvm::IntegerConstantOperation::Create(
        rvsdgRegion,
        integerType.getWidth(),
        constant.value()));
  }
  else if (auto constant = ::mlir::dyn_cast<::mlir::arith::ConstantFloatOp>(&mlirOperation))
  {
    auto type = constant.getType();
    if (!::mlir::isa<::mlir::FloatType>(type))
      JLM_UNREACHABLE("Expected FloatType for ConstantFloatOp operation.");
    auto floatType = ::mlir::cast<::mlir::FloatType>(type);

    auto size = ConvertFPSize(floatType.getWidth());
    return rvsdg::outputs(
        &rvsdg::CreateOpNode<llvm::ConstantFP>(rvsdgRegion, size, constant.value()));
  }

  // RVSDG does not have an index type. Indices are therefore converted to integers.

  else if (auto constant = ::mlir::dyn_cast<::mlir::arith::ConstantIndexOp>(&mlirOperation))
  {
    auto type = constant.getType();
    JLM_ASSERT(type.getTypeID() == ::mlir::IndexType::getTypeID());

    return rvsdg::outputs(&jlm::llvm::IntegerConstantOperation::Create(
        rvsdgRegion,
        MlirToJlmConverter::GetIndexBitWidth(),
        constant.value()));
  }
  else if (auto indexCast = ::mlir::dyn_cast<::mlir::arith::IndexCastOp>(&mlirOperation))
  {
    auto outputType = indexCast.getResult().getType();
    auto inputType = indexCast.getIn().getType();
    unsigned inputBits = inputType.getIntOrFloatBitWidth();
    unsigned outputBits = outputType.getIntOrFloatBitWidth();

    if (inputType.isIndex())
    {
      if (outputBits == MlirToJlmConverter::GetIndexBitWidth())
      {
        // Nothing is needed to be done so we simply pass on the inputs
        return { inputs.begin(), inputs.end() };
      }
      else if (outputBits > MlirToJlmConverter::GetIndexBitWidth())
      {
        return { &llvm::SExtOperation::create(outputBits, *inputs[0]) };
      }
      else
      {
        return { &llvm::TruncOperation::create(outputBits, *inputs[0]) };
      }
    }
    else
    {
      if (inputBits == MlirToJlmConverter::GetIndexBitWidth())
      {
        // Nothing to be done as indices are not supported and of default width
        return { inputs.begin(), inputs.end() };
      }
      else if (inputBits > MlirToJlmConverter::GetIndexBitWidth())
      {
        return {
          &llvm::TruncOperation::create(MlirToJlmConverter::GetIndexBitWidth(), *inputs[0])
        };
      }
      else
      {
        return { &llvm::ZExtOperation::create(MlirToJlmConverter::GetIndexBitWidth(), *inputs[0]) };
      }
    }
  }

  else if (auto negOp = ::mlir::dyn_cast<::mlir::arith::NegFOp>(&mlirOperation))
  {
    auto type = negOp.getResult().getType();
    auto floatType = ::mlir::cast<::mlir::FloatType>(type);

    llvm::fpsize size = ConvertFPSize(floatType.getWidth());
    return rvsdg::outputs(&rvsdg::CreateOpNode<jlm::llvm::FNegOperation>({ inputs[0] }, size));
  }

  else if (auto extOp = ::mlir::dyn_cast<::mlir::arith::ExtFOp>(&mlirOperation))
  {
    auto type = extOp.getResult().getType();
    auto floatType = ::mlir::cast<::mlir::FloatType>(type);

    llvm::fpsize size = ConvertFPSize(floatType.getWidth());
    return rvsdg::outputs(&rvsdg::CreateOpNode<jlm::llvm::FPExtOperation>(
        { inputs[0] },
        inputs[0]->Type(),
        llvm::FloatingPointType::Create(size)));
  }

  else if (auto truncOp = ::mlir::dyn_cast<::mlir::arith::TruncFOp>(&mlirOperation))
  {
    auto type = truncOp.getResult().getType();
    auto floatType = ::mlir::cast<::mlir::FloatType>(type);

    llvm::fpsize size = ConvertFPSize(floatType.getWidth());
    return rvsdg::outputs(&rvsdg::CreateOpNode<llvm::FPTruncOperation>(
        { inputs[0] },
        inputs[0]->Type(),
        llvm::FloatingPointType::Create(size)));
  }

  else if (auto fpToSIOp = ::mlir::dyn_cast<::mlir::arith::FPToSIOp>(&mlirOperation))
  {
    auto type = fpToSIOp.getResult().getType();
    auto intType = ::mlir::cast<::mlir::IntegerType>(type);
    auto & integerResult = rvsdg::CreateOpNode<llvm::FPToSIOperation>(
        { inputs[0] },
        inputs[0]->Type(),
        llvm::IntegerType::create(intType.getIntOrFloatBitWidth()));
    return rvsdg::outputs(&llvm::IntegerToBitTypeOperation::createNode(
        *integerResult.output(0),
        rvsdg::BitType::Create(intType.getIntOrFloatBitWidth())));
  }

  else if (auto fpToUIOp = ::mlir::dyn_cast<::mlir::arith::FPToUIOp>(&mlirOperation))
  {
    auto type = fpToUIOp.getResult().getType();
    auto intType = ::mlir::cast<::mlir::IntegerType>(type);
    auto & integerResult = rvsdg::CreateOpNode<llvm::FPToUIOperation>(
        { inputs[0] },
        inputs[0]->Type(),
        llvm::IntegerType::create(intType.getIntOrFloatBitWidth()));
    return rvsdg::outputs(&llvm::IntegerToBitTypeOperation::createNode(
        *integerResult.output(0),
        rvsdg::BitType::Create(intType.getIntOrFloatBitWidth())));
  }

  else if (auto uiToFPOp = ::mlir::dyn_cast<::mlir::arith::UIToFPOp>(&mlirOperation))
  {
    auto type = uiToFPOp.getResult().getType();
    auto floatType = ::mlir::cast<::mlir::FloatType>(type);

    llvm::fpsize size = ConvertFPSize(floatType.getWidth());
    return rvsdg::outputs(
        &llvm::UIToFPOperation::createNode(*inputs[0], llvm::FloatingPointType::Create(size)));
  }

  else if (auto truncOp = ::mlir::dyn_cast<::mlir::arith::TruncIOp>(&mlirOperation))
  {
    auto type = truncOp.getResult().getType();
    auto intType = ::mlir::cast<::mlir::IntegerType>(type);
    return { &llvm::TruncOperation::create(intType.getIntOrFloatBitWidth(), *inputs[0]) };
  }
  else if (auto inttoptrOp = ::mlir::dyn_cast<::mlir::LLVM::IntToPtrOp>(&mlirOperation))
  {
    return { llvm::IntToPtrOperation::create(inputs[0]) };
  }
  else if (auto ptrToIntOp = ::mlir::dyn_cast<::mlir::LLVM::PtrToIntOp>(&mlirOperation))
  {
    auto intType = ::mlir::cast<::mlir::IntegerType>(ptrToIntOp.getType());
    return rvsdg::outputs(&llvm::PtrToIntOperation::createNode(
        *inputs[0],
        rvsdg::BitType::Create(intType.getIntOrFloatBitWidth())));
  }
  else if (auto constant = ::mlir::dyn_cast<::mlir::arith::ConstantFloatOp>(&mlirOperation))
  {
    auto type = constant.getType();
    auto floatType = ::mlir::cast<::mlir::FloatType>(type);

    llvm::fpsize size = ConvertFPSize(floatType.getWidth());
    return rvsdg::outputs(&rvsdg::CreateOpNode<jlm::llvm::ConstantFP>({}, size, constant.value()));
  }

  // Binary Integer Comparision operations
  else if (auto ComOp = ::mlir::dyn_cast<::mlir::arith::CmpIOp>(&mlirOperation))
  {
    auto type = ComOp.getOperandTypes()[0];
    if (type.isa<::mlir::IntegerType>())
    {
      auto integerType = ::mlir::cast<::mlir::IntegerType>(type);
      return rvsdg::outputs(ConvertCmpIOp(ComOp, inputs, integerType.getWidth()));
    }
    else if (type.isIndex())
    {
      return rvsdg::outputs(ConvertCmpIOp(ComOp, inputs, MlirToJlmConverter::GetIndexBitWidth()));
    }
    else
    {
      JLM_UNREACHABLE("Wrong type given to CmpIOp.");
    }
  }

  else if (auto ComOp = ::mlir::dyn_cast<::mlir::arith::CmpFOp>(&mlirOperation))
  {
    return rvsdg::outputs(&llvm::FCmpOperation::createNode(
        TryConvertFPCMP(ComOp.getPredicate()),
        *inputs[0],
        *inputs[1]));
  }

  // Pointer compare is mapped to LLVM::ICmpOp
  else if (auto iComOp = ::mlir::dyn_cast<::mlir::LLVM::ICmpOp>(&mlirOperation))
  {
    return rvsdg::outputs(ConvertICmpOp(iComOp, rvsdgRegion, inputs));
  }

  else if (auto UndefOp = ::mlir::dyn_cast<::mlir::jlm::Undef>(&mlirOperation))
  {
    auto type = UndefOp.getResult().getType();
    auto jlmType = ConvertType(type);
    return { jlm::llvm::UndefValueOperation::Create(rvsdgRegion, jlmType) };
  }

  else if (auto ArrayOp = ::mlir::dyn_cast<::mlir::jlm::ConstantArray>(&mlirOperation))
  {
    const auto arrayType = std::dynamic_pointer_cast<const llvm::ArrayType>(
        ConvertType(ArrayOp.getOutput().getType()));
    JLM_ASSERT(arrayType != nullptr);

    std::vector<rvsdg::Output *> elements;
    elements.reserve(inputs.size());
    for (auto * input : inputs)
    {
      if (*input->Type() != *arrayType->GetElementType())
      {
        elements.push_back(
            llvm::IntegerToBitTypeOperation::createNode(*input, arrayType->GetElementType())
                .output(0));
      }
      else
      {
        elements.push_back(input);
      }
    }
    return { llvm::ConstantArrayOperation::Create(elements) };
  }

  else if (auto ArrayOp = ::mlir::dyn_cast<::mlir::jlm::ConstantDataArray>(&mlirOperation))
  {
    std::vector<std::uint8_t> data;
    data.reserve(ArrayOp.getData().size());
    for (const auto byte : ArrayOp.getData())
    {
      data.push_back(static_cast<std::uint8_t>(byte));
    }

    const auto arrayType = ::mlir::cast<::mlir::LLVM::LLVMArrayType>(ArrayOp.getOutput().getType());
    auto elementType = ConvertType(arrayType.getElementType());
    if (const auto bitType = std::dynamic_pointer_cast<const rvsdg::BitType>(elementType))
      elementType = llvm::IntegerType::create(bitType->nbits());

    auto constantDataArray = llvm::ConstantDataArrayOperation::Create(
        rvsdgRegion,
        std::move(elementType),
        arrayType.getNumElements(),
        std::move(data));

    auto resultType = ConvertType(ArrayOp.getOutput().getType());
    if (*constantDataArray->Type() != *resultType)
    {
      return {
        llvm::IntegerToBitTypeOperation::createNode(*constantDataArray, std::move(resultType))
            .output(0)
      };
    }

    return { constantDataArray };
  }

  else if (auto VectorOp = ::mlir::dyn_cast<::mlir::jlm::ConstantDataVector>(&mlirOperation))
  {
    // The type comes from the result, which keeps a scalable vector from being rebuilt as fixed.
    return { llvm::ConstantDataVectorOperation::createNode(
                 rvsdgRegion,
                 std::vector(inputs.begin(), inputs.end()),
                 std::dynamic_pointer_cast<const llvm::VectorType>(
                     ConvertType(VectorOp.getOutput().getType())))
                 .output(0) };
  }

  else if (auto StructOp = ::mlir::dyn_cast<::mlir::jlm::ConstantStruct>(&mlirOperation))
  {
    return { &llvm::ConstantStructOperation::Create(
        rvsdgRegion,
        std::vector(inputs.begin(), inputs.end()),
        ConvertType(StructOp.getOutput().getType())) };
  }

  else if (auto extractOp = ::mlir::dyn_cast<::mlir::LLVM::ExtractValueOp>(&mlirOperation))
  {
    // The member indices live in the op's DenseI64ArrayAttr, not among its operands.
    std::vector<unsigned> indices;
    for (auto position : extractOp.getPosition())
    {
      indices.push_back(static_cast<unsigned>(position));
    }
    return rvsdg::outputs(&rvsdg::CreateOpNode<llvm::ExtractValueOperation>(
        std::vector(inputs.begin(), inputs.end()),
        ConvertType(extractOp.getContainer().getType()),
        indices));
  }

  else if (auto ZeroOp = ::mlir::dyn_cast<::mlir::LLVM::ZeroOp>(&mlirOperation))
  {
    auto type = ZeroOp.getType();
    // NULL pointers are a special case of ZeroOp
    if (::mlir::isa<::mlir::LLVM::LLVMPointerType>(type))
    {
      return { llvm::ConstantPointerNullOperation::createNode(rvsdgRegion).output(0) };
    }
    return { llvm::ConstantAggregateZeroOperation::Create(rvsdgRegion, ConvertType(type)) };
  }

  else if (auto VarArgOp = ::mlir::dyn_cast<::mlir::jlm::CreateVarArgList>(&mlirOperation))
  {
    return { llvm::VariadicArgumentListOperation::Create(
        rvsdgRegion,
        std::vector(inputs.begin(), inputs.end())) };
  }

  // Memory operations

  else if (auto FreeOp = ::mlir::dyn_cast<::mlir::jlm::Free>(&mlirOperation))
  {
    return rvsdg::outputs(&rvsdg::CreateOpNode<llvm::FreeOperation>(
        std::vector(inputs.begin(), inputs.end()),
        inputs.size() - 2));
  }

  else if (auto MemcpyOp = ::mlir::dyn_cast<::mlir::jlm::Memcpy>(&mlirOperation))
  {
    // isVolatile is a BoolAttr property of the op. The operand layout is dst(0), src(1),
    // len(2), then, for a volatile copy, the input I/O state (3) followed by the memory
    // states; for a non-volatile copy the memory states start at index 3.
    const bool isVolatile = MemcpyOp.getIsVolatile();

    if (isVolatile)
    {
      // Volatile memcpy: dst(0), src(1), len(2), ioState(3), inputMemStates(4+)

      JLM_ASSERT(inputs.size() >= 4 && "Volatile memcpy needs at least 4 inputs");

      auto * dst = inputs[0];
      auto * src = inputs[1];
      auto * len = convertBitOutputToInteger(*inputs[2]);

      std::vector<rvsdg::Output *> memoryStateInputs;
      for (size_t i = 4; i < inputs.size(); ++i)
      {
        memoryStateInputs.push_back(inputs[i]);
      }

      // For volatile, we need to create a MemCpyVolatileOperation
      auto lengthType = len->Type();

      auto & node = llvm::MemCpyVolatileOperation::CreateNode(
          *dst,
          *src,
          *len,
          *inputs[3], // ioState (index 3 in inputs)
          memoryStateInputs);
      return rvsdg::outputs(&node);
    }
    else
    {
      // Non-volatile memcpy: dst(0), src(1), len(2), inputMemStates(3+)

      JLM_ASSERT(inputs.size() >= 3 && "Non-volatile memcpy needs at least 3 inputs");

      auto * dst = inputs[0];
      auto * src = inputs[1];
      auto * len = convertBitOutputToInteger(*inputs[2]);

      std::vector<rvsdg::Output *> memoryStateInputs;
      for (size_t i = 3; i < inputs.size(); ++i)
      {
        memoryStateInputs.push_back(inputs[i]);
      }

      auto & node =
          llvm::MemCpyNonVolatileOperation::createNode(*dst, *src, *len, memoryStateInputs);
      return rvsdg::outputs(&node);
    }
  }

  else if (auto MemSetOp = ::mlir::dyn_cast<::mlir::jlm::MemSet>(&mlirOperation))
  {
    // isVolatile is a BoolAttr property of the op. The operand layout is dst(0), value(1),
    // len(2), then, for a volatile memset, the input I/O state (3) followed by the memory
    // states; for a non-volatile memset the memory states start at index 3.
    const bool isVolatile = MemSetOp.getIsVolatile();

    if (isVolatile)
    {
      // Volatile memset: dst(0), value(1), len(2), ioState(3), inputMemStates(4+)

      JLM_ASSERT(inputs.size() >= 4);

      auto * dst = inputs[0];
      auto * value = convertBitOutputToInteger(*inputs[1]);
      auto * len = convertBitOutputToInteger(*inputs[2]);

      std::vector<rvsdg::Output *> memoryStateInputs;
      for (size_t i = 4; i < inputs.size(); ++i)
      {
        memoryStateInputs.push_back(inputs[i]);
      }

      auto & node = llvm::MemSetVolatileOperation::createNode(
          *dst,
          *value,
          *len,
          *inputs[3], // ioState (index 3 in inputs)
          memoryStateInputs);
      return rvsdg::outputs(&node);
    }
    else
    {
      // Non-volatile memset: dst(0), value(1), len(2), inputMemStates(3+)

      JLM_ASSERT(inputs.size() >= 3);

      auto * dst = inputs[0];
      auto * value = convertBitOutputToInteger(*inputs[1]);
      auto * len = convertBitOutputToInteger(*inputs[2]);

      std::vector<rvsdg::Output *> memoryStateInputs;
      for (size_t i = 3; i < inputs.size(); ++i)
      {
        memoryStateInputs.push_back(inputs[i]);
      }

      auto & node =
          llvm::MemSetNonVolatileOperation::createNode(*dst, *value, *len, memoryStateInputs);
      return rvsdg::outputs(&node);
    }
  }

  else if (auto AllocaOp = ::mlir::dyn_cast<::mlir::jlm::Alloca>(&mlirOperation))
  {
    auto outputType = AllocaOp.getValueType();

    auto jlmType = ConvertType(outputType);
    if (jlmType->Kind() != rvsdg::TypeKind::Value)
      JLM_UNREACHABLE("Expected ValueType for AllocaOp operation.");

    return rvsdg::outputs(
        &llvm::AllocaOperation::createNode(jlmType, *inputs[0], AllocaOp.getAlignment()));
  }
  else if (auto MemstateMergeOp = ::mlir::dyn_cast<::mlir::rvsdg::MemStateMerge>(&mlirOperation))
  {
    auto operands = std::vector(inputs.begin(), inputs.end());
    return { jlm::llvm::MemoryStateMergeOperation::Create(operands) };
  }
  else if (
      auto LambdaEntryMemstateSplitOp =
          ::mlir::dyn_cast<::mlir::rvsdg::LambdaEntryMemoryStateSplit>(&mlirOperation))
  {
    auto memoryNodeIds =
        arrayAttrToMemoryNodeIds(LambdaEntryMemstateSplitOp.getMemoryStateIndices());

    auto operands = std::vector(inputs.begin(), inputs.end());
    return outputs(&jlm::llvm::LambdaEntryMemoryStateSplitOperation::CreateNode(
        *operands.front(),
        std::move(memoryNodeIds)));
  }
  if (auto LambdaExitMemstateMergeOp =
          ::mlir::dyn_cast<::mlir::rvsdg::LambdaExitMemoryStateMerge>(&mlirOperation))
  {
    auto memoryNodeIds =
        arrayAttrToMemoryNodeIds(LambdaExitMemstateMergeOp.getMemoryStateIndices());

    auto operands = std::vector(inputs.begin(), inputs.end());
    return rvsdg::outputs(&jlm::llvm::LambdaExitMemoryStateMergeOperation::CreateNode(
        rvsdgRegion,
        operands,
        std::move(memoryNodeIds)));
  }
  else if (
      auto CallEntryMemstateMergeOp =
          ::mlir::dyn_cast<::mlir::rvsdg::CallEntryMemoryStateMerge>(&mlirOperation))
  {
    auto memoryNodeIds = arrayAttrToMemoryNodeIds(CallEntryMemstateMergeOp.getMemoryStateIndices());

    auto operands = std::vector(inputs.begin(), inputs.end());
    return rvsdg::outputs(&jlm::llvm::CallEntryMemoryStateMergeOperation::CreateNode(
        rvsdgRegion,
        operands,
        std::move(memoryNodeIds)));
  }
  else if (
      auto CallExitMemstateSplitOp =
          ::mlir::dyn_cast<::mlir::rvsdg::CallExitMemoryStateSplit>(&mlirOperation))
  {
    auto memoryNodeIds = arrayAttrToMemoryNodeIds(CallExitMemstateSplitOp.getMemoryStateIndices());
    // TODO: Add support for storing the mayModify attribute in the MLIR operation.
    // Here we conservatively assume that the call may modify
    std::vector<bool> mayModify(memoryNodeIds.size(), true);

    auto operands = std::vector(inputs.begin(), inputs.end());
    return rvsdg::outputs(&jlm::llvm::CallExitMemoryStateSplitOperation::CreateNode(
        *operands.front(),
        std::move(memoryNodeIds),
        std::move(mayModify)));
  }
  else if (::mlir::isa<::mlir::rvsdg::MemoryStateJoin>(&mlirOperation))
  {
    std::vector operands(inputs.begin(), inputs.end());
    return rvsdg::outputs(&llvm::MemoryStateJoinOperation::CreateNode(operands));
  }
  else if (auto IOBarrierOp = ::mlir::dyn_cast<::mlir::jlm::IOBarrier>(&mlirOperation))
  {
    auto type = IOBarrierOp.getResult().getType();
    return rvsdg::outputs(&rvsdg::CreateOpNode<llvm::IOBarrierOperation>(
        std::vector(inputs.begin(), inputs.end()),
        ConvertType(type)));
  }
  else if (auto hoistBarrierOp = ::mlir::dyn_cast<::mlir::jlm::MemoryHoistBarrier>(&mlirOperation))
  {
    return rvsdg::outputs(&llvm::MemoryHoistBarrierOperation::createNode(
        *inputs[0],
        *inputs[1],
        hoistBarrierOp.getDereferenceableSize()));
  }
  else if (auto MallocOp = ::mlir::dyn_cast<::mlir::jlm::Malloc>(&mlirOperation))
  {
    return outputs(&llvm::MallocOperation::createNode(*inputs[0], *inputs[1]));
  }
  else if (auto StoreOp = ::mlir::dyn_cast<::mlir::jlm::Store>(&mlirOperation))
  {
    // The op is volatile iff its `isVolatile` flag is set; volatile Store operands are
    // pointer(0), value(1), ioState(2), inputMemStates(3+), while non-volatile ones are
    // pointer(0), value(1), inputMemStates(2+).
    const bool isVolatile = StoreOp.getIsVolatile();

    auto address = inputs[0];
    auto value = inputs[1];
    if (isVolatile)
    {
      JLM_ASSERT(inputs.size() >= 3 && "Volatile store needs at least 3 inputs");
      std::vector<rvsdg::Output *> memoryStateInputs(std::next(inputs.begin(), 3), inputs.end());
      return rvsdg::outputs(&jlm::llvm::StoreVolatileOperation::CreateNode(
          *address,
          *value,
          *inputs[2], // ioState
          memoryStateInputs,
          StoreOp.getAlignment()));
    }
    else
    {
      std::vector<rvsdg::Output *> memoryStateInputs(std::next(inputs.begin(), 2), inputs.end());
      return rvsdg::outputs(&jlm::llvm::StoreNonVolatileOperation::CreateNode(
          *address,
          *value,
          memoryStateInputs,
          StoreOp.getAlignment()));
    }
  }
  else if (auto LoadOp = ::mlir::dyn_cast<::mlir::jlm::Load>(&mlirOperation))
  {
    // The op is volatile iff its `isVolatile` flag is set; volatile Load operands are
    // pointer(0), ioState(1), inputMemStates(2+), while non-volatile ones are
    // pointer(0), inputMemStates(1+).
    const bool isVolatile = LoadOp.getIsVolatile();
    auto address = inputs[0];

    auto outputType = LoadOp.getOutput().getType();
    auto jlmType = ConvertType(outputType);
    if (jlmType->Kind() != rvsdg::TypeKind::Value)
      JLM_UNREACHABLE("Expected ValueType for LoadOp operation output.");

    if (isVolatile)
    {
      JLM_ASSERT(inputs.size() >= 2 && "Volatile load needs at least 2 inputs");
      std::vector<rvsdg::Output *> memoryStateInputs(std::next(inputs.begin(), 2), inputs.end());
      return rvsdg::outputs(&llvm::LoadVolatileOperation::CreateNode(
          *address,
          *inputs[1], // ioState
          memoryStateInputs,
          jlmType,
          LoadOp.getAlignment()));
    }
    else
    {
      std::vector<rvsdg::Output *> memoryStateInputs(std::next(inputs.begin(), 1), inputs.end());
      return rvsdg::outputs(&llvm::LoadNonVolatileOperation::CreateNode(
          *address,
          memoryStateInputs,
          jlmType,
          LoadOp.getAlignment()));
    }
  }
  else if (auto GepOp = ::mlir::dyn_cast<::mlir::LLVM::GEPOp>(&mlirOperation))
  {
    auto elemType = GepOp.getElemType();
    auto pointeeType = ConvertType(elemType);
    if (pointeeType->Kind() != rvsdg::TypeKind::Value)
      JLM_UNREACHABLE("Expected ValueType for GepOp operation pointee.");

    std::vector<rvsdg::Output *> indices;
    // The first input is the base pointer
    size_t dynamicInput = 1;
    for (int32_t constant : GepOp.getRawConstantIndices())
    {
      // If magic number then its a dynamic index
      if (constant == ::mlir::LLVM::GEPOp::kDynamicIndex)
      {
        indices.push_back(inputs[dynamicInput++]);
      }
      else
      {
        // Constant indices are not GEPOp operands but must be explicit nodes in RVSDG
        indices.push_back(
            jlm::llvm::IntegerConstantOperation::Create(rvsdgRegion, 32, constant).output(0));
      }
    }

    return { llvm::GetElementPtrOperation::create(inputs[0], indices, pointeeType) };
  }
  else if (auto bitCastOp = ::mlir::dyn_cast<::mlir::LLVM::BitcastOp>(&mlirOperation))
  {
    auto srcType = inputs[0]->Type();
    auto mlirDstType = bitCastOp.getType();

    // BitCast on pointer types
    if (rvsdg::is<llvm::PointerType>(*srcType)
        && ::mlir::isa<::mlir::LLVM::LLVMPointerType>(mlirDstType))
    {
      return { llvm::BitCastOperation::create(inputs[0], ConvertType(mlirDstType)) };
    }
    // BitCast on integer types (ExtUI or Trunc depending on size)
    else if (auto srcBitType = dynamic_cast<const rvsdg::BitType *>(srcType.get()))
    {
      auto dstIntType = mlirDstType.cast<::mlir::IntegerType>();
      auto srcBits = srcBitType->nbits();
      auto dstBits = dstIntType.getWidth();

      if (dstBits > srcBits)
      {
        return { &llvm::ZExtOperation::create(dstBits, *inputs[0]) };
      }
      else if (dstBits < srcBits)
      {
        return { &llvm::TruncOperation::create(dstBits, *inputs[0]) };
      }
      else
      {
        // Same bit width - just pass through with BitCastOperation
        return { llvm::BitCastOperation::create(inputs[0], ConvertType(mlirDstType)) };
      }
    }
    // The bit operand cases above reject LLVM dialect vector types, so bitcasts with a vector
    // operand come back as the bitcast they were emitted as.
    else if (dynamic_cast<const llvm::VectorType *>(srcType.get()))
    {
      return { llvm::BitCastOperation::create(inputs[0], ConvertType(mlirDstType)) };
    }
    JLM_UNREACHABLE("Unsupported bitcast type combination in BitcastOp.");
  }
  else if (::mlir::isa<::mlir::jlm::FuncToPtr>(&mlirOperation))
  {
    auto srcFnType = std::dynamic_pointer_cast<const rvsdg::FunctionType>(inputs[0]->Type());
    auto & node = rvsdg::CreateOpNode<llvm::FunctionToPointerOperation>({ inputs[0] }, srcFnType);
    return { node.output(0) };
  }
  else if (::mlir::isa<::mlir::jlm::PtrToFunc>(&mlirOperation))
  {
    auto dstFnType = std::dynamic_pointer_cast<const rvsdg::FunctionType>(
        ConvertType(mlirOperation.getResult(0).getType()));
    return rvsdg::outputs(
        &rvsdg::CreateOpNode<llvm::PointerToFunctionOperation>({ inputs[0] }, dstFnType));
  }
  // * region Structural nodes **
  else if (auto MlirCtrlConst = ::mlir::dyn_cast<::mlir::rvsdg::ConstantCtrl>(&mlirOperation))
  {
    return { &rvsdg::ControlConstantOperation::create(
        rvsdgRegion,
        ::mlir::cast<::mlir::rvsdg::RVSDG_CTRLType>(MlirCtrlConst.getType()).getNumOptions(),
        MlirCtrlConst.getValue()) };
  }
  else if (auto mlirGammaNode = ::mlir::dyn_cast<::mlir::rvsdg::GammaNode>(&mlirOperation))
  {
    auto rvsdgGammaNode = rvsdg::GammaNode::create(
        inputs[0],                    // predicate
        mlirGammaNode.getNumRegions() // nalternatives
    );

    // Add inputs to the gamma node and to all it's subregions
    for (size_t i = 1; i < inputs.size(); i++)
    {
      rvsdgGammaNode->AddEntryVar(inputs[i]);
    }

    ::llvm::SmallVector<::llvm::SmallVector<jlm::rvsdg::Output *>> regionResults;
    for (size_t i = 0; i < mlirGammaNode.getNumRegions(); i++)
    {
      regionResults.push_back(
          ConvertRegion(mlirGammaNode.getRegion(i), *rvsdgGammaNode->subregion(i)));
    }

    // Connect the outputs
    //! Here we connect all subregion result to output of the gamma node
    for (size_t exitvarIndex = 0; exitvarIndex < regionResults[0].size(); exitvarIndex++)
    {
      std::vector<rvsdg::Output *> exitvars;
      for (size_t regionIndex = 0; regionIndex < mlirGammaNode.getNumRegions(); regionIndex++)
      {
        exitvars.push_back(regionResults[regionIndex][exitvarIndex]);
      }
      rvsdgGammaNode->AddExitVar(exitvars);
    }

    return rvsdg::outputs(rvsdgGammaNode);
  }
  else if (auto mlirThetaNode = ::mlir::dyn_cast<::mlir::rvsdg::ThetaNode>(&mlirOperation))
  {
    auto rvsdgThetaNode = rvsdg::ThetaNode::create(&rvsdgRegion);

    // Add loop vars to the theta node
    for (size_t i = 0; i < inputs.size(); i++)
    {
      rvsdgThetaNode->AddLoopVar(inputs[i]);
    }

    auto regionResults = ConvertRegion(mlirThetaNode.getRegion(), *rvsdgThetaNode->subregion());

    rvsdgThetaNode->set_predicate(regionResults[0]);

    auto loopvars = rvsdgThetaNode->GetLoopVars();
    for (size_t i = 1; i < regionResults.size(); i++)
    {
      loopvars[i - 1].post->divert_to(regionResults[i]);
    }

    return rvsdg::outputs(rvsdgThetaNode);
  }
  else if (auto mlirDeltaNode = ::mlir::dyn_cast<::mlir::rvsdg::DeltaNode>(&mlirOperation))
  {
    auto & deltaRegion = mlirDeltaNode.getRegion();
    auto & deltaBlock = deltaRegion.front();
    auto terminator = deltaBlock.getTerminator();

    auto mlirOutputType = terminator->getOperand(0).getType();
    auto outputType = ConvertType(mlirOutputType);
    auto linakgeString = mlirDeltaNode.getLinkage().str();
    auto rvsdgDeltaNode = rvsdg::DeltaNode::Create(
        &rvsdgRegion,
        llvm::LlvmDeltaOperation::Create(
            outputType,
            mlirDeltaNode.getName().str(),
            ConvertLinkage(linakgeString),
            mlirDeltaNode.getSection().str(),
            mlirDeltaNode.getConstant(),
            mlirDeltaNode.getAlignment().value_or(1)));

    // Add context variables from inputs to delta's subregion
    for (auto input : inputs)
    {
      rvsdgDeltaNode->AddContextVar(*input);
    }

    auto outputVector = ConvertRegion(mlirDeltaNode.getRegion(), *rvsdgDeltaNode->subregion());
    rvsdgDeltaNode->finalize(outputVector[0]);

    return rvsdg::outputs(rvsdgDeltaNode);
  }
  else if (auto mlirPhiNode = ::mlir::dyn_cast<::mlir::rvsdg::PhiNode>(&mlirOperation))
  {
    size_t numFixVars = mlirPhiNode.getOutputs().size();

    rvsdg::PhiBuilder phiBuilder;
    phiBuilder.begin(&rvsdgRegion);

    for (size_t i = 0; i < numFixVars; ++i)
    {
      phiBuilder.AddFixVar(ConvertType(mlirPhiNode.getOutputs()[i].getType()));
    }

    for (rvsdg::Output * input : inputs)
    {
      phiBuilder.AddContextVar(*input);
    }

    auto regionResults = ConvertRegion(mlirPhiNode.getRegion(), *phiBuilder.subregion());

    rvsdg::Region & phiSubregion = *phiBuilder.subregion();
    for (size_t i = 0; i < regionResults.size(); ++i)
    {
      phiSubregion.result(i)->divert_to(regionResults[i]);
    }

    return rvsdg::outputs(phiBuilder.end());
  }
  else if (auto mlirMatch = ::mlir::dyn_cast<::mlir::rvsdg::Match>(&mlirOperation))
  {
    std::unordered_map<uint64_t, uint64_t> mapping;
    uint64_t defaultAlternative = 0;
    for (auto & attr : mlirMatch.getMapping())
    {
      JLM_ASSERT(attr.isa<::mlir::rvsdg::MatchRuleAttr>());
      auto matchRuleAttr = attr.cast<::mlir::rvsdg::MatchRuleAttr>();
      if (matchRuleAttr.isDefault())
      {
        defaultAlternative = matchRuleAttr.getIndex();
        continue;
      }
      // In our Mlir implementation, an index is associated with a single value
      mapping[matchRuleAttr.getValues().front()] = matchRuleAttr.getIndex();
    }

    auto controlType = ::mlir::cast<::mlir::rvsdg::RVSDG_CTRLType>(mlirMatch.getResult().getType());
    return { llvm::MatchOperation::Create(
        *(inputs[0]),               // predicate
        mapping,                    // mapping
        defaultAlternative,         // defaultAlternative
        controlType.getNumOptions() // numAlternatives
        ) };
  }
  else if (::mlir::isa<::mlir::arith::SelectOp>(&mlirOperation))
  {
    auto & selectNode = jlm::llvm::SelectOperation::createNode(*inputs[0], *inputs[1], *inputs[2]);
    return { selectNode.output(0) };
  }
  else if (auto mlirOmegaResult = ::mlir::dyn_cast<::mlir::rvsdg::OmegaResult>(&mlirOperation))
  {
    for (auto input : inputs)
    {
      auto origin = rvsdg::TryGetOwnerNode<rvsdg::Node>(*input);
      if (auto lambda = dynamic_cast<rvsdg::LambdaNode *>(origin))
      {
        auto op = dynamic_cast<llvm::LlvmLambdaOperation *>(&lambda->GetOperation());
        jlm::rvsdg::GraphExport::Create(*input, op->name());
      }
      else if (auto delta = dynamic_cast<rvsdg::DeltaNode *>(origin))
      {
        auto op = util::assertedCast<const llvm::LlvmDeltaOperation>(&delta->GetOperation());
        jlm::rvsdg::GraphExport::Create(*input, op->name());
      }
    }
    return {};
  }
  // ** endregion Structural nodes **

  else if (
      // Region terminators have no RVSDG counterpart; OmegaArgument is handled at the top level
      mlirOperation.hasTrait<::mlir::OpTrait::IsTerminator>()
      || ::mlir::isa<::mlir::rvsdg::OmegaArgument>(&mlirOperation))
  {
    return {};
  }
  else
  {
    mlirOperation.dump();
    auto message = util::strfmt(
        "Operation not implemented: ",
        mlirOperation.getName().getStringRef().str(),
        "\n");
    JLM_UNREACHABLE(message.c_str());
  }
}

llvm::fpsize
MlirToJlmConverter::ConvertFPSize(unsigned int size)
{
  switch (size)
  {
  case 16:
    return llvm::fpsize::half;
  case 32:
    return llvm::fpsize::flt;
  case 64:
    return llvm::fpsize::dbl;
  case 80:
    return llvm::fpsize::x86fp80;
  case 128:
    return llvm::fpsize::fp128;
  default:
    auto message = util::strfmt("Unsupported floating point size: ", size, "\n");
    JLM_UNREACHABLE(message.c_str());
    break;
  }
}

llvm::Linkage
MlirToJlmConverter::ConvertLinkage(std::string stringValue)
{
  if (!stringValue.compare("external_linkage"))
  {
    return llvm::Linkage::externalLinkage;
  }
  else if (!stringValue.compare("available_externally_linkage"))
  {
    return llvm::Linkage::availableExternallyLinkage;
  }
  else if (!stringValue.compare("link_once_any_linkage"))
  {
    return llvm::Linkage::linkOnceAnyLinkage;
  }
  else if (!stringValue.compare("link_once_odr_linkage"))
  {
    return llvm::Linkage::linkOnceOdrLinkage;
  }
  else if (!stringValue.compare("weak_any_linkage"))
  {
    return llvm::Linkage::weakAnyLinkage;
  }
  else if (!stringValue.compare("weak_odr_linkage"))
  {
    return llvm::Linkage::weakOdrLinkage;
  }
  else if (!stringValue.compare("appending_linkage"))
  {
    return llvm::Linkage::appendingLinkage;
  }
  else if (!stringValue.compare("internal_linkage"))
  {
    return llvm::Linkage::internalLinkage;
  }
  else if (!stringValue.compare("private_linkage"))
  {
    return llvm::Linkage::privateLinkage;
  }
  else if (!stringValue.compare("external_weak_linkage"))
  {
    return llvm::Linkage::externalWeakLinkage;
  }
  else if (!stringValue.compare("common_linkage"))
  {
    return llvm::Linkage::commonLinkage;
  }
  auto message = util::strfmt("Unsupported linkage: ", stringValue, "\n");
  JLM_UNREACHABLE(message.c_str());
}

jlm::rvsdg::Node *
MlirToJlmConverter::ConvertLambda(
    ::mlir::Operation & mlirOperation,
    rvsdg::Region & rvsdgRegion,
    const ::llvm::SmallVector<rvsdg::Output *> & inputs)
{
  // Get the name of the function
  auto functionNameAttribute = mlirOperation.getAttr(::llvm::StringRef("sym_name"));
  JLM_ASSERT(functionNameAttribute != nullptr);
  auto functionName = ::mlir::cast<::mlir::StringAttr>(functionNameAttribute);

  auto lambdaOp = ::mlir::dyn_cast<::mlir::rvsdg::LambdaNode>(&mlirOperation);
  auto & lambdaRegion = lambdaOp.getRegion();
  auto numNonContextVars = lambdaRegion.getNumArguments() - lambdaOp.getNumOperands();
  auto & lambdaBlock = lambdaRegion.front();
  auto lamdbaTerminator = lambdaBlock.getTerminator();

  // Create the RVSDG function signature
  std::vector<std::shared_ptr<const rvsdg::Type>> argumentTypes;
  for (size_t argumentIndex = 0; argumentIndex < numNonContextVars; argumentIndex++)
  {
    auto type = lambdaRegion.getArgument(argumentIndex).getType();
    argumentTypes.push_back(ConvertType(type));
  }
  std::vector<std::shared_ptr<const rvsdg::Type>> resultTypes;
  for (auto returnType : lamdbaTerminator->getOperandTypes())
  {
    resultTypes.push_back(ConvertType(returnType));
  }
  auto functionType = rvsdg::FunctionType::Create(std::move(argumentTypes), std::move(resultTypes));

  // Get the linkage attribute from the MLIR LambdaNode
  auto linkageAttribute = mlirOperation.getAttr(::llvm::StringRef("linkage"));
  JLM_ASSERT(linkageAttribute != nullptr);
  auto linkageStr = ::mlir::cast<::mlir::StringAttr>(linkageAttribute);
  auto linkage = llvm::linkageFromString(linkageStr.str());

  auto convertType = [this](const ::mlir::Type & type)
  {
    return ConvertType(type);
  };
  auto callingConvention = DeserializeCallingConventionString(lambdaOp.getCconvAttr());

  // The parameters are the signature's arguments up to the first state edge or vararg marker
  size_t numParameters = 0;
  for (; numParameters < functionType->NumArguments(); numParameters++)
  {
    const auto & argumentType = functionType->ArgumentType(numParameters);
    if (jlm::rvsdg::is<llvm::IOStateType>(argumentType)
        || jlm::rvsdg::is<llvm::MemoryStateType>(argumentType)
        || jlm::rvsdg::is<llvm::VariableArgumentType>(argumentType))
    {
      break;
    }
  }

  std::vector<llvm::AttributeSet> parameterAttributes;
  if (auto argAttrs = lambdaOp.getArgAttrsAttr())
  {
    auto argumentAttributes = DeserializeArgumentAttributes(argAttrs, convertType);
    if (argumentAttributes.size() < numParameters)
    {
      throw util::Error(util::strfmt(
          "Lambda ",
          functionName.getValue().str(),
          " has arg_attrs with ",
          argumentAttributes.size(),
          " entries, fewer than its ",
          numParameters,
          " parameters."));
    }
    // arg_attrs covers the region's arguments: the parameters first, then the state edges, then
    // the context values. Only a parameter can carry attributes.
    for (size_t index = numParameters; index < argumentAttributes.size(); index++)
    {
      if (argumentAttributes[index].numAttributes() != 0)
      {
        throw util::Error(util::strfmt(
            "Lambda ",
            functionName.getValue().str(),
            " carries attributes on argument ",
            index,
            ", which is a state edge or context value and can carry none."));
      }
    }
    parameterAttributes.assign(
        argumentAttributes.begin(),
        argumentAttributes.begin() + numParameters);
  }

  auto attributeList = llvm::AttributeList(
      DeserializeFunctionAttributes(mlirOperation, convertType),
      DeserializeReturnAttributes(lambdaOp.getResAttrsAttr(), convertType),
      std::move(parameterAttributes));

  auto lambdaOperation = llvm::LlvmLambdaOperation::Create(
      functionType,
      functionName.getValue().str(),
      linkage,
      callingConvention,
      std::move(attributeList));
  auto rvsdgLambda = rvsdg::LambdaNode::Create(rvsdgRegion, std::move(lambdaOperation));

  for (auto input : inputs)
  {
    rvsdgLambda->AddContextVar(*input);
  }

  auto jlmLambdaRegion = rvsdgLambda->subregion();
  auto regionResults = ConvertRegion(lambdaRegion, *jlmLambdaRegion);

  rvsdgLambda->finalize(std::vector<rvsdg::Output *>(regionResults.begin(), regionResults.end()));

  return rvsdgLambda;
}

std::shared_ptr<const rvsdg::Type>
MlirToJlmConverter::ConvertType(const ::mlir::Type & type)
{
  if (auto ctrlType = ::mlir::dyn_cast<::mlir::rvsdg::RVSDG_CTRLType>(type))
  {
    return rvsdg::ControlType::Create(ctrlType.getNumOptions());
  }
  else if (auto intType = ::mlir::dyn_cast<::mlir::IntegerType>(type))
  {
    return rvsdg::BitType::Create(intType.getWidth());
  }
  else if (::mlir::isa<::mlir::Float16Type>(type))
  {
    return llvm::FloatingPointType::Create(llvm::fpsize::half);
  }
  else if (::mlir::isa<::mlir::Float32Type>(type))
  {
    return llvm::FloatingPointType::Create(llvm::fpsize::flt);
  }
  else if (::mlir::isa<::mlir::Float64Type>(type))
  {
    return llvm::FloatingPointType::Create(llvm::fpsize::dbl);
  }
  else if (::mlir::isa<::mlir::Float80Type>(type))
  {
    return llvm::FloatingPointType::Create(llvm::fpsize::x86fp80);
  }
  else if (::mlir::isa<::mlir::Float128Type>(type))
  {
    return llvm::FloatingPointType::Create(llvm::fpsize::fp128);
  }
  else if (::mlir::isa<::mlir::rvsdg::MemStateEdgeType>(type))
  {
    return llvm::MemoryStateType::Create();
  }
  else if (::mlir::isa<::mlir::rvsdg::IOStateEdgeType>(type))
  {
    return llvm::IOStateType::Create();
  }
  else if (::mlir::isa<::mlir::LLVM::LLVMPointerType>(type))
  {
    return llvm::PointerType::Create();
  }
  else if (::mlir::isa<::mlir::jlm::VarargListType>(type))
  {
    return llvm::VariableArgumentType::Create();
  }
  else if (auto arrayType = ::mlir::dyn_cast<::mlir::LLVM::LLVMArrayType>(type))
  {
    auto mlirElementType = arrayType.getElementType();
    std::shared_ptr<const rvsdg::Type> elementType = ConvertType(mlirElementType);
    return llvm::ArrayType::Create(elementType, arrayType.getNumElements());
  }
  else if (::mlir::LLVM::isCompatibleVectorType(type))
  {
    auto elementType = ConvertType(::mlir::LLVM::getVectorElementType(type));
    auto numElements = ::mlir::LLVM::getVectorNumElements(type);
    if (::mlir::LLVM::isScalableVectorType(type))
    {
      return llvm::ScalableVectorType::Create(elementType, numElements.getKnownMinValue());
    }
    return llvm::FixedVectorType::Create(elementType, numElements.getFixedValue());
  }
  else if (auto functionType = ::mlir::dyn_cast<::mlir::FunctionType>(type))
  {
    std::vector<std::shared_ptr<const rvsdg::Type>> argumentTypes;
    for (auto argumentType : functionType.getInputs())
    {
      argumentTypes.push_back(ConvertType(argumentType));
    }
    std::vector<std::shared_ptr<const rvsdg::Type>> resultTypes;
    for (auto resultType : functionType.getResults())
    {
      resultTypes.push_back(ConvertType(resultType));
    }
    return rvsdg::FunctionType::Create(argumentTypes, resultTypes);
  }
  else if (type.isIndex())
  {
    // RVSDG does not support indices, which are modeled as integers
    return rvsdg::BitType::Create(MlirToJlmConverter::GetIndexBitWidth());
  }
  else if (auto structType = ::mlir::dyn_cast<::mlir::LLVM::LLVMStructType>(type))
  {
    auto key = structType.getAsOpaquePointer();
    if (StructTypeMap_.HasKey(key))
    {
      return StructTypeMap_.LookupKey(key);
    }

    std::vector<std::shared_ptr<const rvsdg::Type>> types;
    for (auto element : structType.getBody())
    {
      types.push_back(ConvertType(element));
    }

    std::shared_ptr<const llvm::StructType> jlmStructType;
    if (structType.isIdentified())
    {
      jlmStructType = jlm::llvm::StructType::CreateIdentified(
          structType.getName().str(),
          types,
          structType.isPacked());
    }
    else
    {
      jlmStructType = jlm::llvm::StructType::CreateLiteral(types, structType.isPacked());
    }

    StructTypeMap_.Insert(key, jlmStructType);
    return jlmStructType;
  }
  else
  {
    type.dump();
    JLM_UNREACHABLE("Type conversion not implemented\n");
  }
}

} // jlm::mlirrvsdg
