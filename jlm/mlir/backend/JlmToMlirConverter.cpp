/*
 * Copyright 2024 Louis Maurin <louis7maurin@gmail.com>
 * Copyright 2023 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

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
#include <jlm/llvm/ir/Trace.hpp>
#include <jlm/mlir/backend/JlmToMlirConverter.hpp>
#include <jlm/mlir/MLIRAttributes.hpp>
#include <jlm/mlir/MLIRConverterCommon.hpp>
#include <jlm/rvsdg/bitstring/arithmetic.hpp>
#include <jlm/rvsdg/bitstring/comparison.hpp>
#include <jlm/rvsdg/bitstring/constant.hpp>
#include <jlm/rvsdg/node.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/rvsdg/traverser.hpp>
#include <jlm/rvsdg/UnitType.hpp>

#include <llvm/Support/raw_os_ostream.h>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/IR/Builders.h>
#include <mlir/IR/Verifier.h>

#include <unordered_map>

namespace jlm::mlir
{

void
JlmToMlirConverter::Print(::mlir::rvsdg::OmegaNode & omega, const util::FilePath & filePath)
{
  if (failed(::mlir::verify(omega)))
  {
    omega.emitError("module verification error");
    throw util::Error("Verification of RVSDG-MLIR failed");
  }
  if (filePath == "")
  {
    ::llvm::raw_os_ostream os(std::cout);
    omega.print(os);
  }
  else
  {
    std::error_code ec;
    ::llvm::raw_fd_ostream os(filePath.to_str(), ec);
    omega.print(os);
  }
}

::mlir::rvsdg::OmegaNode
JlmToMlirConverter::ConvertModule(const llvm::LlvmRvsdgModule & rvsdgModule)
{
  auto & graph = rvsdgModule.Rvsdg();

  auto omega = Builder_->create<::mlir::rvsdg::OmegaNode>(Builder_->getUnknownLoc());
  auto & omegaBlock = omega.getRegion().emplaceBlock();

  ::llvm::SmallVector<::mlir::Value> regionResults =
      ConvertRegion(graph.GetRootRegion(), omegaBlock, true);

  // Build result types from the region results
  ::llvm::SmallVector<::mlir::Type> resultTypes;
  for (auto & result : regionResults)
  {
    resultTypes.push_back(result.getType());
  }

  // Collect export names from root region results.
  // The order of graph.GetRootRegion().results() matches regionResults.
  ::llvm::SmallVector<::mlir::Attribute> exportNames;
  for (auto & result : graph.GetRootRegion().Results())
  {
    if (auto graphExport = dynamic_cast<const rvsdg::GraphExport *>(result))
    {
      exportNames.push_back(Builder_->getStringAttr(graphExport->Name()));
    }
    else
    {
      JLM_UNREACHABLE("This should not happen. All omega results should be a GraphExport");
    }
  }

  // Create OmegaResult with proper signature including export names.
  auto exportNamesAttr = ::mlir::ArrayAttr::get(Builder_->getContext(), exportNames);
  ::llvm::SmallVector<::mlir::NamedAttribute> namedAttrs;
  namedAttrs.push_back({ Builder_->getStringAttr("exportNames"), exportNamesAttr });

  auto omegaResult = Builder_->create<::mlir::rvsdg::OmegaResult>(
      Builder_->getUnknownLoc(),
      resultTypes,
      regionResults,
      namedAttrs);
  omegaBlock.push_back(omegaResult);

  return omega;
}

::llvm::SmallVector<::mlir::Value>
JlmToMlirConverter::ConvertRegion(rvsdg::Region & region, ::mlir::Block & block, bool isRoot)
{
  std::unordered_map<rvsdg::Output *, ::mlir::Value> valueMap;
  size_t argIndex = 0;
  for (size_t i = 0; i < region.narguments(); ++i)
  {
    auto arg = region.argument(i);
    if (isRoot) // Omega arguments are treated separately
    {
      auto & imp = *util::assertedCast<llvm::LlvmGraphImport>(arg);
      const std::shared_ptr<const rvsdg::Type> valueType =
          dynamic_cast<const llvm::LlvmFunctionImport *>(&imp)
              ? dynamic_cast<const llvm::LlvmFunctionImport &>(imp).getFunctionType()
              : dynamic_cast<const llvm::LlvmGlobalVariableImport &>(imp).getValueType();
      block.push_back(Builder_->create<::mlir::rvsdg::OmegaArgument>(
          Builder_->getUnknownLoc(),
          ConvertType(*imp.getImportedType()),
          ConvertType(*valueType),
          Builder_->getStringAttr(llvm::linkageToString(imp.linkage())),
          Builder_->getStringAttr(imp.Name())));
      valueMap[arg] = block.back().getResult(0); // Add the output of the omega argument
    }
    else
    {
      block.addArgument(ConvertType(*arg->Type()), Builder_->getUnknownLoc());
      valueMap[arg] = block.getArgument(argIndex);
      ++argIndex;
    }
  }

  // Create an MLIR operation for each RVSDG node.
  // The mapping from RVSDG output to MLIR result is added to the valueMap for quick lookup.
  for (rvsdg::Node * rvsdgNode : rvsdg::TopDownTraverser(&region))
  {
    ::llvm::SmallVector<::mlir::Value> inputs = GetConvertedInputs(*rvsdgNode, valueMap);

    const auto & operation = rvsdgNode->GetOperation();
    if (dynamic_cast<const llvm::BitToIntegerTypeOperation *>(&operation)
        || dynamic_cast<const llvm::IntegerToBitTypeOperation *>(&operation))
    {
      valueMap[rvsdgNode->output(0)] = inputs[0];
      continue;
    }

    auto convertedNode = ConvertNode(*rvsdgNode, block, inputs);
    for (size_t i = 0; i < rvsdgNode->noutputs(); i++)
    {
      valueMap[rvsdgNode->output(i)] = convertedNode->getResult(i);
    }
  }

  // This code is used to get the results of the region
  //! It is similar to the GetConvertedInputs function
  ::llvm::SmallVector<::mlir::Value> results;
  for (size_t i = 0; i < region.nresults(); i++)
  {
    auto it = valueMap.find(region.result(i)->origin());
    if (it != valueMap.end())
    {
      results.push_back(it->second);
    }
    else
    {
      auto message = util::strfmt(
          "Unimplemented input type: ",
          region.result(i)->origin()->debug_string(),
          ": ",
          region.result(i)->origin()->Type()->debug_string(),
          " for region result: ",
          region.result(i)->debug_string(),
          " at index: ",
          i);
      JLM_UNREACHABLE(message.c_str());
    }
  }

  return results;
}

::llvm::SmallVector<::mlir::Value>
JlmToMlirConverter::GetConvertedInputs(
    const rvsdg::Node & node,
    const std::unordered_map<rvsdg::Output *, ::mlir::Value> & valueMap)
{
  ::llvm::SmallVector<::mlir::Value> inputs;
  for (size_t i = 0; i < node.ninputs(); i++)
  {
    auto it = valueMap.find(node.input(i)->origin());
    if (it != valueMap.end())
    {
      inputs.push_back(it->second);
    }
    else
    {
      auto message = util::strfmt(
          "Unimplemented input type: ",
          node.input(i)->origin()->debug_string(),
          ": ",
          node.input(i)->origin()->Type()->debug_string(),
          " for node: ",
          node.DebugString(),
          " at index: ",
          i);
      JLM_UNREACHABLE(message.c_str());
    }
  }
  return inputs;
}

::mlir::Operation *
JlmToMlirConverter::ConvertNode(
    const rvsdg::Node & node,
    ::mlir::Block & block,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  if (auto simpleNode = dynamic_cast<const rvsdg::SimpleNode *>(&node))
  {
    return ConvertSimpleNode(*simpleNode, block, inputs);
  }
  else if (auto lambda = dynamic_cast<const rvsdg::LambdaNode *>(&node))
  {
    return ConvertLambda(*lambda, block, inputs);
  }
  else if (auto gamma = dynamic_cast<const rvsdg::GammaNode *>(&node))
  {
    return ConvertGamma(*gamma, block, inputs);
  }
  else if (auto theta = dynamic_cast<const rvsdg::ThetaNode *>(&node))
  {
    return ConvertTheta(*theta, block, inputs);
  }
  else if (auto delta = dynamic_cast<const rvsdg::DeltaNode *>(&node))
  {
    return ConvertDelta(*delta, block, inputs);
  }
  else if (auto phi = dynamic_cast<const rvsdg::PhiNode *>(&node))
  {
    return ConvertPhi(*phi, block, inputs);
  }
  else
  {
    auto message = util::strfmt("Unimplemented structural node: ", node.DebugString());
    JLM_UNREACHABLE(message.c_str());
  }
}

::mlir::Operation *
JlmToMlirConverter::ConvertFpBinaryNode(
    const jlm::llvm::FBinaryOperation & op,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  switch (op.fpop())
  {
  case jlm::llvm::fpop::add:
    return Builder_->create<::mlir::arith::AddFOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  case jlm::llvm::fpop::sub:
    return Builder_->create<::mlir::arith::SubFOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  case jlm::llvm::fpop::mul:
    return Builder_->create<::mlir::arith::MulFOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  case jlm::llvm::fpop::div:
    return Builder_->create<::mlir::arith::DivFOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  case jlm::llvm::fpop::mod:
    return Builder_->create<::mlir::arith::RemFOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  default:
    JLM_UNREACHABLE("Unknown binary bitop");
  }
}

::mlir::Operation *
JlmToMlirConverter::ConvertFpCompareNode(
    const llvm::FCmpOperation & op,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  const auto & map = GetFpCmpPredicateMap();
  auto predicate = map.LookupValue(op.cmp());
  return Builder_->create<::mlir::arith::CmpFOp>(
      Builder_->getUnknownLoc(),
      Builder_->getAttr<::mlir::arith::CmpFPredicateAttr>(predicate),
      inputs[0],
      inputs[1]);
}

::mlir::Operation *
JlmToMlirConverter::ConvertBitBinaryNode(
    const rvsdg::SimpleOperation & bitOp,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  ::mlir::Operation * MlirOp = nullptr;
  if (jlm::rvsdg::is<const rvsdg::bitadd_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::AddIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitand_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::AndIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitashr_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::ShRUIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitmul_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::MulIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitor_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::OrIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitsdiv_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::DivSIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitshl_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::ShLIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitshr_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::ShRUIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitsmod_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::RemSIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitsmulh_op>(bitOp))
  {
    JLM_UNREACHABLE("Binary bit bitOp smulh not supported");
  }
  else if (jlm::rvsdg::is<const rvsdg::bitsub_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::SubIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitudiv_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::DivUIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitumod_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::RemUIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (jlm::rvsdg::is<const rvsdg::bitumulh_op>(bitOp))
  {
    JLM_UNREACHABLE("Binary bit bitOp umulh not supported");
  }
  else if (jlm::rvsdg::is<const rvsdg::bitxor_op>(bitOp))
  {
    MlirOp =
        Builder_->create<::mlir::arith::XOrIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else
  {
    JLM_UNREACHABLE("Unknown binary bitop");
  }

  return MlirOp;
}

::mlir::Operation *
JlmToMlirConverter::BitCompareNode(
    const rvsdg::SimpleOperation & bitOp,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  auto compPredicate = ::mlir::arith::CmpIPredicate::eq;
  if (jlm::rvsdg::is<const rvsdg::biteq_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::eq;
  else if (jlm::rvsdg::is<const rvsdg::bitne_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::ne;
  else if (jlm::rvsdg::is<const rvsdg::bitsge_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::sge;
  else if (jlm::rvsdg::is<const rvsdg::bitsgt_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::sgt;
  else if (jlm::rvsdg::is<const rvsdg::bitsle_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::sle;
  else if (jlm::rvsdg::is<const rvsdg::bitslt_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::slt;
  else if (jlm::rvsdg::is<const rvsdg::bituge_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::uge;
  else if (jlm::rvsdg::is<const rvsdg::bitugt_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::ugt;
  else if (jlm::rvsdg::is<const rvsdg::bitule_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::ule;
  else if (jlm::rvsdg::is<const rvsdg::bitult_op>(bitOp))
    compPredicate = ::mlir::arith::CmpIPredicate::ult;
  else
  {
    auto message = util::strfmt("Unknown compare operation: ", bitOp.debug_string());
    JLM_UNREACHABLE(message.c_str());
  }

  auto MlirOp = Builder_->create<::mlir::arith::CmpIOp>(
      Builder_->getUnknownLoc(),
      compPredicate,
      inputs[0],
      inputs[1]);
  return MlirOp;
}

::mlir::Operation *
JlmToMlirConverter::ConvertPointerCompareNode(
    const llvm::PtrCmpOperation & operation,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  static std::unordered_map<llvm::ICmpPredicate, ::mlir::LLVM::ICmpPredicate> map = {
    { llvm::ICmpPredicate::Eq, ::mlir::LLVM::ICmpPredicate::eq },
    { llvm::ICmpPredicate::Ne, ::mlir::LLVM::ICmpPredicate::ne },
    { llvm::ICmpPredicate::Ugt, ::mlir::LLVM::ICmpPredicate::ugt },
    { llvm::ICmpPredicate::Uge, ::mlir::LLVM::ICmpPredicate::uge },
    { llvm::ICmpPredicate::Ult, ::mlir::LLVM::ICmpPredicate::ult },
    { llvm::ICmpPredicate::Ule, ::mlir::LLVM::ICmpPredicate::ule },
    { llvm::ICmpPredicate::Sgt, ::mlir::LLVM::ICmpPredicate::sgt },
    { llvm::ICmpPredicate::Sge, ::mlir::LLVM::ICmpPredicate::sge },
    { llvm::ICmpPredicate::Slt, ::mlir::LLVM::ICmpPredicate::slt },
    { llvm::ICmpPredicate::Sle, ::mlir::LLVM::ICmpPredicate::sle },
  };

  const auto mlirPredicate = map.at(operation.predicate());
  auto MlirOp = Builder_->create<::mlir::LLVM::ICmpOp>(
      Builder_->getUnknownLoc(),
      mlirPredicate,
      inputs[0],
      inputs[1]);
  return MlirOp;
}

/**
 * Converts a list of memory node ids into an ArrayAttr,
 * containing one IntegerAttr for each memory node id.
 * @param context the MLIR context
 * @param memoryNodeIndices the list of indices to convert into an ArrayAttr
 * @return the created ArrayAttr
 */
static ::mlir::ArrayAttr
memoryNodeIndicesToArrayAttr(
    ::mlir::MLIRContext * context,
    const std::vector<llvm::MemoryNodeId> & memoryNodeIndices)
{
  auto int64Type = ::mlir::IntegerType::get(context, 64);
  ::llvm::SmallVector<::mlir::Attribute> intAttributes;
  for (auto memoryNodeId : memoryNodeIndices)
  {
    intAttributes.push_back(::mlir::IntegerAttr::get(int64Type, memoryNodeId));
  }
  return ::mlir::ArrayAttr::get(context, intAttributes);
}

static std::vector<llvm::AttributeSet>
getParameterAttributes(const llvm::AttributeList & attributeList)
{
  std::vector<llvm::AttributeSet> attributes;
  attributes.reserve(attributeList.numParametersWithSets());
  for (size_t index = 0; index < attributeList.numParametersWithSets(); index++)
  {
    attributes.push_back(attributeList.getParameterAttributes(index));
  }
  return attributes;
}

::mlir::Operation *
JlmToMlirConverter::ConvertSimpleNode(
    const rvsdg::SimpleNode & node,
    ::mlir::Block & block,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  ::mlir::Operation * MlirOp = nullptr;
  auto & operation = node.GetOperation();
  const auto convertMatchOperation = [this, &node, &inputs](const auto & matchOp)
  {
    // ** region Create the MLIR mapping vector **
    //! MLIR match operation can match multiple values to one index
    //! But jlm implements this with multiple mappings
    //! For easy conversion, we only created one mapping per value
    ::llvm::SmallVector<::mlir::Attribute> mappingVector;
    for (auto mapping : matchOp)
    {
      ::mlir::rvsdg::MatchRuleAttr matchRule = ::mlir::rvsdg::MatchRuleAttr::get(
          Builder_->getContext(),
          ::llvm::ArrayRef(static_cast<int64_t>(mapping.first)),
          mapping.second);

      mappingVector.push_back(matchRule);
    }
    //! The default alternative has an empty mapping
    mappingVector.push_back(::mlir::rvsdg::MatchRuleAttr::get(
        Builder_->getContext(),
        ::llvm::ArrayRef<int64_t>(),
        matchOp.default_alternative()));
    // ** endregion Create the MLIR mapping vector **

    return Builder_->create<::mlir::rvsdg::Match>(
        Builder_->getUnknownLoc(),
        ConvertType(*node.output(0)->Type()), // Control, ouput type
        inputs[0],                            // input
        ::mlir::ArrayAttr::get(Builder_->getContext(), ::llvm::ArrayRef(mappingVector)));
  };

  if (auto bitOp = dynamic_cast<const rvsdg::BitConstantOperation *>(&operation))
  {
    auto value = bitOp->value();
    MlirOp = Builder_->create<::mlir::arith::ConstantIntOp>(
        Builder_->getUnknownLoc(),
        value.to_uint(),
        value.nbits());
  }
  else if (
      auto integerConstOp = dynamic_cast<const jlm::llvm::IntegerConstantOperation *>(&operation))
  {
    auto isNegative = integerConstOp->Representation().is_negative();
    auto value = isNegative ? integerConstOp->Representation().to_int()
                            : integerConstOp->Representation().to_uint();
    MlirOp = Builder_->create<::mlir::arith::ConstantIntOp>(
        Builder_->getUnknownLoc(),
        value,
        integerConstOp->Representation().nbits());
  }
  else if (auto fpBinOp = dynamic_cast<const jlm::llvm::FBinaryOperation *>(&operation))
  {
    MlirOp = ConvertFpBinaryNode(*fpBinOp, inputs);
  }
  else if (rvsdg::is<jlm::llvm::FMulAddIntrinsicOperation>(operation))
  {
    MlirOp = Builder_->create<::mlir::LLVM::FMulAddOp>(
        Builder_->getUnknownLoc(),
        inputs[0],
        inputs[1],
        inputs[2]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerBinaryOperation>(operation))
  {
    MlirOp = ConvertIntegerBinaryOperation(
        *dynamic_cast<const jlm::llvm::IntegerBinaryOperation *>(&operation),
        inputs);
  }
  else if (auto fpOp = dynamic_cast<const llvm::ConstantFP *>(&operation))
  {
    auto size = ConvertFPType(fpOp->size());
    auto value = fpOp->constant();
    MlirOp =
        Builder_->create<::mlir::arith::ConstantFloatOp>(Builder_->getUnknownLoc(), value, size);
  }
  else if (auto zeroOp = dynamic_cast<const llvm::ConstantAggregateZeroOperation *>(&operation))
  {
    auto type = ConvertType(*zeroOp->result(0));
    MlirOp = Builder_->create<::mlir::LLVM::ZeroOp>(Builder_->getUnknownLoc(), type);
  }
  else if (auto arrOp = dynamic_cast<const llvm::ConstantDataArrayOperation *>(&operation))
  {
    auto arrayType = ConvertType(*arrOp->result(0));
    std::vector<std::int8_t> data;
    data.reserve(arrOp->getData().size());
    for (const auto byte : arrOp->getData())
      data.push_back(static_cast<std::int8_t>(byte));

    MlirOp = Builder_->create<::mlir::jlm::ConstantDataArray>(
        Builder_->getUnknownLoc(),
        arrayType,
        inputs,
        ::llvm::ArrayRef<std::int8_t>(data));
  }
  else if (auto arrOp = dynamic_cast<const llvm::ConstantArrayOperation *>(&operation))
  {
    auto arrayType = ConvertType(*arrOp->result(0));
    MlirOp =
        Builder_->create<::mlir::jlm::ConstantArray>(Builder_->getUnknownLoc(), arrayType, inputs);
  }
  else if (auto vecOp = dynamic_cast<const llvm::ConstantDataVectorOperation *>(&operation))
  {
    auto vectorType = ConvertType(*vecOp->result(0));
    MlirOp = Builder_->create<::mlir::jlm::ConstantDataVector>(
        Builder_->getUnknownLoc(),
        vectorType,
        inputs);
  }
  else if (auto structOp = dynamic_cast<const llvm::ConstantStructOperation *>(&operation))
  {
    auto structType = ConvertType(*structOp->result(0));
    MlirOp = Builder_->create<::mlir::jlm::ConstantStruct>(
        Builder_->getUnknownLoc(),
        structType,
        inputs);
  }
  else if (auto zeroOp = dynamic_cast<const llvm::ConstantAggregateZeroOperation *>(&operation))
  {
    auto type = ConvertType(*zeroOp->result(0));
    MlirOp = Builder_->create<::mlir::LLVM::ZeroOp>(Builder_->getUnknownLoc(), type);
  }
  else if (auto extractOp = dynamic_cast<const llvm::ExtractValueOperation *>(&operation))
  {
    // The LLVM dialect keeps the member indices in a DenseI64ArrayAttr rather than as operands,
    // so they are copied out of the operation and attached there.
    ::llvm::SmallVector<int64_t> position;
    for (auto index : *extractOp)
    {
      position.push_back(static_cast<int64_t>(index));
    }
    MlirOp = Builder_->create<::mlir::LLVM::ExtractValueOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*extractOp->result(0)),
        inputs[0],
        position);
  }
  else if (
      auto constantPointerNullOp =
          dynamic_cast<const llvm::ConstantPointerNullOperation *>(&operation))
  {
    // NULL pointers are a special case of ZeroOp
    auto type = ConvertType(*constantPointerNullOp->result(0));
    MlirOp = Builder_->create<::mlir::LLVM::ZeroOp>(Builder_->getUnknownLoc(), type);
  }
  else if (jlm::rvsdg::is<const rvsdg::BitBinaryOperation>(operation))
  {
    MlirOp = ConvertBitBinaryNode(operation, inputs);
  }
  else if (auto fpBinOp = dynamic_cast<const jlm::llvm::FBinaryOperation *>(&operation))
  {
    MlirOp = ConvertFpBinaryNode(*fpBinOp, inputs);
  }
  else if (rvsdg::is<const jlm::llvm::FNegOperation>(operation))
  {
    MlirOp = Builder_->create<::mlir::arith::NegFOp>(Builder_->getUnknownLoc(), inputs[0]);
  }
  else if (auto fpextOp = dynamic_cast<const jlm::llvm::FPExtOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::ExtFOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*fpextOp->result(0)),
        inputs[0]);
  }
  else if (auto fptruncOp = dynamic_cast<const jlm::llvm::FPTruncOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::TruncFOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*fptruncOp->result(0)),
        inputs[0]);
  }
  else if (auto fptosiOp = dynamic_cast<const jlm::llvm::FPToSIOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::FPToSIOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*fptosiOp->result(0)),
        inputs[0]);
  }
  else if (auto fptouiOp = dynamic_cast<const jlm::llvm::FPToUIOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::FPToUIOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*fptouiOp->result(0)),
        inputs[0]);
  }
  else if (auto uitofpOp = dynamic_cast<const jlm::llvm::UIToFPOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::UIToFPOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*uitofpOp->result(0)),
        inputs[0]);
  }

  else if (jlm::rvsdg::is<const rvsdg::BitCompareOperation>(operation))
  {
    MlirOp = BitCompareNode(operation, inputs);
  }
  else if (auto fpCmpOp = dynamic_cast<const llvm::FCmpOperation *>(&operation))
  {
    MlirOp = ConvertFpCompareNode(*fpCmpOp, inputs);
  }
  else if (auto pointerCompareOp = dynamic_cast<const llvm::PtrCmpOperation *>(&operation))
  {
    MlirOp = ConvertPointerCompareNode(*pointerCompareOp, inputs);
  }
  else if (const auto zextOperation = dynamic_cast<const llvm::ZExtOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::ExtUIOp>(
        Builder_->getUnknownLoc(),
        Builder_->getIntegerType(zextOperation->ndstbits()),
        inputs[0]);
  }
  else if (auto sextOp = dynamic_cast<const jlm::llvm::SExtOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::ExtSIOp>(
        Builder_->getUnknownLoc(),
        Builder_->getIntegerType(sextOp->ndstbits()),
        inputs[0]);
  }
  else if (auto sitofpOp = dynamic_cast<const llvm::SIToFPOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::SIToFPOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*sitofpOp->result(0)),
        inputs[0]);
  }
  else if (auto truncOp = dynamic_cast<const jlm::llvm::TruncOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::arith::TruncIOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*truncOp->result(0)),
        inputs[0]);
  }
  else if (auto intToPtrOp = dynamic_cast<const llvm::IntToPtrOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::LLVM::IntToPtrOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*intToPtrOp->result(0)),
        inputs[0]);
  }
  else if (auto ptrToIntOp = dynamic_cast<const llvm::PtrToIntOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::LLVM::PtrToIntOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*ptrToIntOp->result(0)),
        inputs[0]);
  }
  else if (auto bitCastOp = dynamic_cast<const jlm::llvm::BitCastOperation *>(&operation))
  {
    auto srcType = bitCastOp->argument(0);
    auto dstType = bitCastOp->result(0);

    // BitCast on pointer types maps to LLVM::BitcastOp
    if (rvsdg::is<llvm::PointerType>(*srcType) && rvsdg::is<llvm::PointerType>(*dstType))
    {
      MlirOp = Builder_->create<::mlir::LLVM::BitcastOp>(
          Builder_->getUnknownLoc(),
          ConvertType(*bitCastOp->result(0)),
          inputs[0]);
    }
    // BitCast on integer types maps to arith::ExtUIOp or arith::TruncIOp depending on size
    else if (auto srcBitType = dynamic_cast<const rvsdg::BitType *>(srcType.get()))
    {
      if (auto dstBitType = dynamic_cast<const rvsdg::BitType *>(dstType.get()))
      {
        auto srcBits = srcBitType->nbits();
        auto dstBits = dstBitType->nbits();

        if (dstBits > srcBits)
        {
          MlirOp = Builder_->create<::mlir::arith::ExtUIOp>(
              Builder_->getUnknownLoc(),
              ConvertType(*bitCastOp->result(0)),
              inputs[0]);
        }
        else if (dstBits < srcBits)
        {
          MlirOp = Builder_->create<::mlir::arith::TruncIOp>(
              Builder_->getUnknownLoc(),
              ConvertType(*bitCastOp->result(0)),
              inputs[0]);
        }
        else
        {
          // Same bit width - just pass through
          MlirOp = Builder_->create<::mlir::LLVM::BitcastOp>(
              Builder_->getUnknownLoc(),
              ConvertType(*bitCastOp->result(0)),
              inputs[0]);
        }
      }
    }
    // The arith dialect ops used for the bit operand cases above reject LLVM dialect vector
    // types, so bitcasts with a vector operand keep their LLVM bitcast form.
    else if (dynamic_cast<const llvm::VectorType *>(srcType.get()))
    {
      MlirOp = Builder_->create<::mlir::LLVM::BitcastOp>(
          Builder_->getUnknownLoc(),
          ConvertType(*bitCastOp->result(0)),
          inputs[0]);
    }
    else
    {
      auto message =
          util::strfmt("Unsupported bitcast type combination: ", bitCastOp->debug_string());
      JLM_UNREACHABLE(message.c_str());
    }
  }
  else if (dynamic_cast<const jlm::llvm::FunctionToPointerOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::FuncToPtr>(
        Builder_->getUnknownLoc(),
        Builder_->getType<::mlir::LLVM::LLVMPointerType>(),
        inputs[0]);
  }
  else if (auto ptrToFnOp = dynamic_cast<const jlm::llvm::PointerToFunctionOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::PtrToFunc>(
        Builder_->getUnknownLoc(),
        ConvertType(*ptrToFnOp->result(0)),
        inputs[0]);
  }
  // ** region structural nodes **
  else if (auto ctlOp = dynamic_cast<const rvsdg::ControlConstantOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::rvsdg::ConstantCtrl>(
        Builder_->getUnknownLoc(),
        ConvertType(*node.output(0)->Type()), // Control, ouput type
        ctlOp->value().alternative());
  }
  else if (auto vaOp = dynamic_cast<const llvm::VariadicArgumentListOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::CreateVarArgList>(
        Builder_->getUnknownLoc(),
        ConvertType(*vaOp->result(0)),
        inputs);
  }
  else if (auto undefOp = dynamic_cast<const llvm::UndefValueOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::Undef>(
        Builder_->getUnknownLoc(),
        ConvertType(undefOp->GetType()));
  }
  else if (auto freeOp = dynamic_cast<const jlm::llvm::FreeOperation *>(&operation))
  {
    auto nMemstates = freeOp->narguments() - 2; // Subtract for pointer and io state

    std::vector<::mlir::Type> memoryStates(
        nMemstates,
        Builder_->getType<::mlir::rvsdg::MemStateEdgeType>());
    MlirOp = Builder_->create<::mlir::jlm::Free>(
        Builder_->getUnknownLoc(),
        Builder_->getType<::mlir::rvsdg::IOStateEdgeType>(),
        ::mlir::TypeRange(::llvm::ArrayRef(memoryStates)),
        inputs[0],
        inputs[1],
        ::mlir::ValueRange({ std::next(inputs.begin(), 2), inputs.end() }));
  }
  else if (auto alloca_op = dynamic_cast<const jlm::llvm::AllocaOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::Alloca>(
        Builder_->getUnknownLoc(),
        ConvertType(*alloca_op->result(0)),                               // ptr
        ConvertType(*alloca_op->result(1)),                               // memstate
        ConvertType(*alloca_op->allocatedType()),                         // value type
        inputs[0],                                                        // size
        alloca_op->alignment(),                                           // alignment
        ::mlir::ValueRange({ std::next(inputs.begin()), inputs.end() })); // inputMemStates
  }
  else if (auto malloc_op = dynamic_cast<const jlm::llvm::MallocOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::Malloc>(
        Builder_->getUnknownLoc(),
        ConvertType(*malloc_op->result(0)), // ptr
        ConvertType(*malloc_op->result(1)), // IOState
        ConvertType(*malloc_op->result(2)), // memstate
        inputs[0],                          // size
        inputs[1]                           // IOState
    );
  }
  else if (auto load_op = dynamic_cast<const jlm::llvm::LoadOperation *>(&operation))
  {
    const bool isVolatile = rvsdg::is<jlm::llvm::LoadVolatileOperation>(operation);

    // A volatile load threads an I/O state in and out; a non-volatile one does not.
    ::mlir::Value inputIoState = isVolatile ? inputs[1] : nullptr;
    ::mlir::Type outputIoState =
        isVolatile ? Builder_->getType<::mlir::rvsdg::IOStateEdgeType>() : nullptr;

    MlirOp = Builder_->create<::mlir::jlm::Load>(
        Builder_->getUnknownLoc(),
        ConvertType(*load_op->result(0)),                     // loaded value
        outputIoState,                                        // output I/O state
        GetMemStateRange(load_op->NumMemoryStates()),         // output memory states
        inputs[0],                                            // pointer
        Builder_->getI64IntegerAttr(load_op->GetAlignment()), // alignment
        Builder_->getBoolAttr(isVolatile),                    // isVolatile
        inputIoState,
        ::mlir::ValueRange(
            { std::next(inputs.begin(), isVolatile ? 2 : 1), inputs.end() })); // inputMemStates
  }
  else if (auto store_op = dynamic_cast<const jlm::llvm::StoreOperation *>(&operation))
  {
    const bool isVolatile = rvsdg::is<jlm::llvm::StoreVolatileOperation>(operation);

    // A volatile store threads an I/O state in and out; a non-volatile one does not.
    ::mlir::Value inputIoState = isVolatile ? inputs[2] : nullptr;
    ::mlir::Type outputIoState =
        isVolatile ? Builder_->getType<::mlir::rvsdg::IOStateEdgeType>() : nullptr;

    MlirOp = Builder_->create<::mlir::jlm::Store>(
        Builder_->getUnknownLoc(),
        outputIoState,
        GetMemStateRange(store_op->NumMemoryStates()),         // output memory states
        inputs[0],                                             // pointer
        inputs[1],                                             // value
        Builder_->getI64IntegerAttr(store_op->GetAlignment()), // alignment
        Builder_->getBoolAttr(isVolatile),                     // isVolatile
        inputIoState,
        ::mlir::ValueRange(
            { std::next(inputs.begin(), isVolatile ? 3 : 2), inputs.end() })); // inputMemStates
  }
  else if (rvsdg::is<jlm::llvm::MemoryStateMergeOperation>(operation))
  {
    MlirOp = Builder_->create<::mlir::rvsdg::MemStateMerge>(
        Builder_->getUnknownLoc(),
        ConvertType(*node.output(0)->Type()),
        inputs);
  }
  else if (rvsdg::is<jlm::llvm::IOBarrierOperation>(operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::IOBarrier>(
        Builder_->getUnknownLoc(),
        ConvertType(*node.output(0)->Type()),
        inputs[0],
        inputs[1]);
  }
  else if (
      auto hoistBarrierOp = dynamic_cast<const llvm::MemoryHoistBarrierOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::jlm::MemoryHoistBarrier>(
        Builder_->getUnknownLoc(),
        Builder_->getType<::mlir::LLVM::LLVMPointerType>(),
        inputs[0], // address
        inputs[1], // ioState
        hoistBarrierOp->getDereferenceableSize());
  }
  else if (auto op = dynamic_cast<const llvm::GetElementPtrOperation *>(&operation))
  {
    MlirOp = ConvertGetElementPtr(*op, node, inputs);
  }
  else if (auto selectOp = dynamic_cast<const llvm::SelectOperation *>(&operation))
  {
    assert(selectOp->nresults() == 1);
    assert(inputs.size() == 3);
    MlirOp = Builder_->create<::mlir::arith::SelectOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*selectOp->result(0)),
        inputs[0],
        inputs[1],
        inputs[2]);
  }
  else if (auto matchOp = dynamic_cast<const jlm::llvm::MatchOperation *>(&operation))
  {
    MlirOp = convertMatchOperation(*matchOp);
  }
  else if (auto callOp = dynamic_cast<const jlm::llvm::CallOperation *>(&operation))
  {
    const auto & functionType = *callOp->GetFunctionType();
    ::llvm::SmallVector<::mlir::Type> resultTypes;
    for (size_t i = 0; i < functionType.NumResults(); i++)
    {
      resultTypes.push_back(ConvertType(functionType.ResultType(i)));
    }

    const auto & ioState = jlm::llvm::CallOperation::GetIOStateInput(node);
    const auto & memoryState = jlm::llvm::CallOperation::GetMemoryStateInput(node);
    const ::llvm::SmallVector<::mlir::Value> arguments(
        inputs.begin() + 1,
        inputs.begin() + ioState.index());
    const auto & attributeList = callOp->getAttributes();
    const auto parameterAttributes = getParameterAttributes(attributeList);

    size_t maxParameterAttributeSlots = ioState.index() - 1;
    if (maxParameterAttributeSlots > 0)
    {
      const auto & lastArgument = *node.input(ioState.index() - 1);
      if (rvsdg::is<llvm::VariableArgumentType>(lastArgument.Type()))
      {
        maxParameterAttributeSlots =
            maxParameterAttributeSlots - 1 + GetVariadicArgumentCount(*lastArgument.origin());
      }
    }
    for (size_t index = maxParameterAttributeSlots; index < parameterAttributes.size(); index++)
    {
      if (parameterAttributes[index].numAttributes() != 0)
      {
        throw util::Error(util::strfmt(
            "Call carries parameter attributes on argument ",
            index,
            ", but the call has only ",
            maxParameterAttributeSlots,
            " arguments."));
      }
    }

    auto convertType = [this](const rvsdg::Type & type)
    {
      return ConvertType(type);
    };
    auto argAttrs = SerializeArgumentAttributes(
        *Builder_,
        parameterAttributes,
        parameterAttributes.size(),
        convertType);
    auto resAttrs = SerializeResultAttributes(
        *Builder_,
        attributeList.getReturnAttributes(),
        functionType.NumResults(),
        convertType);

    MlirOp = Builder_->create<::mlir::jlm::Call>(
        Builder_->getUnknownLoc(),
        resultTypes,
        inputs[0],
        ::mlir::ValueRange(arguments),
        inputs[ioState.index()],
        inputs[memoryState.index()],
        SerializeCallingConventionString(*Builder_, callOp->getCallingConvention()),
        argAttrs,
        resAttrs);

    try
    {
      SetFunctionAttributes(*MlirOp, *Builder_, attributeList.getFunctionAttributes(), convertType);
    }
    catch (...)
    {
      MlirOp->destroy();
      throw;
    }
  }
  else if (
      auto lambdaStateSplit =
          dynamic_cast<const llvm::LambdaEntryMemoryStateSplitOperation *>(&operation))
  {
    auto memoryNodeIndicesAttr =
        memoryNodeIndicesToArrayAttr(Builder_->getContext(), lambdaStateSplit->getMemoryNodeIds());

    ::llvm::SmallVector<::mlir::Type> resultTypes;
    for (size_t i = 0; i < lambdaStateSplit->nresults(); i++)
    {
      resultTypes.push_back(ConvertType(*lambdaStateSplit->result(i).get()));
    }
    MlirOp = Builder_->create<::mlir::rvsdg::LambdaEntryMemoryStateSplit>(
        Builder_->getUnknownLoc(),
        ::llvm::ArrayRef(resultTypes), // output types
        inputs[0],                     // input
        memoryNodeIndicesAttr);
  }
  else if (
      auto lambdaStateMerge =
          dynamic_cast<const jlm::llvm::LambdaExitMemoryStateMergeOperation *>(&operation))
  {
    auto memoryNodeIndicesAttr =
        memoryNodeIndicesToArrayAttr(Builder_->getContext(), lambdaStateMerge->getMemoryNodeIds());

    ::llvm::SmallVector<::mlir::Type> resultTypes;
    for (size_t i = 0; i < lambdaStateMerge->nresults(); i++)
    {
      resultTypes.push_back(ConvertType(*lambdaStateMerge->result(i).get()));
    }
    MlirOp = Builder_->create<::mlir::rvsdg::LambdaExitMemoryStateMerge>(
        Builder_->getUnknownLoc(),
        ::llvm::ArrayRef(resultTypes), // output type
        ::mlir::ValueRange(inputs),    // inputs
        memoryNodeIndicesAttr);
  }
  else if (
      auto callStateSplit =
          dynamic_cast<const jlm::llvm::CallExitMemoryStateSplitOperation *>(&operation))
  {
    auto memoryNodeIndicesAttr =
        memoryNodeIndicesToArrayAttr(Builder_->getContext(), callStateSplit->getMemoryNodeIds());

    ::llvm::SmallVector<::mlir::Type> resultTypes;
    for (size_t i = 0; i < callStateSplit->nresults(); i++)
    {
      resultTypes.push_back(ConvertType(*callStateSplit->result(i).get()));
    }
    MlirOp = Builder_->create<::mlir::rvsdg::CallExitMemoryStateSplit>(
        Builder_->getUnknownLoc(),
        ::llvm::ArrayRef(resultTypes), // output types
        inputs[0],                     // input
        memoryNodeIndicesAttr);
  }
  else if (
      auto callStateMerge =
          dynamic_cast<const jlm::llvm::CallEntryMemoryStateMergeOperation *>(&operation))
  {
    auto memoryNodeIndicesAttr =
        memoryNodeIndicesToArrayAttr(Builder_->getContext(), callStateMerge->getMemoryNodeIds());

    ::llvm::SmallVector<::mlir::Type> resultTypes;
    for (size_t i = 0; i < callStateMerge->nresults(); i++)
    {
      resultTypes.push_back(ConvertType(*callStateMerge->result(i).get()));
    }
    MlirOp = Builder_->create<::mlir::rvsdg::CallEntryMemoryStateMerge>(
        Builder_->getUnknownLoc(),
        ::llvm::ArrayRef(resultTypes), // output type
        ::mlir::ValueRange(inputs),    // inputs
        memoryNodeIndicesAttr);
  }
  else if (auto memoryStateJoin = dynamic_cast<const llvm::MemoryStateJoinOperation *>(&operation))
  {
    ::mlir::Type resultType = ConvertType(*memoryStateJoin->result(0));

    MlirOp = Builder_->create<::mlir::rvsdg::MemoryStateJoin>(
        Builder_->getUnknownLoc(),
        resultType,
        ::mlir::ValueRange(inputs));
  }
  // ** endregion structural nodes **
  else if (auto memcpy = dynamic_cast<const llvm::MemCpyOperation *>(&operation))
  {
    // Convert a MemCpy to MLIR jlm.memcpy. The op is volatile iff it threads an I/O
    // state; volatile MemCpy inputs are dst(0), src(1), len(2), ioState(3), memStates(4+),
    // while non-volatile ones are dst(0), src(1), len(2), memStates(3+).
    const bool isVolatile =
        dynamic_cast<const llvm::MemCpyVolatileOperation *>(&operation) != nullptr;

    const size_t numMemStates = memcpy->NumMemoryStates();
    const size_t memStateOffset = inputs.size() - numMemStates;
    ::mlir::ValueRange memStates({ std::next(inputs.begin(), memStateOffset), inputs.end() });

    // A volatile copy threads an I/O state in and out; a non-volatile one does not.
    ::mlir::Value inputIoState = isVolatile ? inputs[memStateOffset - 1] : nullptr;
    ::mlir::Type outputIoState =
        isVolatile ? Builder_->getType<::mlir::rvsdg::IOStateEdgeType>() : nullptr;

    MlirOp = Builder_->create<::mlir::jlm::Memcpy>(
        Builder_->getUnknownLoc(),
        outputIoState,
        GetMemStateRange(memcpy->NumMemoryStates()),
        inputs[0], // dst
        inputs[1], // src
        inputs[2], // len
        isVolatile,
        inputIoState,
        memStates);
  }
  else if (auto memset = dynamic_cast<const llvm::MemSetOperation *>(&operation))
  {
    // Convert a MemSet to MLIR jlm.memset. The op is volatile iff it threads an I/O
    // state; volatile MemSet inputs are dst(0), value(1), len(2), ioState(3), memStates(4+),
    // while non-volatile ones are dst(0), value(1), len(2), memStates(3+).
    const bool isVolatile =
        dynamic_cast<const llvm::MemSetVolatileOperation *>(&operation) != nullptr;

    const size_t numMemStates = memset->numMemoryStates();
    const size_t memStateOffset = inputs.size() - numMemStates;
    ::mlir::ValueRange memStates({ std::next(inputs.begin(), memStateOffset), inputs.end() });

    // A volatile memset threads an I/O state in and out; a non-volatile one does not.
    ::mlir::Value inputIoState = isVolatile ? inputs[memStateOffset - 1] : nullptr;
    ::mlir::Type outputIoState =
        isVolatile ? Builder_->getType<::mlir::rvsdg::IOStateEdgeType>() : nullptr;

    MlirOp = Builder_->create<::mlir::jlm::MemSet>(
        Builder_->getUnknownLoc(),
        outputIoState,
        GetMemStateRange(memset->numMemoryStates()),
        inputs[0], // dst
        inputs[1], // value
        inputs[2], // len
        isVolatile,
        inputIoState,
        memStates);
  }
  else if (auto vectorBinaryOp = dynamic_cast<const llvm::VectorBinaryOperation *>(&operation))
  {
    MlirOp = ConvertVectorBinaryNode(*vectorBinaryOp, inputs);
  }
  else if (auto vectorUnaryOp = dynamic_cast<const llvm::VectorUnaryOperation *>(&operation))
  {
    MlirOp = ConvertVectorUnaryNode(*vectorUnaryOp, inputs);
  }
  else if (dynamic_cast<const llvm::ExtractElementOperation *>(&operation))
  {
    MlirOp = Builder_->create<::mlir::LLVM::ExtractElementOp>(
        Builder_->getUnknownLoc(),
        inputs[0],
        inputs[1]);
  }
  else
  {
    auto message = util::strfmt("Unimplemented simple node: ", operation.debug_string());
    JLM_UNREACHABLE(message.c_str());
  }

  block.push_back(MlirOp);
  return MlirOp;
}

::llvm::SmallVector<::mlir::Type>
JlmToMlirConverter::GetMemStateRange(size_t nresults)
{
  ::llvm::SmallVector<::mlir::Type> typeRange;
  for (size_t i = 0; i < nresults; ++i)
  {
    typeRange.push_back(Builder_->getType<::mlir::rvsdg::MemStateEdgeType>());
  }
  return typeRange;
}

::mlir::Operation *
JlmToMlirConverter::ConvertLambda(
    const rvsdg::LambdaNode & lambdaNode,
    ::mlir::Block & block,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  auto & lambdaOperation = dynamic_cast<llvm::LlvmLambdaOperation &>(lambdaNode.GetOperation());
  const auto & attributeList = lambdaOperation.attributeList();
  const auto argumentAttributes = getParameterAttributes(attributeList);

  auto & region = *lambdaNode.subregion();
  // Padded to the region's argument count: context values occupy a slot but carry none.
  auto convertType = [this](const rvsdg::Type & type)
  {
    return ConvertType(type);
  };
  auto argAttrs =
      SerializeArgumentAttributes(*Builder_, argumentAttributes, region.narguments(), convertType);
  auto resAttrs = SerializeResultAttributes(
      *Builder_,
      attributeList.getReturnAttributes(),
      region.nresults(),
      convertType);

  auto lambda = Builder_->create<::mlir::rvsdg::LambdaNode>(
      Builder_->getUnknownLoc(),
      ConvertType(*lambdaNode.output()->Type()),
      Builder_->getStringAttr(lambdaOperation.name()),
      Builder_->getStringAttr(llvm::linkageToString(lambdaOperation.linkage())),
      SerializeCallingConventionString(*Builder_, lambdaOperation.callingConvention()),
      argAttrs,
      resAttrs,
      inputs);

  try
  {
    SetFunctionAttributes(*lambda, *Builder_, attributeList.getFunctionAttributes(), convertType);
  }
  catch (...)
  {
    lambda->destroy();
    throw;
  }

  block.push_back(lambda);

  auto & lambdaBlock = lambda.getRegion().emplaceBlock();
  auto regionResults = ConvertRegion(*lambdaNode.subregion(), lambdaBlock);
  auto lambdaResult =
      Builder_->create<::mlir::rvsdg::LambdaResult>(Builder_->getUnknownLoc(), regionResults);
  lambdaBlock.push_back(lambdaResult);

  return lambda;
}

::llvm::SmallVector<::mlir::Type>
JlmToMlirConverter::ConvertOutputTypes(const rvsdg::StructuralNode & node)
{
  ::llvm::SmallVector<::mlir::Type> outputTypes;
  for (size_t i = 0; i < node.noutputs(); ++i)
  {
    outputTypes.push_back(ConvertType(*node.output(i)->Type()));
  }
  return outputTypes;
}

::mlir::Operation *
JlmToMlirConverter::ConvertGamma(
    const rvsdg::GammaNode & gammaNode,
    ::mlir::Block & block,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  auto & gammaOp = *util::assertedCast<const rvsdg::GammaOperation>(&gammaNode.GetOperation());

  // The predicate is always the first input
  // Predicate is used to select the region to execute
  ::mlir::Value predicate = inputs[0];

  auto gamma = Builder_->create<::mlir::rvsdg::GammaNode>(
      Builder_->getUnknownLoc(),
      ::mlir::TypeRange(ConvertOutputTypes(gammaNode)), // Ouputs types
      predicate,
      ::mlir::ValueRange({ std::next(inputs.begin()), inputs.end() }), // Inputs
      gammaOp.nalternatives()                                          // regionsCount
  );
  block.push_back(gamma);

  for (size_t i = 0; i < gammaOp.nalternatives(); ++i)
  {
    auto & gammaBlock = gamma.getRegion(i).emplaceBlock();
    auto regionResults = ConvertRegion(*gammaNode.subregion(i), gammaBlock);
    auto gammaResult =
        Builder_->create<::mlir::rvsdg::GammaResult>(Builder_->getUnknownLoc(), regionResults);
    gammaBlock.push_back(gammaResult);
  }

  return gamma;
}

::mlir::Operation *
JlmToMlirConverter::ConvertTheta(
    const rvsdg::ThetaNode & thetaNode,
    ::mlir::Block & block,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  ::llvm::SmallVector<::mlir::NamedAttribute> attributes;

  auto theta = Builder_->create<::mlir::rvsdg::ThetaNode>(
      Builder_->getUnknownLoc(),
      ::mlir::TypeRange(ConvertOutputTypes(thetaNode)),
      ::mlir::ValueRange(::llvm::ArrayRef(inputs)),
      attributes);

  block.push_back(theta);
  auto & thetaBlock = theta.getRegion().emplaceBlock();
  auto regionResults = ConvertRegion(*thetaNode.subregion(), thetaBlock);
  auto results = ::mlir::ValueRange({ std::next(regionResults.begin()), regionResults.end() });
  auto thetaResult = Builder_->create<::mlir::rvsdg::ThetaResult>(
      Builder_->getUnknownLoc(),
      regionResults[0],
      results);
  thetaBlock.push_back(thetaResult);
  return theta;
}

::mlir::Operation *
JlmToMlirConverter::ConvertDelta(
    const rvsdg::DeltaNode & deltaNode,
    ::mlir::Block & block,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  auto op = util::assertedCast<const llvm::LlvmDeltaOperation>(&deltaNode.GetOperation());
  auto delta = Builder_->create<::mlir::rvsdg::DeltaNode>(
      Builder_->getUnknownLoc(),
      Builder_->getType<::mlir::LLVM::LLVMPointerType>(),
      inputs,
      ::llvm::StringRef(op->name()),
      ::llvm::StringRef(llvm::linkageToString(op->linkage())),
      ::llvm::StringRef(op->Section()),
      op->constant(),
      Builder_->getI64IntegerAttr(op->getAlignment()));
  block.push_back(delta);
  auto & deltaBlock = delta.getRegion().emplaceBlock();
  auto regionResults = ConvertRegion(*deltaNode.subregion(), deltaBlock);
  JLM_ASSERT(regionResults.size() == 1); // Delta nodes have 1 output
  auto deltaResult =
      Builder_->create<::mlir::rvsdg::DeltaResult>(Builder_->getUnknownLoc(), regionResults[0]);
  deltaBlock.push_back(deltaResult);
  return delta;
}

::mlir::Operation *
JlmToMlirConverter::ConvertPhi(
    const rvsdg::PhiNode & phiNode,
    ::mlir::Block & block,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  auto phi = Builder_->create<::mlir::rvsdg::PhiNode>(
      Builder_->getUnknownLoc(),
      ::llvm::ArrayRef(ConvertOutputTypes(phiNode)),
      ::mlir::ValueRange(inputs));

  block.push_back(phi);

  auto & phiBlock = phi.getRegion().emplaceBlock();
  auto regionResults = ConvertRegion(*phiNode.subregion(), phiBlock);
  auto phiResult =
      Builder_->create<::mlir::rvsdg::PhiResult>(Builder_->getUnknownLoc(), regionResults);
  phiBlock.push_back(phiResult);

  return phi;
}

::mlir::Operation *
JlmToMlirConverter::ConvertGetElementPtr(
    const llvm::GetElementPtrOperation & operation,
    const rvsdg::SimpleNode & node,
    const ::llvm::SmallVector<::mlir::Value> & inputs)
{
  // The dialect's verifier requires an index selecting a struct member to be folded into
  // rawConstantIndices, while an index stepping through an array may stay an operand. The type
  // walk below tracks which index positions descend into a struct.
  ::llvm::SmallVector<::mlir::LLVM::GEPArg> indices;

  // The first index steps the pointee type itself, so it can never select a struct member; from
  // the second index on, the type being stepped decides.
  auto indexedType = operation.getPointeeType();
  for (size_t n = 1; n < inputs.size(); n++)
  {
    if (n == 1)
    {
      indices.push_back(inputs[n]);
      continue;
    }

    if (const auto structType = dynamic_cast<const llvm::StructType *>(indexedType.get()))
    {
      // Trace the value out: the dialect cannot fold it from an operand, even when the constant
      // sits behind a loop-invariant value or an extension.
      const auto constant = llvm::tryGetConstantSignedInteger(*node.input(n)->origin());
      if (!constant.has_value() || constant.value() < 0
          || static_cast<size_t>(constant.value()) >= structType->numElements())
      {
        throw util::Error(
            "backend : Index into a struct type of getelementptr is not a constant within the "
            "bounds of the struct. MLIR's LLVM dialect needs a literal index for a struct "
            "element.");
      }

      indices.push_back(static_cast<int32_t>(constant.value()));
      indexedType = structType->getElementType(constant.value());
      continue;
    }

    indices.push_back(inputs[n]);

    if (const auto arrayType = dynamic_cast<const llvm::ArrayType *>(indexedType.get()))
    {
      indexedType = arrayType->GetElementType();
    }
    else if (const auto vectorType = dynamic_cast<const llvm::VectorType *>(indexedType.get()))
    {
      indexedType = vectorType->Type();
    }
    else
    {
      indexedType.reset();
    }
  }

  return Builder_->create<::mlir::LLVM::GEPOp>(
      Builder_->getUnknownLoc(),
      ConvertType(*operation.result(0)),        // resultType
      ConvertType(*operation.getPointeeType()), // elementType
      inputs[0],                                // basePtr
      ::llvm::ArrayRef<::mlir::LLVM::GEPArg>(indices));
}

::mlir::FloatType
JlmToMlirConverter::ConvertFPType(const llvm::fpsize size)
{
  switch (size)
  {
  case jlm::llvm::fpsize::half:
    return Builder_->getF16Type();
  case jlm::llvm::fpsize::flt:
    return Builder_->getF32Type();
  case jlm::llvm::fpsize::dbl:
    return Builder_->getF64Type();
  case jlm::llvm::fpsize::x86fp80:
    return Builder_->getF80Type();
  case jlm::llvm::fpsize::fp128:
    return Builder_->getF128Type();
  default:
    auto message = util::strfmt(
        "Floating point type conversion not implemented: ",
        llvm::FloatingPointType(size).debug_string());
    JLM_UNREACHABLE(message.c_str());
  }
}

::mlir::FunctionType
JlmToMlirConverter::ConvertFunctionType(const jlm::rvsdg::FunctionType & functionType)
{
  ::llvm::SmallVector<::mlir::Type> argumentTypes;
  for (size_t i = 0; i < functionType.NumArguments(); i++)
  {
    argumentTypes.push_back(ConvertType(functionType.ArgumentType(i)));
  }
  ::llvm::SmallVector<::mlir::Type> resultTypes;
  for (size_t i = 0; i < functionType.NumResults(); i++)
  {
    resultTypes.push_back(ConvertType(functionType.ResultType(i)));
  }
  return Builder_->getFunctionType(argumentTypes, resultTypes);
}

::mlir::Type
JlmToMlirConverter::ConvertType(const rvsdg::Type & type)
{
  if (auto bt = dynamic_cast<const rvsdg::BitType *>(&type))
  {
    return Builder_->getIntegerType(bt->nbits());
  }
  else if (auto it = dynamic_cast<const jlm::llvm::IntegerType *>(&type))
  {
    return Builder_->getIntegerType(it->numBits());
  }
  else if (auto fpt = dynamic_cast<const jlm::llvm::FloatingPointType *>(&type))
  {
    return ConvertFPType(fpt->size());
  }
  else if (rvsdg::is<llvm::IOStateType>(type))
  {
    return Builder_->getType<::mlir::rvsdg::IOStateEdgeType>();
  }
  else if (rvsdg::is<llvm::MemoryStateType>(type))
  {
    return Builder_->getType<::mlir::rvsdg::MemStateEdgeType>();
  }
  else if (auto clt = dynamic_cast<const rvsdg::ControlType *>(&type))
  {
    return Builder_->getType<::mlir::rvsdg::RVSDG_CTRLType>(clt->nalternatives());
  }
  else if (rvsdg::is<llvm::PointerType>(type))
  {
    return Builder_->getType<::mlir::LLVM::LLVMPointerType>();
  }
  else if (auto arrayType = dynamic_cast<const llvm::ArrayType *>(&type))
  {
    return Builder_->getType<::mlir::LLVM::LLVMArrayType>(
        ConvertType(arrayType->element_type()),
        arrayType->nelements());
  }
  else if (auto vectorType = dynamic_cast<const llvm::VectorType *>(&type))
  {
    const bool isScalable = rvsdg::is<llvm::ScalableVectorType>(type);
    return ::mlir::LLVM::getVectorType(
        ConvertType(vectorType->type()),
        vectorType->size(),
        isScalable);
  }
  else if (auto functionType = dynamic_cast<const jlm::rvsdg::FunctionType *>(&type))
  {
    return ConvertFunctionType(*functionType);
  }
  else if (rvsdg::is<const llvm::VariableArgumentType>(type))
  {
    return Builder_->getType<::mlir::jlm::VarargListType>();
  }
  else if (rvsdg::is<const rvsdg::UnitType>(type))
  {
    return Builder_->getType<::mlir::NoneType>();
  }
  else if (auto structType = dynamic_cast<const llvm::StructType *>(&type))
  {
    std::vector<::mlir::Type> elements;
    for (size_t i = 0; i < structType->numElements(); i++)
    {
      elements.push_back(ConvertType(*structType->getElementType(i)));
    }

    if (structType->IsLiteral())
    {
      return ::mlir::LLVM::LLVMStructType::getLiteral(
          Builder_->getContext(),
          elements,
          structType->IsPacked());
    }
    else
    {
      auto mlirStructType = ::mlir::LLVM::LLVMStructType::getIdentified(
          Builder_->getContext(),
          structType->GetName());
      if (mlirStructType.isInitialized())
        return mlirStructType;
      if (mlirStructType.setBody(elements, structType->IsPacked()).failed())
      {
        throw util::Error("Not able to set the body of struct in the MLIR backend.");
      }
      return mlirStructType;
    }
  }
  else
  {
    auto message = util::strfmt("Type conversion not implemented: ", type.debug_string());
    JLM_UNREACHABLE(message.c_str());
  }
}

::mlir::Operation *
JlmToMlirConverter::ConvertIntegerBinaryOperation(
    const jlm::llvm::IntegerBinaryOperation & operation,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  if (rvsdg::is<jlm::llvm::IntegerAddOperation>(operation))
  {
    return Builder_->create<::mlir::arith::AddIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerSubOperation>(operation))
  {
    return Builder_->create<::mlir::arith::SubIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerMulOperation>(operation))
  {
    return Builder_->create<::mlir::arith::MulIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerSDivOperation>(operation))
  {
    return Builder_->create<::mlir::arith::DivSIOp>(
        Builder_->getUnknownLoc(),
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerUDivOperation>(operation))
  {
    return Builder_->create<::mlir::arith::DivUIOp>(
        Builder_->getUnknownLoc(),
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerSRemOperation>(operation))
  {
    return Builder_->create<::mlir::arith::RemSIOp>(
        Builder_->getUnknownLoc(),
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerURemOperation>(operation))
  {
    return Builder_->create<::mlir::arith::RemUIOp>(
        Builder_->getUnknownLoc(),
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerAShrOperation>(operation))
  {
    return Builder_->create<::mlir::LLVM::AShrOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerShlOperation>(operation))
  {
    return Builder_->create<::mlir::LLVM::ShlOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerLShrOperation>(operation))
  {
    return Builder_->create<::mlir::LLVM::LShrOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerAndOperation>(operation))
  {
    return Builder_->create<::mlir::arith::AndIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerOrOperation>(operation))
  {
    return Builder_->create<::mlir::arith::OrIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerXorOperation>(operation))
  {
    return Builder_->create<::mlir::arith::XOrIOp>(Builder_->getUnknownLoc(), inputs[0], inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerEqOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::eq,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerNeOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::ne,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerSgeOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::sge,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerSgtOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::sgt,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerSleOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::sle,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerSltOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::slt,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerUgeOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::uge,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerUgtOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::ugt,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerUleOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::ule,
        inputs[0],
        inputs[1]);
  }
  else if (rvsdg::is<jlm::llvm::IntegerUltOperation>(operation))
  {
    return Builder_->create<::mlir::arith::CmpIOp>(
        Builder_->getUnknownLoc(),
        ::mlir::arith::CmpIPredicate::ult,
        inputs[0],
        inputs[1]);
  }
  else
  {
    auto message =
        util::strfmt("Unimplemented integer binary operation: ", operation.debug_string());
    JLM_UNREACHABLE(message.c_str());
  }
}

static std::optional<::mlir::LLVM::ICmpPredicate>
GetIntegerComparePredicate(const jlm::llvm::IntegerBinaryOperation & operation)
{
  if (rvsdg::is<jlm::llvm::IntegerEqOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::eq;
  else if (rvsdg::is<jlm::llvm::IntegerNeOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::ne;
  else if (rvsdg::is<jlm::llvm::IntegerSgeOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::sge;
  else if (rvsdg::is<jlm::llvm::IntegerSgtOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::sgt;
  else if (rvsdg::is<jlm::llvm::IntegerSleOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::sle;
  else if (rvsdg::is<jlm::llvm::IntegerSltOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::slt;
  else if (rvsdg::is<jlm::llvm::IntegerUgeOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::uge;
  else if (rvsdg::is<jlm::llvm::IntegerUgtOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::ugt;
  else if (rvsdg::is<jlm::llvm::IntegerUleOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::ule;
  else if (rvsdg::is<jlm::llvm::IntegerUltOperation>(operation))
    return ::mlir::LLVM::ICmpPredicate::ult;
  else
    return std::nullopt;
}

::mlir::Operation *
JlmToMlirConverter::ConvertVectorBinaryNode(
    const llvm::VectorBinaryOperation & vectorBinaryOp,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  // The arith dialect rejects LLVM dialect vector types, so the lane-wise operations are emitted
  // with their LLVM dialect counterparts.
  const auto & binop = vectorBinaryOp.operation();

  if (const auto * integerBinop = dynamic_cast<const jlm::llvm::IntegerBinaryOperation *>(&binop))
  {
    if (const auto predicate = GetIntegerComparePredicate(*integerBinop))
    {
      return Builder_->create<::mlir::LLVM::ICmpOp>(
          Builder_->getUnknownLoc(),
          predicate.value(),
          inputs[0],
          inputs[1]);
    }
  }

  auto message = util::strfmt("Unimplemented vector binary operation: ", binop.debug_string());
  JLM_UNREACHABLE(message.c_str());
}

::mlir::Operation *
JlmToMlirConverter::ConvertVectorUnaryNode(
    const llvm::VectorUnaryOperation & vectorUnaryOp,
    ::llvm::SmallVector<::mlir::Value> inputs)
{
  // The arith dialect rejects LLVM dialect vector types, so the lane-wise conversions are emitted
  // with their LLVM dialect counterparts.
  const auto & unop = vectorUnaryOp.operation();

  if (dynamic_cast<const llvm::SExtOperation *>(&unop))
  {
    return Builder_->create<::mlir::LLVM::SExtOp>(
        Builder_->getUnknownLoc(),
        ConvertType(*vectorUnaryOp.result(0)),
        inputs[0]);
  }

  auto message = util::strfmt("Unimplemented vector unary operation: ", unop.debug_string());
  JLM_UNREACHABLE(message.c_str());
}

} // namespace jlm::mlir
