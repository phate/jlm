/*
 * Copyright 2023 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#ifndef JLM_MLIR_BACKEND_JLMTOMLIRCONVERTER_HPP
#define JLM_MLIR_BACKEND_JLMTOMLIRCONVERTER_HPP

// JLM
#include <jlm/llvm/ir/operators/delta.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/IntegerOperations.hpp>
#include <jlm/llvm/ir/operators/lambda.hpp>
#include <jlm/llvm/ir/operators/operators.hpp>
#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/rvsdg/bitstring/arithmetic.hpp>
#include <jlm/rvsdg/gamma.hpp>
#include <jlm/rvsdg/Phi.hpp>
#include <jlm/rvsdg/StructuralNode.hpp>
#include <jlm/rvsdg/theta.hpp>

// MLIR RVSDG dialects
#include <RVSDG/RVSDGDialect.h>
#include <RVSDG/RVSDGPasses.h>

// MLIR JLM dialects
#include <JLM/JLMDialect.h>
#include <JLM/JLMOps.h>

// MLIR generic dialects
#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/LLVMIR/LLVMDialect.h>

namespace jlm::mlir
{

class JlmToMlirConverter final
{
public:
  JlmToMlirConverter()
      : Context_(std::make_unique<::mlir::MLIRContext>())
  {
    Context_->getOrLoadDialect<::mlir::rvsdg::RVSDGDialect>();
    Context_->getOrLoadDialect<::mlir::jlm::JLMDialect>();
    Context_->getOrLoadDialect<::mlir::arith::ArithDialect>();
    Context_->getOrLoadDialect<::mlir::LLVM::LLVMDialect>();
    Builder_ = std::make_unique<::mlir::OpBuilder>(Context_.get());
  }

  JlmToMlirConverter(const JlmToMlirConverter &) = delete;

  JlmToMlirConverter(JlmToMlirConverter &&) = delete;

  JlmToMlirConverter &
  operator=(const JlmToMlirConverter &) = delete;

  JlmToMlirConverter &
  operator=(JlmToMlirConverter &&) = delete;

  /**
   * Prints MLIR RVSDG to a file.
   * \param omega The MLIR RVSDG Omega node to be printed.
   * \param filePath The path to the file to print the MLIR to.
   */
  static void
  Print(::mlir::rvsdg::OmegaNode & omega, const util::FilePath & filePath);

  /**
   * Converts an RVSDG module to MLIR RVSDG.
   * \param rvsdgModule The RVSDG module to be converted.
   * \return An MLIR RVSDG OmegaNode containing the whole graph of the rvsdgModule. It is
   * the responsibility of the caller to call ->destroy() on the returned omega, once it is no
   * longer needed.
   */
  ::mlir::rvsdg::OmegaNode
  ConvertModule(const llvm::LlvmRvsdgModule & rvsdgModule);

  /**
   * Converts all nodes in an RVSDG region. Conversion of structural nodes cause their regions to
   * also be converted.
   * \param region The RVSDG region to be converted
   * \param block The MLIR RVSDG block that corresponds to this RVSDG region, and to which
   *              converted nodes are insterted.
   * \param isRoot Whether the region is the root of the RVSDG.
   * \return A list of outputs of the converted region/block.
   */
  ::llvm::SmallVector<::mlir::Value>
  ConvertRegion(rvsdg::Region & region, ::mlir::Block & block, bool isRoot = false);

  /**
   * Retreive the previously converted MLIR values from the map of operations
   * \param node The RVSDG node to get the inputs for.
   * \param valueMap A map of RVSDG outputs to their corresponding MLIR values.
   * \return The vector of inputs to the node.
   */
  static ::llvm::SmallVector<::mlir::Value>
  GetConvertedInputs(
      const rvsdg::Node & node,
      const std::unordered_map<rvsdg::Output *, ::mlir::Value> & valueMap);

  /**
   * Converts an RVSDG node to an MLIR RVSDG operation.
   * \param node The RVSDG node to be converted
   * \param block The MLIR RVSDG block to insert the converted node.
   * \param inputs The inputs to the node.
   * \return The converted MLIR RVSDG operation.
   */
  ::mlir::Operation *
  ConvertNode(
      const rvsdg::Node & node,
      ::mlir::Block & block,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  /**
   * Converts a floating point binary operation to an MLIR operation.
   * \param op The jlm::llvm::FBinaryOperation to be converted
   * \param inputs The inputs to the jlm::llvm::FBinaryOperation.
   * \return The converted MLIR operation.
   */
  ::mlir::Operation *
  ConvertFpBinaryNode(
      const jlm::llvm::FBinaryOperation & op,
      ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts an FCmpOperation to an MLIR operation.
   * \param op The FCmpOperation to be converted.
   * \param inputs The inputs to the FCmpOperation.
   * \return The converted MLIR operation.
   */
  ::mlir::Operation *
  ConvertFpCompareNode(
      const jlm::llvm::FCmpOperation & op,
      ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts an RVSDG binary_op to an MLIR RVSDG operation.
   * \param bitOp The RVSDG BitBinaryOperation to be converted
   * \param inputs The inputs to the BitBinaryOperation.
   * \return The converted MLIR RVSDG operation.
   */
  ::mlir::Operation *
  ConvertBitBinaryNode(
      const rvsdg::SimpleOperation & bitOp,
      ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts an integer binary operation to an MLIR operation.
   * \param operation The integer binary operation to be converted
   * \param inputs The inputs to the operation
   * \return The converted MLIR operation
   */
  ::mlir::Operation *
  ConvertIntegerBinaryOperation(
      const jlm::llvm::IntegerBinaryOperation & operation,
      ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts an RVSDG BitCompareOperation to an MLIR RVSDG operation.
   * \param bitOp The RVSDG BitCompareOperation to be converted
   * \param inputs The inputs to the BitCompareOperation.
   * \return The converted MLIR RVSDG operation.
   */
  ::mlir::Operation *
  BitCompareNode(const rvsdg::SimpleOperation & bitOp, ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts an RVSDG BitCompareOperation to an MLIR RVSDG operation.
   * \param pointerCompareOp The RVSDG BitCompareOperation to be converted
   * \param inputs The inputs to the BitCompareOperation.
   * \return The converted MLIR RVSDG operation.
   */
  ::mlir::Operation *
  ConvertPointerCompareNode(
      const llvm::PtrCmpOperation & pointerCompareOp,
      ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts a lane-wise vector binary operation to an MLIR operation.
   * \param vectorBinaryOp The RVSDG VectorBinaryOperation to be converted
   * \param inputs The inputs to the operation
   * \return The converted MLIR operation
   */
  ::mlir::Operation *
  ConvertVectorBinaryNode(
      const llvm::VectorBinaryOperation & vectorBinaryOp,
      ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts a lane-wise vector unary operation to an MLIR operation.
   * \param vectorUnaryOp The RVSDG VectorUnaryOperation to be converted
   * \param inputs The inputs to the operation
   * \return The converted MLIR operation
   */
  ::mlir::Operation *
  ConvertVectorUnaryNode(
      const llvm::VectorUnaryOperation & vectorUnaryOp,
      ::llvm::SmallVector<::mlir::Value> inputs);

  /**
   * Converts an RVSDG SimpleNode to an MLIR RVSDG operation.
   * \param node The RVSDG node to be converted
   * \param block The MLIR RVSDG block to insert the converted node.
   * \param inputs The inputs to the SimpleNode.
   * \return The converted MLIR RVSDG operation.
   */
  ::mlir::Operation *
  ConvertSimpleNode(
      const rvsdg::SimpleNode & node,
      ::mlir::Block & block,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  /**
   * Converts an RVSDG lambda node to an MLIR RVSDG LambdaNode.
   * \param node The RVSDG lambda node to be converted
   * \param block The MLIR RVSDG block to insert the lambda node.
   * \param inputs The inputs to the lambda::node.
   * \return The converted MLIR RVSDG LambdaNode.
   */
  ::mlir::Operation *
  ConvertLambda(
      const rvsdg::LambdaNode & node,
      ::mlir::Block & block,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  /**
   * Converts the types of a structural node's outputs to MLIR types.
   * \param node The RVSDG structural node whose output types are converted.
   * \result The MLIR types of the node's outputs.
   */
  ::llvm::SmallVector<::mlir::Type>
  ConvertOutputTypes(const rvsdg::StructuralNode & node);

  /**
   * Converts an RVSDG gamma node to an MLIR RVSDG GammaNode.
   * \param gammaNode The RVSDG gamma node to be converted
   * \param block The MLIR RVSDG block to insert the gamma node.
   * \param inputs The inputs to the gamma node.
   * \return The converted MLIR RVSDG GammaNode.
   */
  ::mlir::Operation *
  ConvertGamma(
      const rvsdg::GammaNode & gammaNode,
      ::mlir::Block & block,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  ::mlir::Operation *
  ConvertTheta(
      const rvsdg::ThetaNode & thetaNode,
      ::mlir::Block & block,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  /**
   * Converts an RVSDG delta node to an MLIR RVSDG DeltaNode.
   * \param node The RVSDG delta node to be converted
   * \param block The MLIR RVSDG block to insert the delta node.
   * \param inputs The inputs to the DeltaNode.
   * \return The converted MLIR RVSDG DeltaNode.
   */
  ::mlir::Operation *
  ConvertDelta(
      const rvsdg::DeltaNode & node,
      ::mlir::Block & block,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  /**
   * Converts an RVSDG phi node to an MLIR RVSDG PhiNode.
   * \param phiNode The RVSDG phi node to be converted.
   * \param block The MLIR RVSDG block to insert the phi node.
   * \param inputs The context variables of the phi node.
   * \return The converted MLIR RVSDG PhiNode.
   */
  ::mlir::Operation *
  ConvertPhi(
      const rvsdg::PhiNode & phiNode,
      ::mlir::Block & block,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  /**
   * Converts an RVSDG GetElementPtrOperation to an MLIR LLVM::GEPOp, folding struct indices into
   * the rawConstantIndices attribute.
   * \param operation The RVSDG GetElementPtrOperation to be converted.
   * \param node The simple node holding the operation, used to trace constant struct indices.
   * \param inputs The converted operands: the base pointer followed by the index values.
   * \result The converted MLIR LLVM::GEPOp.
   */
  ::mlir::Operation *
  ConvertGetElementPtr(
      const llvm::GetElementPtrOperation & operation,
      const rvsdg::SimpleNode & node,
      const ::llvm::SmallVector<::mlir::Value> & inputs);

  /**
   * Converts an RVSDG floating point size to an MLIR floating point type.
   * \param size The jlm::llvm::fpsize to be converted.
   * \result The corresponding mlir::FloatType.
   */
  ::mlir::FloatType
  ConvertFPType(const llvm::fpsize size);

  /**
   * Converts an JLM function type to an MLIR LLVM function type.
   * \param functionType The JLM function type to be converted.
   * \result The corresponding MLIR LLVM function type.
   */
  ::mlir::FunctionType
  ConvertFunctionType(const jlm::rvsdg::FunctionType & functionType);

  /**
   * Converts an RVSDG type to an MLIR RVSDG type.
   * \param type The RVSDG type to be converted.
   * \result The corresponding MLIR RVSDG type.
   */
  ::mlir::Type
  ConvertType(const rvsdg::Type & type);

  /**
   * Generate a vector with memory state types.
   * \param nresults The number of memory state types to generate.
   * \result The vector with memory state types.
   */
  ::llvm::SmallVector<::mlir::Type>
  GetMemStateRange(size_t nresults);

  std::unique_ptr<::mlir::OpBuilder> Builder_;
  std::unique_ptr<::mlir::MLIRContext> Context_;
};

} // namespace jlm::mlir

#endif // JLM_MLIR_BACKEND_JLMTOMLIRCONVERTER_HPP
