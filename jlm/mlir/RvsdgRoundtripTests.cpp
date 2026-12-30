/*
 * Copyright 2026 Magnus Sjalander <work@sjalander.com>
 * See COPYING for terms of redistribution.
 */

#include <filesystem>
#include <gtest/gtest.h>
#include <queue>

#include <jlm/llvm/ir/attribute.hpp>
#include <jlm/llvm/ir/operators/alloca.hpp>
#include <jlm/llvm/ir/operators/call.hpp>
#include <jlm/llvm/ir/operators/GetElementPtr.hpp>
#include <jlm/llvm/ir/operators/StdLibIntrinsicOperations.hpp>
#include <jlm/llvm/opt/CommonNodeElimination.hpp>
#include <jlm/llvm/TestRvsdgs.hpp>
#include <jlm/mlir/backend/JlmToMlirConverter.hpp>
#include <jlm/mlir/frontend/MlirToJlmConverter.hpp>
#include <jlm/mlir/TestRvsdgs.hpp>
#include <jlm/util/file.hpp>
#include <jlm/util/strfmt.hpp>

#include <mlir/IR/BuiltinAttributes.h>
#include <mlir/IR/BuiltinTypes.h>

namespace
{

using namespace jlm::llvm;
using namespace jlm::rvsdg;
using namespace jlm::util;

void
CompareNodes(const Node & node1, const Node & node2);

void
CompareRegions(const Region & region1, const Region & region2);

/**
 * \brief Compares two RVSDG types for structural equality.
 */
static void
CompareTypes(const Type & type1, const Type & type2)
{
  // If types are equal, return immediately.
  if (type1 == type2)
    return;

  if (auto * structType1 = dynamic_cast<const StructType *>(&type1))
  {
    auto * structType2 = assertedCast<const StructType>(&type2);

    ASSERT_EQ(structType1->numElements(), structType2->numElements())
        << "CompareTypes: StructType element count mismatch: '" << type1.debug_string() << "' vs '"
        << type2.debug_string() << "'";
    for (size_t i = 0; i < structType1->numElements(); ++i)
    {
      CompareTypes(*structType1->getElementType(i), *structType2->getElementType(i));
    }
    ASSERT_EQ(structType1->IsPacked(), structType2->IsPacked())
        << "CompareTypes: StructType packed mismatch: '" << type1.debug_string() << "' vs '"
        << type2.debug_string() << "'";
    return;
  }

  if (auto * arrayType1 = dynamic_cast<const ArrayType *>(&type1))
  {
    auto * arrayType2 = assertedCast<const ArrayType>(&type2);
    CompareTypes(arrayType1->element_type(), arrayType2->element_type());
    ASSERT_EQ(arrayType1->nelements(), arrayType2->nelements())
        << "CompareTypes: ArrayType element count mismatch: '" << type1.debug_string() << "' vs '"
        << type2.debug_string() << "'";
    return;
  }

  if (auto * fnType1 = dynamic_cast<const FunctionType *>(&type1))
  {
    auto * fnType2 = assertedCast<const FunctionType>(&type2);
    ASSERT_EQ(fnType1->NumArguments(), fnType2->NumArguments())
        << "CompareTypes: FunctionType argument count mismatch: '" << type1.debug_string()
        << "' vs '" << type2.debug_string() << "'";
    ASSERT_EQ(fnType1->NumResults(), fnType2->NumResults())
        << "CompareTypes: FunctionType result count mismatch: '" << type1.debug_string() << "' vs '"
        << type2.debug_string() << "'";
    for (size_t i = 0; i < fnType1->NumArguments(); ++i)
    {
      CompareTypes(fnType1->ArgumentType(i), fnType2->ArgumentType(i));
    }
    for (size_t i = 0; i < fnType1->NumResults(); ++i)
    {
      CompareTypes(fnType1->ResultType(i), fnType2->ResultType(i));
    }
    return;
  }

  // Fallback to regular equality for any remaining types
  ASSERT_EQ(type1, type2) << "CompareTypes: Type mismatch - expected '" << type1.debug_string()
                          << "' but got '" << type2.debug_string() << "'";
}

/**
 * \brief Compares two operations for structural equality.
 *
 * Handles operations whose operator== relies on pointer identity by performing
 * field-by-field comparison, enabling correct equivalence checks across independently
 * constructed RVSDG graphs (e.g., before and after an MLIR roundtrip).
 */
static void
CompareOperations(const Operation & op1, const Operation & op2)
{
  if (op1 == op2)
    return;

  // Handle operations whose operator== relies on pointer identity,
  // which would incorrectly report them as unequal.

  if (auto * alloca1 = dynamic_cast<const AllocaOperation *>(&op1))
  {
    auto * alloca2 = assertedCast<const AllocaOperation>(&op2);
    CompareTypes(*alloca1->allocatedType(), *alloca2->allocatedType());
    ASSERT_EQ(alloca1->alignment(), alloca2->alignment())
        << "CompareOperations: Alloca alignment mismatch: '" << op1.debug_string() << "' vs '"
        << op2.debug_string() << "'";
    return;
  }

  if (auto * malloc1 = dynamic_cast<const MallocOperation *>(&op1))
  {
    auto * malloc2 = assertedCast<const MallocOperation>(&op2);
    CompareTypes(malloc1->getSizeType(), malloc2->getSizeType());
    return;
  }

  if (auto * free1 = dynamic_cast<const FreeOperation *>(&op1))
  {
    auto * free2 = assertedCast<const FreeOperation>(&op2);
    ASSERT_EQ(free1->narguments(), free2->narguments())
        << "CompareOperations: Free argument count mismatch: '" << op1.debug_string() << "' vs '"
        << op2.debug_string() << "'";
    return;
  }

  if (auto * constDataArr1 = dynamic_cast<const ConstantDataArrayOperation *>(&op1))
  {
    auto * constDataArr2 = assertedCast<const ConstantDataArrayOperation>(&op2);
    CompareTypes(*constDataArr1->result(0), *constDataArr2->result(0));
    return;
  }

  if (auto * constDataVec1 = dynamic_cast<const ConstantDataVectorOperation *>(&op1))
  {
    auto * constDataVec2 = assertedCast<const ConstantDataVectorOperation>(&op2);
    CompareTypes(*constDataVec1->result(0), *constDataVec2->result(0));
    return;
  }

  if (auto * constArr1 = dynamic_cast<const ConstantArrayOperation *>(&op1))
  {
    auto * constArr2 = assertedCast<const ConstantArrayOperation>(&op2);
    CompareTypes(*constArr1->result(0), *constArr2->result(0));
    return;
  }

  if (auto * constAggZero1 = dynamic_cast<const ConstantAggregateZeroOperation *>(&op1))
  {
    auto * constAggZero2 = assertedCast<const ConstantAggregateZeroOperation>(&op2);
    CompareTypes(*constAggZero1->result(0), *constAggZero2->result(0));
    return;
  }

  if (auto * constStruct1 = dynamic_cast<const ConstantStructOperation *>(&op1))
  {
    auto * constStruct2 = assertedCast<const ConstantStructOperation>(&op2);
    CompareTypes(*constStruct1->result(0), *constStruct2->result(0));
    return;
  }

  if (auto * call1 = dynamic_cast<const CallOperation *>(&op1))
  {
    auto * call2 = assertedCast<const CallOperation>(&op2);
    CompareTypes(*call1->GetFunctionType(), *call2->GetFunctionType());
    ASSERT_TRUE(call1->getCallingConvention() == call2->getCallingConvention());
    ASSERT_TRUE(call1->getAttributes() == call2->getAttributes());
    return;
  }

  if (auto * extractElement1 = dynamic_cast<const ExtractElementOperation *>(&op1))
  {
    auto * extractElement2 = assertedCast<const ExtractElementOperation>(&op2);
    CompareTypes(*extractElement1->argument(0), *extractElement2->argument(0));
    CompareTypes(*extractElement1->argument(1), *extractElement2->argument(1));
    return;
  }

  if (auto * bitCast1 = dynamic_cast<const BitCastOperation *>(&op1))
  {
    auto * bitCast2 = assertedCast<const BitCastOperation>(&op2);
    CompareTypes(*bitCast1->argument(0), *bitCast2->argument(0));
    CompareTypes(*bitCast1->result(0), *bitCast2->result(0));
    return;
  }

  if (auto * memcpy1 = dynamic_cast<const jlm::llvm::MemCpyNonVolatileOperation *>(&op1))
  {
    auto * memcpy2 = assertedCast<const jlm::llvm::MemCpyNonVolatileOperation>(&op2);
    CompareTypes(memcpy1->LengthType(), memcpy2->LengthType());
    ASSERT_EQ(memcpy1->NumMemoryStates(), memcpy2->NumMemoryStates())
        << "CompareOperations: MemCpyNonVolatile memory state count mismatch: '"
        << op1.debug_string() << "' vs '" << op2.debug_string() << "'";
    return;
  }

  if (auto * vmemcpy1 = dynamic_cast<const jlm::llvm::MemCpyVolatileOperation *>(&op1))
  {
    auto * vmemcpy2 = assertedCast<const jlm::llvm::MemCpyVolatileOperation>(&op2);
    CompareTypes(vmemcpy1->LengthType(), vmemcpy2->LengthType());
    ASSERT_EQ(vmemcpy1->NumMemoryStates(), vmemcpy2->NumMemoryStates())
        << "CompareOperations: MemCpyVolatile memory state count mismatch: '" << op1.debug_string()
        << "' vs '" << op2.debug_string() << "'";
    return;
  }

  FAIL() << "CompareOperations: Unknown operation comparison: " << op1.debug_string() << " vs "
         << op2.debug_string();
}

/**
 * \brief Compares two ThetaNode loop variables for structural equality.
 *
 * Verifies the LoopVar struct integrity: non-null input/pre/post/output pointers,
 * matching types, and structurally identical origin chains for post.
 */
static void
CompareThetaLoopVars(const ThetaNode::LoopVar & lv1, const ThetaNode::LoopVar & lv2)
{
  // Verify input types match
  CompareTypes(*lv1.input->Type(), *lv2.input->Type());

  // Verify pre (loop variable value before iteration) types match
  ASSERT_NE(lv1.pre, nullptr) << "CompareThetaLoopVars: Theta LoopVar.pre is null in graph 1";
  ASSERT_NE(lv2.pre, nullptr) << "CompareThetaLoopVars: Theta LoopVar.pre is null in graph 2";
  CompareTypes(*lv1.pre->Type(), *lv2.pre->Type());

  // Verify post (loop variable value after iteration) types match
  ASSERT_NE(lv1.post, nullptr) << "CompareThetaLoopVars: Theta LoopVar.post is null in graph 1";
  ASSERT_NE(lv2.post, nullptr) << "CompareThetaLoopVars: Theta LoopVar.post is null in graph 2";
  CompareTypes(*lv1.post->Type(), *lv2.post->Type());

  // Verify output (final value at loop exit) types match
  ASSERT_NE(lv1.output, nullptr) << "CompareThetaLoopVars: Theta LoopVar.output is null in graph 1";
  ASSERT_NE(lv2.output, nullptr) << "CompareThetaLoopVars: Theta LoopVar.output is null in graph 2";
  CompareTypes(*lv1.output->Type(), *lv2.output->Type());
}

/**
 * \brief Compares two GammaNode exit variables for structural equality.
 *
 * Verifies that branchResult vectors have matching sizes and types,
 * and that the output pointer is non-null with a matching type.
 */
static void
CompareGammaExitVars(const GammaNode::ExitVar & ev1, const GammaNode::ExitVar & ev2)
{
  ASSERT_EQ(ev1.branchResult.size(), ev2.branchResult.size())
      << "CompareGammaExitVars: Gamma ExitVar branchResult count mismatch";

  for (size_t i = 0; i < ev1.branchResult.size(); ++i)
  {
    CompareTypes(*ev1.branchResult[i]->Type(), *ev2.branchResult[i]->Type());
  }

  // Verify output linkage integrity
  ASSERT_NE(ev1.output, nullptr) << "CompareGammaExitVars: Gamma ExitVar.output is null in graph 1";
  ASSERT_NE(ev2.output, nullptr) << "CompareGammaExitVars: Gamma ExitVar.output is null in graph 2";
  CompareTypes(*ev1.output->Type(), *ev2.output->Type());
}

/**
 * \brief Compares two PhiNode fixpoint variables for structural equality.
 *
 * Verifies FixVar struct integrity: recref (recursive reference), result (definition input),
 * and output (external reference) pointers are non-null with matching types.
 */
static void
ComparePhiFixVars(const PhiNode::FixVar & fv1, const PhiNode::FixVar & fv2)
{
  // Verify recref (recursive reference to self/other fixpoint) types match
  ASSERT_NE(fv1.recref, nullptr) << "ComparePhiFixVars: Phi FixVar.recref is null in graph 1";
  ASSERT_NE(fv2.recref, nullptr) << "ComparePhiFixVars: Phi FixVar.recref is null in graph 2";
  // Recreftype comparison: the recref is a region argument of the phi subregion.
  // It doesn't have an origin() because it IS the value source for recursive calls.
  CompareTypes(*fv1.recref->Type(), *fv2.recref->Type());

  // Verify result (definition from phi region) types match
  ASSERT_NE(fv1.result, nullptr) << "ComparePhiFixVars: Phi FixVar.result is null in graph 1";
  ASSERT_NE(fv2.result, nullptr) << "ComparePhiFixVars: Phi FixVar.result is null in graph 2";
  CompareTypes(*fv1.result->Type(), *fv2.result->Type());

  // Verify output (external reference to fixpoint value) types match
  ASSERT_NE(fv1.output, nullptr) << "ComparePhiFixVars: Phi FixVar.output is null in graph 1";
  ASSERT_NE(fv2.output, nullptr) << "ComparePhiFixVars: Phi FixVar.output is null in graph 2";
  CompareTypes(*fv1.output->Type(), *fv2.output->Type());
}

/**
 * \brief Compares two RVSDG nodes for structural equality, including their subregions.
 */
void
CompareNodes(const Node & node1, const Node & node2)
{
  if (auto * snode1 = dynamic_cast<const StructuralNode *>(&node1))
  {
    auto * snode2 = assertedCast<const StructuralNode>(&node2);

    CompareOperations(snode1->GetOperation(), snode2->GetOperation());
    ASSERT_EQ(snode1->nsubregions(), snode2->nsubregions())
        << "CompareNodes: StructuralNode subregion count mismatch";

    for (size_t r = 0; r < snode1->nsubregions(); ++r)
    {
      CompareRegions(*snode1->subregion(r), *snode2->subregion(r));
    }

    ASSERT_EQ(snode1->ninputs(), snode2->ninputs())
        << "CompareNodes: Structural node input count mismatch";
    for (size_t i = 0; i < snode1->ninputs(); ++i)
    {
      CompareTypes(*snode1->input(i)->Type(), *snode2->input(i)->Type());
    }

    ASSERT_EQ(snode1->noutputs(), snode2->noutputs())
        << "CompareNodes: Structural node output count mismatch";
    for (size_t i = 0; i < snode1->noutputs(); ++i)
    {
      CompareTypes(*snode1->output(i)->Type(), *snode2->output(i)->Type());
    }

    // Theta-specific: verify loop variable count and compare each var
    if (auto * theta1 = dynamic_cast<const ThetaNode *>(&node1))
    {
      auto * theta2 = assertedCast<const ThetaNode>(&node2);

      auto lvList1 = theta1->GetLoopVars();
      auto lvList2 = theta2->GetLoopVars();

      ASSERT_EQ(
          std::distance(lvList1.begin(), lvList1.end()),
          std::distance(lvList2.begin(), lvList2.end()))
          << "CompareNodes: Theta node loop variable count mismatch";

      auto it1 = lvList1.begin(), it2 = lvList2.begin();
      while (it1 != lvList1.end() && it2 != lvList2.end())
      {
        CompareThetaLoopVars(*it1, *it2);
        ++it1;
        ++it2;
      }
    }

    // Gamma-specific: verify exit variable count and compare each var
    if (auto * gamma1 = dynamic_cast<const GammaNode *>(&node1))
    {
      auto * gamma2 = assertedCast<const GammaNode>(&node2);

      auto evList1 = gamma1->GetExitVars();
      auto evList2 = gamma2->GetExitVars();

      ASSERT_EQ(
          std::distance(evList1.begin(), evList1.end()),
          std::distance(evList2.begin(), evList2.end()))
          << "CompareNodes: Gamma node exit variable count mismatch";

      auto it1 = evList1.begin(), it2 = evList2.begin();
      while (it1 != evList1.end() && it2 != evList2.end())
      {
        CompareGammaExitVars(*it1, *it2);
        ++it1;
        ++it2;
      }
    }

    // PhiNode-specific: verify fixpoint variable count and compare each var
    if (auto * phi1 = dynamic_cast<const PhiNode *>(&node1))
    {
      auto * phi2 = assertedCast<const PhiNode>(&node2);

      auto fvList1 = phi1->GetFixVars();
      auto fvList2 = phi2->GetFixVars();

      ASSERT_EQ(
          std::distance(fvList1.begin(), fvList1.end()),
          std::distance(fvList2.begin(), fvList2.end()))
          << "CompareNodes: Phi node fixpoint variable count mismatch";

      auto it1 = fvList1.begin(), it2 = fvList2.begin();
      while (it1 != fvList1.end() && it2 != fvList2.end())
      {
        ComparePhiFixVars(*it1, *it2);
        ++it1;
        ++it2;
      }
    }
    return;
  }

  if (auto * simp1 = dynamic_cast<const SimpleNode *>(&node1))
  {
    auto * simp2 = assertedCast<const SimpleNode>(&node2);

    CompareOperations(simp1->GetOperation(), simp2->GetOperation());

    ASSERT_EQ(simp1->ninputs(), simp2->ninputs())
        << "CompareNodes: Simple node input count mismatch";
    for (size_t i = 0; i < simp1->ninputs(); ++i)
    {
      CompareTypes(*simp1->input(i)->Type(), *simp2->input(i)->Type());
    }

    ASSERT_EQ(simp1->noutputs(), simp2->noutputs())
        << "CompareNodes: Simple node output count mismatch";
    for (size_t i = 0; i < simp1->noutputs(); ++i)
    {
      CompareTypes(*simp1->output(i)->Type(), *simp2->output(i)->Type());
    }
    return;
  }
  ADD_FAILURE() << "CompareNodes: Could not identify node type";
}

/**
 * \brief Iterate over two equal-length context-variable lists and collect origin node pairs.
 */
template<typename CvList1, typename CvList2>
static void
CollectOriginsFromCvPairs(
    const CvList1 & cvList1,
    const CvList2 & cvList2,
    std::vector<std::pair<const Node *, const Node *>> & origins)
{
  auto it1 = cvList1.begin(), it2 = cvList2.begin();
  while (it1 != cvList1.end() && it2 != cvList2.end())
  {
    if (auto * origin1 = TryGetOwnerNode<Node>(*it1->input->origin()))
    {
      auto * origin2 = TryGetOwnerNode<Node>(*it2->input->origin());
      if (origin2)
        origins.push_back({ origin1, origin2 });
    }
    ++it1;
    ++it2;
  }

  EXPECT_EQ(
      std::distance(cvList1.begin(), cvList1.end()),
      std::distance(cvList2.begin(), cvList2.end()))
      << "CollectOriginsFromCvPairs: ContextVar count mismatch";
}

/**
 * \brief Collect context variable origin node pairs from a structural node.
 *
 * For LambdaNode, DeltaNode, and PhiNode, extracts the owner nodes of all
 * context variable inputs (via Input::origin()). This enables BFS traversal
 * to reach subregions linked through context variables rather than
 * direct input→origin edges.
 */
static std::vector<std::pair<const Node *, const Node *>>
CollectContextVarOrigins(const Node & node1, const Node & node2)
{
  std::vector<std::pair<const Node *, const Node *>> origins;

  if (auto * lambda1 = dynamic_cast<const LambdaNode *>(&node1))
  {
    auto * lambda2 = assertedCast<const LambdaNode>(&node2);
    CollectOriginsFromCvPairs(lambda1->GetContextVars(), lambda2->GetContextVars(), origins);
  }
  else if (auto * delta1 = dynamic_cast<const DeltaNode *>(&node1))
  {
    auto * delta2 = assertedCast<const DeltaNode>(&node2);
    CollectOriginsFromCvPairs(delta1->GetContextVars(), delta2->GetContextVars(), origins);
  }
  else if (auto * phi1 = dynamic_cast<const PhiNode *>(&node1))
  {
    auto * phi2 = assertedCast<const PhiNode>(&node2);
    CollectOriginsFromCvPairs(phi1->GetContextVars(), phi2->GetContextVars(), origins);
  }

  return origins;
}

/**
 * \brief Check for context variables and traverse their origin nodes into the BFS queue.
 *
 * Delegates to CollectContextVarOrigins to find origin pairs, then adds any unvisited
 * ones to the BFS queue and recursively expands from them (for nested context variable
 * chains). Compares each origin pair via CompareNodes.
 */
static void
CheckForContextVariables(
    const Node & node1,
    const Node & node2,
    std::unordered_set<const Node *> & visited,
    std::queue<std::pair<const Node *, const Node *>> & nodeQueue)
{
  // Context variable origins (LambdaNode, DeltaNode, PhiNode)
  auto cvOrigins = CollectContextVarOrigins(node1, node2);

  for (auto [origin1, origin2] : cvOrigins)
  {
    if (!visited.count(origin1))
    {
      visited.insert(origin1);
      CompareNodes(*origin1, *origin2);
      nodeQueue.push({ origin1, origin2 });

      // Recursively expand from this origin's context variables too.
      // This handles cases like: Lambda A has context var from Lambda B,
      // which itself has context vars we need to visit.
      CheckForContextVariables(*origin1, *origin2, visited, nodeQueue);
    }
  }
}

/**
 * \brief Compares two region arguments, including the fields of graph imports.
 */
static void
CompareRegionArguments(const RegionArgument & arg1, const RegionArgument & arg2)
{
  CompareTypes(*arg1.Type(), *arg2.Type());

  if (auto * functionImport1 = dynamic_cast<const LlvmFunctionImport *>(&arg1))
  {
    auto * functionImport2 = assertedCast<const LlvmFunctionImport>(&arg2);
    ASSERT_EQ(functionImport1->Name(), functionImport2->Name());
    ASSERT_TRUE(functionImport1->linkage() == functionImport2->linkage());
    ASSERT_TRUE(functionImport1->getCallingConvention() == functionImport2->getCallingConvention())
        << "CompareRegionArguments: Calling convention mismatch for '" << functionImport1->Name()
        << "'";
    ASSERT_TRUE(functionImport1->getAttributeList() == functionImport2->getAttributeList())
        << "CompareRegionArguments: Attribute mismatch for '" << functionImport1->Name() << "'";
    return;
  }

  if (auto * globalImport1 = dynamic_cast<const LlvmGlobalVariableImport *>(&arg1))
  {
    auto * globalImport2 = assertedCast<const LlvmGlobalVariableImport>(&arg2);
    ASSERT_EQ(globalImport1->Name(), globalImport2->Name());
    ASSERT_TRUE(globalImport1->linkage() == globalImport2->linkage());
    CompareTypes(*globalImport1->getValueType(), *globalImport2->getValueType());
  }
}

/**
 * \brief Compares two RVSDG regions for structural equality using BFS traversal.
 *
 * Verifies argument/result counts and types, total node count, then traverses
 * from region results via input→origin edges and context variable inputs to verify
 * that every corresponding node pair is structurally identical.
 */
void
CompareRegions(const Region & region1, const Region & region2)
{
  ASSERT_EQ(region1.narguments(), region2.narguments())
      << "CompareRegions: Region number of arguments mismatch";
  for (size_t i = 0; i < region1.narguments(); ++i)
  {
    auto * arg1 = region1.argument(i);
    auto * arg2 = region2.argument(i);
    CompareTypes(*arg1->Type(), *arg2->Type());
  }

  ASSERT_EQ(region1.nresults(), region2.nresults())
      << "CompareRegions: Region number of results mismatch";
  for (size_t i = 0; i < region1.nresults(); ++i)
  {
    CompareTypes(*region1.result(i)->Type(), *region2.result(i)->Type());
  }

  ASSERT_EQ(region1.numNodes(), region2.numNodes()) << "CompareRegions: Number of nodes mismatch.";

  std::unordered_set<const Node *> visited;
  std::queue<std::pair<const Node *, const Node *>> nodeQueue;

  // Seed from each region result and find the node that produces it
  for (size_t i = 0; i < region1.nresults(); ++i)
  {
    auto * origin1 = region1.result(i)->origin();
    auto * origin2 = region2.result(i)->origin();

    ASSERT_TRUE(origin1 && origin2) << "CompareRegions: Result origin is null at index " << i;

    CompareTypes(*origin1->Type(), *origin2->Type());

    if (auto * node1 = TryGetOwnerNode<Node>(*origin1))
    {
      auto * node2 = TryGetOwnerNode<Node>(*origin2);
      ASSERT_NE(node2, nullptr) << "CompareRegions: Origin1 is a node but Origin2 is not";
      // Seed BFS from this node pair. The node itself is part of the region, so it has to be
      // compared here: the BFS below only reaches the nodes that produce this node's inputs.
      if (!visited.count(node1))
      {
        visited.insert(node1);
        nodeQueue.push({ node1, node2 });
        CompareNodes(*node1, *node2);
        CheckForContextVariables(*node1, *node2, visited, nodeQueue);
      }
    }
    else if (auto * arg1 = dynamic_cast<RegionArgument *>(origin1))
    {
      auto * arg2 = assertedCast<RegionArgument>(origin2);
      CompareRegionArguments(*arg1, *arg2);
    }
    else
    {
      JLM_UNREACHABLE("This should not happen");
    }
  }

  // BFS traversal - follow inputs backwards through the graph
  while (!nodeQueue.empty())
  {
    auto * node1 = nodeQueue.front().first;
    auto * node2 = nodeQueue.front().second;
    nodeQueue.pop();

    for (size_t j = 0; j < node1->ninputs(); ++j)
    {
      auto * origin1 = node1->input(j)->origin();
      auto * origin2 = node2->input(j)->origin();

      ASSERT_TRUE(origin1 && origin2) << "CompareRegions: Input origin is null at index " << j;

      if (auto * next1 = TryGetOwnerNode<Node>(*origin1))
      {
        auto * next2 = TryGetOwnerNode<Node>(*origin2);
        ASSERT_NE(next2, nullptr) << "CompareRegions: Input j Origin1 is a node but Origin2 is not";

        if (!visited.count(next1))
        {
          visited.insert(next1);
          nodeQueue.push({ next1, next2 });
          CompareNodes(*next1, *next2);
          CheckForContextVariables(*next1, *next2, visited, nodeQueue);
        }
      }
      else if (auto * arg1 = dynamic_cast<RegionArgument *>(origin1))
      {
        auto * arg2 = assertedCast<RegionArgument>(origin2);
        CompareRegionArguments(*arg1, *arg2);
      }
      else
      {
        JLM_UNREACHABLE("This should not happen");
      }
    }
  }
}

/**
 * \brief Compares two LlvmRvsdgModule instances to verify they are structurally identical.
 *
 * Verifies full structural equality of all regions, and that graph export names match.
 */
void
CompareModules(const LlvmRvsdgModule & module1, const LlvmRvsdgModule & module2)
{
  CompareRegions(module1.Rvsdg().GetRootRegion(), module2.Rvsdg().GetRootRegion());

  // Compare root region exports
  auto & rootRegion = module1.Rvsdg().GetRootRegion();
  auto & rootRegion2 = module2.Rvsdg().GetRootRegion();
  for (size_t i = 0; i < rootRegion.nresults(); ++i)
  {
    auto * exp1 = assertedCast<const GraphExport>(rootRegion.result(i));
    auto * exp2 = assertedCast<const GraphExport>(rootRegion2.result(i));

    ASSERT_STREQ(exp1->Name().c_str(), exp2->Name().c_str())
        << "CompareModules: Export name mismatch at index " << i;
  }
}

/**
 * \brief Converts an RVSDG graph to MLIR and back, then compares for structural equality.
 *
 * Uses JlmToMlirConverter to emit the RVSDG as an MLIR operation, wraps it in a Block, then uses
 * MlirToJlmConverter to reconstruct an LlvmRvsdgModule. Compares the original and roundtripped
 * modules via CompareModules (node count, types, graph structure).
 *
 * MLIR keeps the constant index of a \ref GetElementPtrOperation in the rawConstantIndices
 * attribute of \c LLVM::GEPOp, which has no RVSDG counterpart, so the frontend materializes a
 * node for each. Where the conversion already brought across a node for that value, the result
 * is a duplicate. It survives pruning because it is live: the GEP reads it, which is exactly
 * what makes it redundant rather than dead. \ref CommonNodeElimination recognizes the two as
 * congruent and merges them.
 *
 * Only the converted graph is normalized, since that is where the duplicates appear; normalizing
 * the original would change the input to the conversion, which is what is under test. This is
 * requested only by the graphs that need it, because common node elimination also merges anything
 * else it proves congruent and so could hide an invention the comparison would otherwise catch.
 *
 * \param originalModule The RVSDG module to convert and compare.
 * \param normalizeConstants Whether to merge duplicate constant nodes on the converted graph.
 */
void
TestRvsdgRoundtrip(LlvmRvsdgModule & originalModule, bool normalizeConstants = false)
{
  using namespace jlm::mlir;

  JlmToMlirConverter mlirgen;
  auto omega = mlirgen.ConvertModule(originalModule);

  std::unique_ptr<mlir::Block> rootBlock = std::make_unique<mlir::Block>();
  rootBlock->push_back(omega);

  auto roundTripModule = MlirToJlmConverter::CreateAndConvert(rootBlock);

  ASSERT_NE(roundTripModule, nullptr)
      << "TestRvsdgRoundtrip: MLIR-to-JLM conversion produced no module";

  if (normalizeConstants)
  {
    jlm::util::StatisticsCollector statisticsCollector;
    jlm::llvm::CommonNodeElimination().Run(*roundTripModule, statisticsCollector);
  }

  CompareModules(originalModule, *roundTripModule);
}

} // namespace

// ============================================================================
// Roundtrip tests from RVSDG graphs defined in jlm/llvm/TestRvsdgs.cpp
// ============================================================================

#define ROUNDTRIP_TEST(Name, Fixture)  \
  TEST(RvsdgRoundtripTests, Name)      \
  {                                    \
    Fixture test;                      \
    TestRvsdgRoundtrip(test.module()); \
  }

// Roundtrip tests where common-node elimination is needed to compare equivalent graphs. Normalize
// both graphs because conversion can reconstruct equivalent constant or type-bridge nodes.
#define ROUNDTRIP_TEST_CNE(Name, Fixture)                                         \
  TEST(RvsdgRoundtripTests, Name)                                                 \
  {                                                                               \
    Fixture test;                                                                 \
    ::jlm::util::StatisticsCollector statisticsCollector;                         \
    ::jlm::llvm::CommonNodeElimination().Run(test.module(), statisticsCollector); \
    TestRvsdgRoundtrip(test.module(), true);                                      \
  }

/**
 * A lambda carrying attributes of every class: fastcc with a function attribute, a string
 * attribute, a byval parameter with an alignment and a zext result.
 */
class AttributedLambdaTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto structType = ArrayType::Create(IntegerType::create(64), 3);
    auto functionType = FunctionType::Create(
        { PointerType::Create(), IOStateType::Create(), MemoryStateType::Create() },
        { IntegerType::create(32), IOStateType::Create(), MemoryStateType::Create() });

    AttributeSet functionAttributes;
    functionAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));
    functionAttributes.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));

    AttributeSet parameterAttributes;
    parameterAttributes.InsertTypeAttribute(TypeAttribute(Attribute::kind::ByVal, structType));
    parameterAttributes.InsertIntAttribute(IntAttribute(Attribute::kind::Alignment, 8));

    AttributeSet returnAttributes;
    returnAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::ZExt));

    auto lambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(
            functionType,
            "f",
            Linkage::externalLinkage,
            CallingConvention::Fast,
            AttributeList(functionAttributes, returnAttributes, { parameterAttributes })));

    auto functionArguments = lambda->GetFunctionArguments();
    auto zero = IntegerConstantOperation::createNode(*lambda->subregion(), { 32, 0 }).output(0);
    lambda->finalize({ zero, functionArguments[1], functionArguments[2] });
    GraphExport::Create(*lambda->output(), "f");

    return module;
  }
};

ROUNDTRIP_TEST(TestAttributedLambda, AttributedLambdaTest)

/**
 * A lambda with a context value: non-empty attributes are only valid on function parameters and
 * must be rejected on context value slots.
 */
class LambdaWithContextValueTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto contextType = FunctionType::Create(
        { IOStateType::Create(), MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });
    auto contextLambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(contextType, "f", Linkage::externalLinkage));
    auto contextArguments = contextLambda->GetFunctionArguments();
    contextLambda->finalize({ contextArguments[0], contextArguments[1] });
    GraphExport::Create(*contextLambda->output(), "f");

    auto functionType = FunctionType::Create(
        { PointerType::Create(), IOStateType::Create(), MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });

    AttributeSet parameterAttributes;
    parameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoCapture));

    auto lambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(
            functionType,
            "h",
            Linkage::externalLinkage,
            CallingConvention::Default,
            AttributeList(AttributeSet(), AttributeSet(), { parameterAttributes })));
    auto functionArguments = lambda->GetFunctionArguments();
    lambda->AddContextVar(*contextLambda->output());
    lambda->finalize({ functionArguments[1], functionArguments[2] });
    GraphExport::Create(*lambda->output(), "h");

    return module;
  }
};

TEST(RvsdgRoundtripTests, NonEmptyContextValueAttributeIsRejected)
{
  LambdaWithContextValueTest test;
  jlm::mlir::JlmToMlirConverter mlirgen;
  auto omega = mlirgen.ConvertModule(test.module());

  auto context = omega.getContext();
  auto empty = ::mlir::DictionaryAttr::get(context, {});
  auto forbidden = ::mlir::DictionaryAttr::get(
      context,
      { ::mlir::NamedAttribute(
          ::mlir::StringAttr::get(context, "llvm.noalias"),
          ::mlir::UnitAttr::get(context)) });
  ::llvm::SmallVector<::mlir::Attribute> argAttrs{ empty, empty, empty, forbidden };

  bool found = false;
  for (auto & operation : omega.getRegion().front())
  {
    auto lambda = ::mlir::dyn_cast<::mlir::rvsdg::LambdaNode>(&operation);
    if (!lambda || lambda.getSymNameAttr().getValue() != "h")
      continue;

    lambda.setArgAttrsAttr(::mlir::ArrayAttr::get(context, argAttrs));
    found = true;
  }
  ASSERT_TRUE(found);

  std::unique_ptr<::mlir::Block> rootBlock = std::make_unique<::mlir::Block>();
  rootBlock->push_back(omega);
  EXPECT_THROW(jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock), ::jlm::util::Error);
}

/**
 * A lambda whose parameter attribute list is non-empty but carries only empty sets: the list
 * length must survive the roundtrip.
 */
class EmptyParameterAttributesTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto functionType = FunctionType::Create(
        { PointerType::Create(), IOStateType::Create(), MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });

    auto lambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(
            functionType,
            "f",
            Linkage::externalLinkage,
            CallingConvention::C,
            AttributeList(AttributeSet(), AttributeSet(), { AttributeSet() })));
    auto functionArguments = lambda->GetFunctionArguments();
    lambda->finalize({ functionArguments[1], functionArguments[2] });
    GraphExport::Create(*lambda->output(), "f");

    return module;
  }
};

ROUNDTRIP_TEST(TestEmptyParameterAttributes, EmptyParameterAttributesTest)

/**
 * A vararg lambda with parameter attributes: the parameter count stops at the vararg marker and
 * the attribute set list survives the roundtrip.
 */
class VarArgLambdaAttributesTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto functionType = FunctionType::Create(
        { PointerType::Create(),
          VariableArgumentType::Create(),
          IOStateType::Create(),
          MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });

    AttributeSet parameterAttributes;
    parameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoCapture));

    auto lambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(
            functionType,
            "f",
            Linkage::externalLinkage,
            CallingConvention::Default,
            AttributeList(AttributeSet(), AttributeSet(), { parameterAttributes })));
    auto functionArguments = lambda->GetFunctionArguments();
    lambda->finalize({ functionArguments[2], functionArguments[3] });
    GraphExport::Create(*lambda->output(), "f");

    return module;
  }
};

ROUNDTRIP_TEST(TestVarArgLambdaAttributes, VarArgLambdaAttributesTest)

/**
 * A lambda with two parameters but only one parameter attribute set: the shorter list must
 * survive the roundtrip even though the backend pads arg_attrs to the region argument count.
 */
class ShortParameterAttributesTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto functionType = FunctionType::Create(
        { PointerType::Create(),
          PointerType::Create(),
          IOStateType::Create(),
          MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });

    AttributeSet parameterAttributes;
    parameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoAlias));

    auto lambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(
            functionType,
            "f",
            Linkage::externalLinkage,
            CallingConvention::Default,
            AttributeList(AttributeSet(), AttributeSet(), { parameterAttributes })));
    auto functionArguments = lambda->GetFunctionArguments();
    lambda->finalize({ functionArguments[2], functionArguments[3] });
    GraphExport::Create(*lambda->output(), "f");

    return module;
  }
};

ROUNDTRIP_TEST(TestShortParameterAttributes, ShortParameterAttributesTest)

/**
 * A lambda without parameters but with a present (empty) parameter attribute list must keep the
 * distinction from a lambda whose attribute list is absent.
 */
class ZeroParameterAttributesTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto functionType = FunctionType::Create(
        { IOStateType::Create(), MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });

    auto lambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(
            functionType,
            "f",
            Linkage::externalLinkage,
            CallingConvention::Default,
            AttributeList(AttributeSet(), AttributeSet(), { AttributeSet() })));
    auto functionArguments = lambda->GetFunctionArguments();
    lambda->finalize({ functionArguments[0], functionArguments[1] });
    GraphExport::Create(*lambda->output(), "f");

    return module;
  }
};

ROUNDTRIP_TEST(TestZeroParameterAttributes, ZeroParameterAttributesTest)

/**
 * A lambda with an attribute on its second parameter: the attribute must stay indexed on the
 * second argument.
 */
class LaterParameterAttributesTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto functionType = FunctionType::Create(
        { PointerType::Create(),
          PointerType::Create(),
          IOStateType::Create(),
          MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });

    AttributeSet parameterAttributes;
    parameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoCapture));

    auto lambda = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(
            functionType,
            "f",
            Linkage::externalLinkage,
            CallingConvention::Default,
            AttributeList(
                AttributeSet(),
                AttributeSet(),
                { AttributeSet(), parameterAttributes })));
    auto functionArguments = lambda->GetFunctionArguments();
    lambda->finalize({ functionArguments[2], functionArguments[3] });
    GraphExport::Create(*lambda->output(), "f");

    return module;
  }
};

ROUNDTRIP_TEST(TestLaterParameterAttributes, LaterParameterAttributesTest)

/**
 * A lambda and a call to it carrying attributes of every class: the lambda is fastcc with a
 * function attribute, a string attribute, a byval parameter with an alignment and a zext result,
 * and the call is fastcc with nocapture on the argument and zext on its result.
 */
class AttributedCallTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto structType = ArrayType::Create(IntegerType::create(64), 3);

    auto SetupF = [&]()
    {
      auto functionType = FunctionType::Create(
          { PointerType::Create(), IOStateType::Create(), MemoryStateType::Create() },
          { IntegerType::create(32), IOStateType::Create(), MemoryStateType::Create() });

      AttributeSet functionAttributes;
      functionAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));
      functionAttributes.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));

      AttributeSet parameterAttributes;
      parameterAttributes.InsertTypeAttribute(TypeAttribute(Attribute::kind::ByVal, structType));
      parameterAttributes.InsertIntAttribute(IntAttribute(Attribute::kind::Alignment, 8));

      AttributeSet returnAttributes;
      returnAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::ZExt));

      auto lambda = LambdaNode::Create(
          graph->GetRootRegion(),
          LlvmLambdaOperation::Create(
              functionType,
              "f",
              Linkage::externalLinkage,
              CallingConvention::Fast,
              AttributeList(functionAttributes, returnAttributes, { parameterAttributes })));

      auto functionArguments = lambda->GetFunctionArguments();
      auto zero = IntegerConstantOperation::createNode(*lambda->subregion(), { 32, 0 }).output(0);
      lambda->finalize({ zero, functionArguments[1], functionArguments[2] });

      return lambda;
    };

    auto SetupH = [&](LambdaNode * f)
    {
      auto functionType = FunctionType::Create(
          { PointerType::Create(), IOStateType::Create(), MemoryStateType::Create() },
          { IntegerType::create(32), IOStateType::Create(), MemoryStateType::Create() });

      AttributeSet parameterAttributes;
      parameterAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoCapture));

      auto lambda = LambdaNode::Create(
          graph->GetRootRegion(),
          LlvmLambdaOperation::Create(
              functionType,
              "h",
              Linkage::externalLinkage,
              CallingConvention::Default,
              AttributeList(AttributeSet(), AttributeSet(), { parameterAttributes })));
      auto functionArguments = lambda->GetFunctionArguments();
      auto pointerArgument = functionArguments[0];
      auto iOStateArgument = functionArguments[1];
      auto memoryStateArgument = functionArguments[2];

      auto cvf = lambda->AddContextVar(*f->output()).inner;

      AttributeSet functionAttributes;
      functionAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));

      AttributeSet returnAttributes;
      returnAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::ZExt));

      auto & call = CallOperation::CreateNode(
          cvf,
          f->GetOperation().Type(),
          CallingConvention::Fast,
          AttributeList(functionAttributes, returnAttributes, { parameterAttributes }),
          { pointerArgument, iOStateArgument, memoryStateArgument });

      auto zero = IntegerConstantOperation::createNode(*lambda->subregion(), { 32, 0 }).output(0);
      lambda->finalize({ zero,
                         &CallOperation::GetIOStateOutput(call),
                         &CallOperation::GetMemoryStateOutput(call) });
      GraphExport::Create(*lambda->output(), "h");
    };

    auto f = SetupF();
    SetupH(f);

    return module;
  }
};

ROUNDTRIP_TEST(TestAttributedCall, AttributedCallTest)

/**
 * A call through a variable argument list with attributes covering the expanded variadic
 * arguments; the attribute slots beyond the vararg list operand must be accepted.
 */
class VarArgCallAttributesTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto targetType = FunctionType::Create(
        { IntegerType::create(32),
          VariableArgumentType::Create(),
          IOStateType::Create(),
          MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });

    auto target = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(targetType, "target", Linkage::externalLinkage));
    auto targetArguments = target->GetFunctionArguments();
    target->finalize({ targetArguments[2], targetArguments[3] });

    auto callerType = FunctionType::Create(
        { IOStateType::Create(), MemoryStateType::Create() },
        { IOStateType::Create(), MemoryStateType::Create() });
    auto caller = LambdaNode::Create(
        graph->GetRootRegion(),
        LlvmLambdaOperation::Create(callerType, "caller", Linkage::externalLinkage));
    auto callerArguments = caller->GetFunctionArguments();
    auto targetArgument = caller->AddContextVar(*target->output()).inner;

    auto fixedArgument =
        IntegerConstantOperation::createNode(*caller->subregion(), { 32, 1 }).output(0);
    auto variadicArgument0 =
        IntegerConstantOperation::createNode(*caller->subregion(), { 32, 2 }).output(0);
    auto variadicArgument1 =
        IntegerConstantOperation::createNode(*caller->subregion(), { 32, 3 }).output(0);
    auto varArgList = VariadicArgumentListOperation::Create(
        *caller->subregion(),
        { variadicArgument0, variadicArgument1 });

    AttributeSet varArgAttributes;
    varArgAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUndef));

    auto & call = CallOperation::CreateNode(
        targetArgument,
        targetType,
        CallingConvention::Default,
        AttributeList(
            AttributeSet(),
            AttributeSet(),
            { AttributeSet(), AttributeSet(), varArgAttributes }),
        { fixedArgument, varArgList, callerArguments[0], callerArguments[1] });
    caller->finalize(
        { &CallOperation::GetIOStateOutput(call), &CallOperation::GetMemoryStateOutput(call) });
    GraphExport::Create(*caller->output(), "caller");

    return module;
  }
};

ROUNDTRIP_TEST(TestVarArgCallAttributes, VarArgCallAttributesTest)

TEST(RvsdgRoundtripTests, CallParameterAttributeBeyondArgumentsIsRejected)
{
  AttributedCallTest test;
  jlm::mlir::JlmToMlirConverter mlirgen;
  auto omega = mlirgen.ConvertModule(test.module());

  auto context = omega.getContext();
  auto empty = ::mlir::DictionaryAttr::get(context, {});
  auto forbidden = ::mlir::DictionaryAttr::get(
      context,
      { ::mlir::NamedAttribute(
          ::mlir::StringAttr::get(context, "llvm.noalias"),
          ::mlir::UnitAttr::get(context)) });

  bool found = false;
  omega->walk(
      [&](::mlir::Operation * operation)
      {
        auto call = ::mlir::dyn_cast<::mlir::jlm::Call>(operation);
        if (!call || call.getArgs().size() != 1)
          return;

        ::llvm::SmallVector<::mlir::Attribute> argAttrs{ empty, forbidden };
        call.setArgAttrsAttr(::mlir::ArrayAttr::get(context, argAttrs));
        found = true;
      });
  ASSERT_TRUE(found);

  std::unique_ptr<::mlir::Block> rootBlock = std::make_unique<::mlir::Block>();
  rootBlock->push_back(omega);
  EXPECT_THROW(jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock), ::jlm::util::Error);
}

TEST(RvsdgRoundtripTests, AttributedCallTextualRoundtrip)
{
  AttributedCallTest test;
  jlm::mlir::JlmToMlirConverter mlirgen;
  auto omega = mlirgen.ConvertModule(test.module());

  auto filePath = jlm::util::FilePath::TempDirectoryPath().Join(
      "jlm-mlir-attributes-" + jlm::util::CreateRandomAlphanumericString(8) + ".mlir");
  jlm::mlir::JlmToMlirConverter::Print(omega, filePath);
  omega->destroy();

  jlm::mlir::MlirToJlmConverter importer;
  auto roundTripModule = importer.ReadAndConvertMlir(filePath);
  std::filesystem::remove(filePath.to_str());

  CompareModules(test.module(), *roundTripModule);
}

/**
 * An imported function carrying attributes of every class and a non-default calling convention.
 * The import is exported directly so the comparison reaches it.
 */
class AttributedImportTest final : public ::jlm::llvm::RvsdgTest
{
private:
  std::unique_ptr<::jlm::llvm::LlvmRvsdgModule>
  SetupRvsdg() override
  {
    using namespace ::jlm::llvm;
    using namespace ::jlm::rvsdg;

    auto module = LlvmRvsdgModule::Create(::jlm::util::FilePath(""), "", "");
    auto graph = &module->Rvsdg();

    auto functionType = FunctionType::Create(
        { PointerType::Create(), IOStateType::Create(), MemoryStateType::Create() },
        { IntegerType::create(32), IOStateType::Create(), MemoryStateType::Create() });
    auto structType = ArrayType::Create(IntegerType::create(64), 3);

    AttributeSet functionAttributes;
    functionAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::NoUnwind));
    functionAttributes.InsertStringAttribute(StringAttribute("target-cpu", "x86-64"));

    AttributeSet parameterAttributes;
    parameterAttributes.InsertTypeAttribute(TypeAttribute(Attribute::kind::ByVal, structType));
    parameterAttributes.InsertIntAttribute(IntAttribute(Attribute::kind::Alignment, 8));

    AttributeSet returnAttributes;
    returnAttributes.InsertEnumAttribute(EnumAttribute(Attribute::kind::ZExt));

    auto & import = LlvmFunctionImport::create(
        *graph,
        functionType,
        "imported",
        Linkage::externalLinkage,
        CallingConvention::Fast,
        AttributeList(functionAttributes, returnAttributes, { parameterAttributes }));
    GraphExport::Create(import, "imported");

    return module;
  }
};

ROUNDTRIP_TEST(TestAttributedImport, AttributedImportTest)

TEST(RvsdgRoundtripTests, AttributedImportTextualRoundtrip)
{
  AttributedImportTest test;
  jlm::mlir::JlmToMlirConverter mlirgen;
  auto omega = mlirgen.ConvertModule(test.module());

  auto filePath = jlm::util::FilePath::TempDirectoryPath().Join(
      "jlm-mlir-import-attributes-" + jlm::util::CreateRandomAlphanumericString(8) + ".mlir");
  jlm::mlir::JlmToMlirConverter::Print(omega, filePath);
  omega->destroy();

  jlm::mlir::MlirToJlmConverter importer;
  auto roundTripModule = importer.ReadAndConvertMlir(filePath);
  std::filesystem::remove(filePath.to_str());

  CompareModules(test.module(), *roundTripModule);
}

TEST(RvsdgRoundtripTests, UnconvertibleTypeAttributeInModuleIsRejected)
{
  AttributedCallTest test;
  jlm::mlir::JlmToMlirConverter mlirgen;
  auto omega = mlirgen.ConvertModule(test.module());

  auto context = omega.getContext();
  auto tensorType = ::mlir::RankedTensorType::get({ 1 }, ::mlir::IntegerType::get(context, 32));
  auto forbidden = ::mlir::DictionaryAttr::get(
      context,
      { ::mlir::NamedAttribute(
          ::mlir::StringAttr::get(context, "llvm.byval"),
          ::mlir::TypeAttr::get(tensorType)) });

  bool found = false;
  omega->walk(
      [&](::mlir::Operation * operation)
      {
        auto call = ::mlir::dyn_cast<::mlir::jlm::Call>(operation);
        if (!call || call.getArgs().size() != 1)
          return;

        ::llvm::SmallVector<::mlir::Attribute> argAttrs{ forbidden };
        call.setArgAttrsAttr(::mlir::ArrayAttr::get(context, argAttrs));
        found = true;
      });
  ASSERT_TRUE(found);

  std::unique_ptr<::mlir::Block> rootBlock = std::make_unique<::mlir::Block>();
  rootBlock->push_back(omega);
  EXPECT_THROW(jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock), ::jlm::util::Error);
}

TEST(RvsdgRoundtripTests, CallResultAttributeCountMismatchIsRejected)
{
  AttributedCallTest test;
  jlm::mlir::JlmToMlirConverter mlirgen;
  auto omega = mlirgen.ConvertModule(test.module());

  auto context = omega.getContext();
  auto empty = ::mlir::DictionaryAttr::get(context, {});

  bool found = false;
  omega->walk(
      [&](::mlir::Operation * operation)
      {
        auto call = ::mlir::dyn_cast<::mlir::jlm::Call>(operation);
        if (!call || call.getArgs().size() != 1)
          return;

        ::llvm::SmallVector<::mlir::Attribute> resAttrs(call.getNumResults() + 1, empty);
        call.setResAttrsAttr(::mlir::ArrayAttr::get(context, resAttrs));
        found = true;
      });
  ASSERT_TRUE(found);

  std::unique_ptr<::mlir::Block> rootBlock = std::make_unique<::mlir::Block>();
  rootBlock->push_back(omega);
  EXPECT_THROW(jlm::mlir::MlirToJlmConverter::CreateAndConvert(rootBlock), ::jlm::util::Error);
}

ROUNDTRIP_TEST(TestTheta, ::jlm::llvm::ThetaTest)
ROUNDTRIP_TEST(TestStoreTest1, ::jlm::llvm::StoreTest1)
ROUNDTRIP_TEST(TestStoreTest2, ::jlm::llvm::StoreTest2)
ROUNDTRIP_TEST(TestLoadTest1, ::jlm::llvm::LoadTest1)
ROUNDTRIP_TEST(TestLoadTest2, ::jlm::llvm::LoadTest2)
ROUNDTRIP_TEST(TestLoadFromUndef, ::jlm::llvm::LoadFromUndefTest)
ROUNDTRIP_TEST(TestBitCast, ::jlm::llvm::BitCastTest)
ROUNDTRIP_TEST(TestBits2Ptr, ::jlm::llvm::Bits2PtrTest)
ROUNDTRIP_TEST(TestConstantPointerNull, ::jlm::llvm::ConstantPointerNullTest)
ROUNDTRIP_TEST(TestCall1, ::jlm::llvm::CallTest1)
ROUNDTRIP_TEST(TestCall2, ::jlm::llvm::CallTest2)
ROUNDTRIP_TEST(TestExternalCall1, ::jlm::llvm::ExternalCallTest1)
ROUNDTRIP_TEST(TestExternalCall2, ::jlm::llvm::ExternalCallTest2)
ROUNDTRIP_TEST(TestIndirectCall1, ::jlm::llvm::IndirectCallTest1)
ROUNDTRIP_TEST(TestIndirectCall2, ::jlm::llvm::IndirectCallTest2)
ROUNDTRIP_TEST(TestDelta1, ::jlm::llvm::DeltaTest1)
ROUNDTRIP_TEST(TestDelta2, ::jlm::llvm::DeltaTest2)
ROUNDTRIP_TEST(TestDelta3, ::jlm::llvm::DeltaTest3)
ROUNDTRIP_TEST(TestEscapedMemory1, ::jlm::llvm::EscapedMemoryTest1)
ROUNDTRIP_TEST(TestEscapedMemory2, ::jlm::llvm::EscapedMemoryTest2)
ROUNDTRIP_TEST(TestEscapedMemory3, ::jlm::llvm::EscapedMemoryTest3)
ROUNDTRIP_TEST(TestExternalMemory, ::jlm::llvm::ExternalMemoryTest)
ROUNDTRIP_TEST(TestAllMemoryNodes, ::jlm::llvm::AllMemoryNodesTest)
ROUNDTRIP_TEST(TestFreeNull, ::jlm::llvm::FreeNullTest)
ROUNDTRIP_TEST(TestVariadicFunctionTest1, ::jlm::llvm::VariadicFunctionTest1)
ROUNDTRIP_TEST(TestVariadicFunctionTest2, ::jlm::llvm::VariadicFunctionTest2)
ROUNDTRIP_TEST(TestGamma, ::jlm::llvm::GammaTest)
ROUNDTRIP_TEST(TestGamma2, ::jlm::llvm::GammaTest2)
ROUNDTRIP_TEST(TestImport, ::jlm::llvm::ImportTest)
ROUNDTRIP_TEST(TestEscapingLocalFunction, ::jlm::llvm::EscapingLocalFunctionTest)
ROUNDTRIP_TEST(TestLambdaCallArgumentMismatch, ::jlm::llvm::LambdaCallArgumentMismatch)
ROUNDTRIP_TEST(TestMemcpy, ::jlm::llvm::MemcpyTest)

// The constant indices of their GEPs are reconstructed as nodes that duplicate ones already
// present.
ROUNDTRIP_TEST_CNE(TestGetElementPtr, ::jlm::llvm::GetElementPtrTest)
ROUNDTRIP_TEST_CNE(TestLinkedList, ::jlm::llvm::LinkedListTest)
ROUNDTRIP_TEST_CNE(TestMemcpy2, ::jlm::llvm::MemcpyTest2)
ROUNDTRIP_TEST_CNE(TestMemcpy3, ::jlm::llvm::MemcpyTest3)

// ============================================================================
// Roundtrip tests from MLIR-specific RVSDG graphs defined in
// jlm/mlir/TestRvsdgs.cpp
// ============================================================================

ROUNDTRIP_TEST(TestComparison, ::jlm::mlir::ComparisonTest)
ROUNDTRIP_TEST(TestConstantDelta, ::jlm::mlir::ConstantDeltaTest)
ROUNDTRIP_TEST(TestConstantStruct, ::jlm::mlir::ConstantStructTest)
ROUNDTRIP_TEST(TestDeltaAlignment, ::jlm::mlir::DeltaAlignmentTest)
ROUNDTRIP_TEST(TestExtractValue, ::jlm::mlir::ExtractValueTest)
ROUNDTRIP_TEST(TestFloatBinary, ::jlm::mlir::FloatBinaryTest)
ROUNDTRIP_TEST(TestFloatConversion, ::jlm::mlir::FloatConversionTest)
ROUNDTRIP_TEST(TestConstantDataVector, ::jlm::mlir::ConstantDataVectorTest)
ROUNDTRIP_TEST(TestGlobalArray, ::jlm::mlir::GlobalArrayTest)
ROUNDTRIP_TEST(TestIntegerConversion, ::jlm::mlir::IntegerConversionTest)
ROUNDTRIP_TEST(TestIOBarrier, ::jlm::mlir::IOBarrierTest)
ROUNDTRIP_TEST(TestLoadNonVolatile, ::jlm::mlir::LoadNonVolatileTest)
ROUNDTRIP_TEST(TestLoadVolatile, ::jlm::mlir::LoadVolatileTest)
ROUNDTRIP_TEST(TestMatchAlternatives, ::jlm::mlir::MatchAlternativesTest)
ROUNDTRIP_TEST(TestMemcpyVolatile, ::jlm::mlir::MemcpyVolatileTest)
ROUNDTRIP_TEST(TestMemSet, ::jlm::llvm::MemSetTest)
ROUNDTRIP_TEST(TestMemSetVolatile, ::jlm::llvm::MemSetVolatileTest)
ROUNDTRIP_TEST(TestMemoryHoistBarrier, ::jlm::mlir::MemoryHoistBarrierTest)
ROUNDTRIP_TEST(TestMixedArray, ::jlm::mlir::MixedArrayTest)
ROUNDTRIP_TEST(TestPhi1, ::jlm::llvm::PhiTest1)
ROUNDTRIP_TEST(TestPhi2, ::jlm::llvm::PhiTest2)
ROUNDTRIP_TEST(TestPhiWithDelta, ::jlm::llvm::PhiWithDeltaTest)
ROUNDTRIP_TEST(TestPtrToInt, ::jlm::mlir::PtrToIntTest)
ROUNDTRIP_TEST(TestRootRegionNodes, ::jlm::mlir::RootRegionNodesTest)
ROUNDTRIP_TEST(TestStoreNonVolatile, ::jlm::mlir::StoreNonVolatileTest)
ROUNDTRIP_TEST(TestStoreVolatile, ::jlm::mlir::StoreVolatileTest)
ROUNDTRIP_TEST(TestVectorBitCast, ::jlm::mlir::VectorBitCastTest)
ROUNDTRIP_TEST(TestVectorOperation, ::jlm::mlir::VectorOperationTest)
ROUNDTRIP_TEST(TestWideMemoryNodes, ::jlm::mlir::WideMemoryNodesTest)

// NAllocaNodesTest is parameterized by the number of allocas, so it cannot use the
// default-constructing ROUNDTRIP_TEST macro.
TEST(RvsdgRoundtripTests, TestNAllocaNodes)
{
  ::jlm::llvm::NAllocaNodesTest test(3);
  TestRvsdgRoundtrip(test.module());
}
