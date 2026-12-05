/*
 * Copyright 2019 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/RvsdgModule.hpp>
#include <jlm/util/common.hpp>

namespace jlm::llvm
{

LlvmFunctionImport &
LlvmFunctionImport::Copy(rvsdg::Region & region, rvsdg::StructuralInput * input) const
{
  // The copy interface is more general that what we support
  JLM_ASSERT(region.IsRootRegion());
  JLM_ASSERT(input == nullptr);

  return create(
      *region.graph(),
      getFunctionType(),
      Name(),
      linkage(),
      getCallingConvention(),
      getAttributeList());
}

LlvmGlobalVariableImport &
LlvmGlobalVariableImport::Copy(rvsdg::Region & region, rvsdg::StructuralInput * input) const
{
  // The copy interface is more general that what we support
  JLM_ASSERT(region.IsRootRegion());
  JLM_ASSERT(input == nullptr);

  return create(
      *region.graph(),
      getValueType(),
      getImportedType(),
      Name(),
      linkage(),
      isConstant(),
      getAlignment());
}

std::unique_ptr<rvsdg::RvsdgModule>
LlvmRvsdgModule::copy() const
{
  return std::make_unique<LlvmRvsdgModule>(
      SourceFileName(),
      TargetTriple(),
      DataLayout(),
      Rvsdg().Copy());
}

}
