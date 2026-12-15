/*
 * Copyright 2017 Nico Reißmann <nico.reissmann@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/types.hpp>
#include <jlm/rvsdg/bitstring/type.hpp>
#include <jlm/util/Hash.hpp>
#include <jlm/util/Math.hpp>
#include <jlm/util/strfmt.hpp>

#include <numeric>
#include <unordered_map>

namespace jlm::llvm
{

IntegerType::~IntegerType() noexcept = default;

std::string
IntegerType::debug_string() const
{
  return util::strfmt("i", numBits());
}

bool
IntegerType::operator==(const Type & other) const noexcept
{
  const auto type = dynamic_cast<const IntegerType *>(&other);
  return type != nullptr && this->numBits() == type->numBits();
}

std::size_t
IntegerType::ComputeHash() const noexcept
{
  const auto typeHash = typeid(IntegerType).hash_code();
  const auto numBitsHash = std::hash<size_t>()(numBits_);
  return util::CombineHashes(typeHash, numBitsHash);
}

rvsdg::TypeKind
IntegerType::Kind() const noexcept
{
  return rvsdg::TypeKind::Value;
}

std::shared_ptr<const IntegerType>
IntegerType::create(std::size_t numBits)
{
  static const std::array<IntegerType, 65> static_instances = {
    IntegerType(0),  IntegerType(1),  IntegerType(2),  IntegerType(3),  IntegerType(4),
    IntegerType(5),  IntegerType(6),  IntegerType(7),  IntegerType(8),  IntegerType(9),
    IntegerType(10), IntegerType(11), IntegerType(12), IntegerType(13), IntegerType(14),
    IntegerType(15), IntegerType(16), IntegerType(17), IntegerType(18), IntegerType(19),
    IntegerType(20), IntegerType(21), IntegerType(22), IntegerType(23), IntegerType(24),
    IntegerType(25), IntegerType(26), IntegerType(27), IntegerType(28), IntegerType(29),
    IntegerType(30), IntegerType(31), IntegerType(32), IntegerType(33), IntegerType(34),
    IntegerType(35), IntegerType(36), IntegerType(37), IntegerType(38), IntegerType(39),
    IntegerType(40), IntegerType(41), IntegerType(42), IntegerType(43), IntegerType(44),
    IntegerType(45), IntegerType(46), IntegerType(47), IntegerType(48), IntegerType(49),
    IntegerType(50), IntegerType(51), IntegerType(52), IntegerType(53), IntegerType(54),
    IntegerType(55), IntegerType(56), IntegerType(57), IntegerType(58), IntegerType(59),
    IntegerType(60), IntegerType(61), IntegerType(62), IntegerType(63), IntegerType(64)
  };

  if (numBits < static_instances.size())
  {
    if (numBits == 0)
    {
      throw util::Error("Number of bits must be greater than zero.");
    }

    return std::shared_ptr<const IntegerType>(std::shared_ptr<void>(), &static_instances[numBits]);
  }

  return std::make_shared<IntegerType>(numBits);
}

PointerType::~PointerType() noexcept = default;

std::string
PointerType::debug_string() const
{
  return "ptr";
}

bool
PointerType::operator==(const jlm::rvsdg::Type & other) const noexcept
{
  return jlm::rvsdg::is<PointerType>(other);
}

std::size_t
PointerType::ComputeHash() const noexcept
{
  return typeid(PointerType).hash_code();
}

rvsdg::TypeKind
PointerType::Kind() const noexcept
{
  return rvsdg::TypeKind::Value;
}

std::shared_ptr<const PointerType>
PointerType::Create()
{
  static const PointerType instance;
  return std::shared_ptr<const PointerType>(std::shared_ptr<void>(), &instance);
}

ArrayType::~ArrayType() noexcept = default;

std::string
ArrayType::debug_string() const
{
  return util::strfmt("[", nelements(), "x", type_->debug_string(), "]");
}

bool
ArrayType::operator==(const Type & other) const noexcept
{
  const auto type = dynamic_cast<const ArrayType *>(&other);
  return type && type->element_type() == element_type() && type->nelements() == nelements();
}

std::size_t
ArrayType::ComputeHash() const noexcept
{
  const auto typeHash = typeid(ArrayType).hash_code();
  const auto numElementsHash = std::hash<std::size_t>()(nelements_);
  return util::CombineHashes(typeHash, type_->ComputeHash(), numElementsHash);
}

rvsdg::TypeKind
ArrayType::Kind() const noexcept
{
  return rvsdg::TypeKind::Value;
}

FloatingPointType::~FloatingPointType() noexcept = default;

std::string
FloatingPointType::debug_string() const
{
  static std::unordered_map<fpsize, std::string> map({ { fpsize::half, "half" },
                                                       { fpsize::bfloat, "bfloat" },
                                                       { fpsize::flt, "float" },
                                                       { fpsize::dbl, "double" },
                                                       { fpsize::x86fp80, "x86fp80" },
                                                       { fpsize::fp128, "fp128" } });

  JLM_ASSERT(map.find(size()) != map.end());
  return map[size()];
}

bool
FloatingPointType::operator==(const Type & other) const noexcept
{
  const auto type = dynamic_cast<const FloatingPointType *>(&other);
  return type && type->size() == size();
}

std::size_t
FloatingPointType::ComputeHash() const noexcept
{
  const auto typeHash = typeid(FloatingPointType).hash_code();
  const auto sizeHash = std::hash<fpsize>()(size_);
  return util::CombineHashes(typeHash, sizeHash);
}

rvsdg::TypeKind
FloatingPointType::Kind() const noexcept
{
  return rvsdg::TypeKind::Value;
}

std::shared_ptr<const FloatingPointType>
FloatingPointType::Create(fpsize size)
{
  switch (size)
  {
  case fpsize::half:
  {
    static const FloatingPointType instance(fpsize::half);
    return std::shared_ptr<const FloatingPointType>(std::shared_ptr<void>(), &instance);
  }
  case fpsize::bfloat:
  {
    static const FloatingPointType instance(fpsize::bfloat);
    return std::shared_ptr<const FloatingPointType>(std::shared_ptr<void>(), &instance);
  }
  case fpsize::flt:
  {
    static const FloatingPointType instance(fpsize::flt);
    return std::shared_ptr<const FloatingPointType>(std::shared_ptr<void>(), &instance);
  }
  case fpsize::dbl:
  {
    static const FloatingPointType instance(fpsize::dbl);
    return std::shared_ptr<const FloatingPointType>(std::shared_ptr<void>(), &instance);
  }
  case fpsize::x86fp80:
  {
    static const FloatingPointType instance(fpsize::x86fp80);
    return std::shared_ptr<const FloatingPointType>(std::shared_ptr<void>(), &instance);
  }
  case fpsize::fp128:
  {
    static const FloatingPointType instance(fpsize::fp128);
    return std::shared_ptr<const FloatingPointType>(std::shared_ptr<void>(), &instance);
  }
  default:
  {
    JLM_UNREACHABLE("unknown fpsize");
  }
  }
}

VariableArgumentType::~VariableArgumentType() noexcept = default;

bool
VariableArgumentType::operator==(const Type & other) const noexcept
{
  return dynamic_cast<const VariableArgumentType *>(&other) != nullptr;
}

std::size_t
VariableArgumentType::ComputeHash() const noexcept
{
  return typeid(VariableArgumentType).hash_code();
}

rvsdg::TypeKind
VariableArgumentType::Kind() const noexcept
{
  return rvsdg::TypeKind::State;
}

std::string
VariableArgumentType::debug_string() const
{
  return "vararg";
}

std::shared_ptr<const VariableArgumentType>
VariableArgumentType::Create()
{
  static const VariableArgumentType instance;
  return std::shared_ptr<const VariableArgumentType>(std::shared_ptr<void>(), &instance);
}

StructType::~StructType() noexcept = default;

bool
StructType::operator==(const Type & other) const noexcept
{
  const auto type = dynamic_cast<const StructType *>(&other);
  if (!type || type->isPacked_ != isPacked_ || type->isLiteral_ != isLiteral_
      || type->name_ != name_ || type->numElements() != numElements())
    return false;

  for (size_t n = 0; n < numElements(); n++)
  {
    if (*types_[n] != *type->types_[n])
      return false;
  }

  return true;
}

std::size_t
StructType::ComputeHash() const noexcept
{
  const auto typeHash = typeid(StructType).hash_code();
  const auto isLiteralHash = std::hash<bool>()(isLiteral_);
  const auto isPackedHash = std::hash<bool>()(isPacked_);
  const auto nameHash = std::hash<std::string>()(name_);

  auto hash = util::CombineHashes(typeHash, isLiteralHash, isPackedHash, nameHash);
  for (auto & type : types_)
  {
    hash = util::CombineHashes(hash, type->ComputeHash());
  }

  return hash;
}

rvsdg::TypeKind
StructType::Kind() const noexcept
{
  return rvsdg::TypeKind::Value;
}

std::string
StructType::debug_string() const
{
  return "struct";
}

size_t
StructType::GetFieldOffset(size_t fieldIndex) const
{
  const auto isPacked = IsPacked();

  size_t offset = 0;

  for (size_t i = 0; i < numElements(); i++)
  {
    auto field = getElementType(i);

    // First round up to the alignment of the field
    auto fieldAlignment = isPacked ? 1 : GetTypeAlignment(*field);
    offset = util::RoundUpToMultipleOf(offset, fieldAlignment);

    if (i == fieldIndex)
      return offset;

    // Add the size of the field
    offset += GetTypeAllocSize(*field);
  }

  JLM_UNREACHABLE("Invalid fieldIndex in GetStructFieldOffset");
}

bool
VectorType::operator==(const rvsdg::Type & other) const noexcept
{
  const auto type = dynamic_cast<const VectorType *>(&other);
  return type && type->size_ == size_ && *type->type_ == *type_;
}

rvsdg::TypeKind
VectorType::Kind() const noexcept
{
  return rvsdg::TypeKind::Value;
}

FixedVectorType::~FixedVectorType() noexcept = default;

bool
FixedVectorType::operator==(const jlm::rvsdg::Type & other) const noexcept
{
  return VectorType::operator==(other);
}

std::size_t
FixedVectorType::ComputeHash() const noexcept
{
  auto typeHash = typeid(FixedVectorType).hash_code();
  auto sizeHash = std::hash<size_t>()(size());
  return util::CombineHashes(typeHash, sizeHash, Type()->ComputeHash());
}

std::string
FixedVectorType::debug_string() const
{
  return util::strfmt("fixedvector[", type().debug_string(), ":", size(), "]");
}

ScalableVectorType::~ScalableVectorType() noexcept = default;

bool
ScalableVectorType::operator==(const jlm::rvsdg::Type & other) const noexcept
{
  return VectorType::operator==(other);
}

std::size_t
ScalableVectorType::ComputeHash() const noexcept
{
  const auto typeHash = typeid(ScalableVectorType).hash_code();
  const auto sizeHash = std::hash<size_t>()(size());
  return util::CombineHashes(typeHash, sizeHash, Type()->ComputeHash());
}

std::string
ScalableVectorType::debug_string() const
{
  return util::strfmt("scalablevector[", type().debug_string(), ":", size(), "]");
}

IOStateType::~IOStateType() noexcept = default;

bool
IOStateType::operator==(const Type & other) const noexcept
{
  return jlm::rvsdg::is<IOStateType>(other);
}

std::size_t
IOStateType::ComputeHash() const noexcept
{
  return typeid(IOStateType).hash_code();
}

rvsdg::TypeKind
IOStateType::Kind() const noexcept
{
  return rvsdg::TypeKind::State;
}

std::string
IOStateType::debug_string() const
{
  return "iostate";
}

std::shared_ptr<const IOStateType>
IOStateType::Create()
{
  static const IOStateType instance;
  return std::shared_ptr<const IOStateType>(std::shared_ptr<void>(), &instance);
}

/**
 * MemoryStateType class
 */
MemoryStateType::~MemoryStateType() noexcept = default;

std::string
MemoryStateType::debug_string() const
{
  return "mem";
}

bool
MemoryStateType::operator==(const jlm::rvsdg::Type & other) const noexcept
{
  return jlm::rvsdg::is<MemoryStateType>(other);
}

std::size_t
MemoryStateType::ComputeHash() const noexcept
{
  return typeid(MemoryStateType).hash_code();
}

rvsdg::TypeKind
MemoryStateType::Kind() const noexcept
{
  return rvsdg::TypeKind::State;
}

std::shared_ptr<const MemoryStateType>
MemoryStateType::Create()
{
  static const MemoryStateType instance;
  return std::shared_ptr<const MemoryStateType>(std::shared_ptr<void>(), &instance);
}

size_t
GetTypeStoreSize(const rvsdg::Type & type)
{
  if (const auto bits = dynamic_cast<const rvsdg::BitType *>(&type))
  {
    // Assume 8 bits per byte, and round up to nearest whole byte
    const auto bytes = (bits->nbits() + 7) / 8;
    return bytes;
  }
  if (const auto integerType = dynamic_cast<const IntegerType *>(&type))
  {
    // Assume 8 bits per byte, and round up to nearest whole byte
    return (integerType->numBits() + 7) / 8;
  }
  if (jlm::rvsdg::is<PointerType>(type))
  {
    // FIXME: Use the target information in the module to find the actual size of pointers
    return 8;
  }
  if (const auto arrayType = dynamic_cast<const ArrayType *>(&type))
  {
    return arrayType->nelements() * GetTypeAllocSize(*arrayType->GetElementType());
  }
  if (const auto floatType = dynamic_cast<const FloatingPointType *>(&type))
  {
    switch (floatType->size())
    {
    case fpsize::half:
    case fpsize::bfloat:
      return 2;
    case fpsize::flt:
      return 4;
    case fpsize::dbl:
      return 8;
    case fpsize::fp128:
      return 16;
    case fpsize::x86fp80:
      return 10;
    default:
      JLM_UNREACHABLE("Unknown float size");
    }
  }
  if (const auto structType = dynamic_cast<const StructType *>(&type))
  {
    size_t totalSize = 0;
    size_t alignment = 1;

    // A packed struct has alignment 1, and all fields are tightly packed
    const auto isPacked = structType->IsPacked();

    for (size_t i = 0; i < structType->numElements(); i++)
    {
      auto field = structType->getElementType(i);

      // Note: It is correct to use the TypeAllocSize here.
      // An unpacked LLVM struct { i8, i33, i8 } takes up 24 bytes in store size.
      // Even in a packed struct <{ i8, i33, i8 }>, it still takes up 10 bytes.
      auto fieldSize = GetTypeAllocSize(*field);
      auto fieldAlignment = isPacked ? 1 : GetTypeAlignment(*field);

      // First add any padding needed to align the start of the field
      totalSize = util::RoundUpToMultipleOf(totalSize, fieldAlignment);
      // Add the size of the field
      totalSize += fieldSize;

      // The struct as a whole must be at least as aligned as each field
      alignment = std::lcm(alignment, fieldAlignment);
    }

    // Round size up to a multiple of alignment
    totalSize = util::RoundUpToMultipleOf(totalSize, alignment);

    // If the struct has 0 fields, its size becomes 0.
    // In C++, where types of size 0 are forbidden, clang will have inserted a dummy i8 field.

    return totalSize;
  }
  if (const auto vectorType = dynamic_cast<const VectorType *>(&type))
  {
    // In LLVM, vectors always have alignment >= the number of bytes of data stored in the vector
    const auto bytesNeeded = vectorType->size() * GetTypeAllocSize(*vectorType->Type());
    return bytesNeeded;
  }
  if (rvsdg::is<rvsdg::FunctionType>(type))
  {
    // Functions should never read from or written to, so give them size 0
    // Note: this is not the same as a function pointer, which is a PointerType
    return 0;
  }

  JLM_UNREACHABLE(util::strfmt("Unknown type: ", typeid(type).name()).c_str());
}

size_t
GetTypeAllocSize(const rvsdg::Type & type)
{
  if (rvsdg::is<StructType>(type) || rvsdg::is<ArrayType>(type))
  {
    // These types already have aligned store size, so skip calculating alignment
    return GetTypeStoreSize(type);
  }

  return util::RoundUpToMultipleOf(GetTypeStoreSize(type), GetTypeAlignment(type));
}

size_t
GetTypeAlignment(const rvsdg::Type & type)
{
  if (jlm::rvsdg::is<rvsdg::BitType>(type) || jlm::rvsdg::is<IntegerType>(type)
      || jlm::rvsdg::is<PointerType>(type)
      || jlm::rvsdg::is<FloatingPointType>(type) || jlm::rvsdg::is<VectorType>(type))
  {
    // These types all have alignment equal to their byte size, rounded up to a power of two
    return util::RoundUpToPowerOf2(GetTypeStoreSize(type));
  }
  if (const auto arrayType = dynamic_cast<const ArrayType *>(&type))
  {
    return GetTypeAlignment(*arrayType->GetElementType());
  }
  if (const auto structType = dynamic_cast<const StructType *>(&type))
  {
    // A packed struct has alignment 1, and all fields are tightly packed
    if (structType->IsPacked())
      return 1;

    size_t alignment = 1;

    for (size_t i = 0; i < structType->numElements(); i++)
    {
      auto field = structType->getElementType(i);
      auto fieldAlignment = GetTypeAlignment(*field);

      // The struct as a whole must be at least as aligned as each field
      alignment = std::lcm(alignment, fieldAlignment);
    }

    return alignment;
  }
  if (rvsdg::is<rvsdg::FunctionType>(type))
  {
    // While the ABI might enforce some sort of function alignment,
    // this is irrelevant to memory operations in the program or struct layouts
    return 1;
  }

  JLM_UNREACHABLE("Unknown type");
}

}
