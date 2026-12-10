/*
 * Copyright 2025 Håvard Krogstie <krogstie.havard@gmail.com>
 * See COPYING for terms of redistribution.
 */

#include <jlm/llvm/ir/types.hpp>
#include <jlm/llvm/opt/alias-analyses/AliasAnalysis.hpp>
#include <jlm/util/strfmt.hpp>

#include <memory>
#include <string>
#include <unordered_map>

namespace jlm::llvm::aa
{

AliasAnalysis::AliasAnalysis() = default;

AliasAnalysis::~AliasAnalysis() noexcept = default;

/**
 * Checks if two alias query responses are compatible with each other.
 * NoAlias is incompatible with MustAlias, and vice versa.
 * MayAlias is compatible with all responses.
 *
 * @param a first alias query response to check
 * @param b second alias query response to check
 * @return true if the responses are compatible, false otherwise
 */
static bool
AreAliasResponsesCompatible(
    AliasAnalysis::AliasQueryResponse a,
    AliasAnalysis::AliasQueryResponse b)
{
  if (a == AliasAnalysis::NoAlias)
    return b != AliasAnalysis::MustAlias;
  if (a == AliasAnalysis::MayAlias)
    return true;
  if (a == AliasAnalysis::MustAlias)
    return b != AliasAnalysis::NoAlias;
  JLM_UNREACHABLE("Unknown alias response");
}

ChainedAliasAnalysis::ChainedAliasAnalysis(
    std::shared_ptr<AliasAnalysis> first,
    std::shared_ptr<AliasAnalysis> second)
    : First_(std::move(first)),
      Second_(std::move(second))
{}

ChainedAliasAnalysis::~ChainedAliasAnalysis() noexcept = default;

AliasAnalysis::AliasQueryResponse
ChainedAliasAnalysis::Query(
    const rvsdg::Output & p1,
    size_t s1,
    const rvsdg::Output & p2,
    size_t s2)
{
  const auto firstResponse = First_->Query(p1, s1, p2, s2);
  if (firstResponse == MayAlias)
    return Second_->Query(p1, s1, p2, s2);

  // When building with asserts, always query the second analysis and double check
  JLM_ASSERT(AreAliasResponsesCompatible(firstResponse, Second_->Query(p1, s1, p2, s2)));
  return firstResponse;
}

std::string
ChainedAliasAnalysis::ToString() const
{
  return util::strfmt("ChainedAA(", First_->ToString(), ",", Second_->ToString(), ")");
}

/**
 * Class representing the input to an alias query, to be used as a key in hash maps.
 */
class AliasAnalysisCacheKey
{
public:
  AliasAnalysisCacheKey(
      const jlm::rvsdg::Output & p1,
      size_t s1,
      const jlm::rvsdg::Output & p2,
      size_t s2)
  {
    p1_ = &p1;
    s1_ = s1;
    p2_ = &p2;
    s2_ = s2;

    // Ensure the lowest address is in p1, to make comparisons easier
    if (p1_ > p2_)
    {
      std::swap(p1_, p2_);
      std::swap(s1_, s2_);
    }
  }

  [[nodiscard]] bool
  operator==(const AliasAnalysisCacheKey & other) const
  {
    return p1_ == other.p1_ && s1_ == other.s1_ && p2_ == other.p2_ && s2_ == other.s2_;
  }

  [[nodiscard]] size_t
  hash() const
  {
    return jlm::util::CombineHashes(
        std::hash<const jlm::rvsdg::Output *>{}(p1_),
        std::hash<size_t>{}(s1_),
        std::hash<const jlm::rvsdg::Output *>{}(p2_),
        std::hash<size_t>{}(s2_));
  }

private:
  const jlm::rvsdg::Output * p1_;
  size_t s1_;
  const jlm::rvsdg::Output * p2_;
  size_t s2_;
};

struct AliasAnalysisCache::AliasAnalysisCacheContext
{
  struct AliasAnalysisCacheKeyHash
  {
    std::size_t
    operator()(const AliasAnalysisCacheKey & key) const noexcept
    {
      return key.hash();
    }
  };

  std::unordered_map<AliasAnalysisCacheKey, AliasQueryResponse, AliasAnalysisCacheKeyHash> map;
};

AliasAnalysisCache::AliasAnalysisCache(std::shared_ptr<AliasAnalysis> aliasAnalysis)
    : aliasAnalysis_(std::move(aliasAnalysis))
{
  context_ = std::make_unique<AliasAnalysisCacheContext>();
}

AliasAnalysisCache::~AliasAnalysisCache() noexcept = default;

std::string
AliasAnalysisCache::ToString() const
{
  return util::strfmt("CachedAA(", aliasAnalysis_->ToString(), ")");
}

AliasAnalysis::AliasQueryResponse
AliasAnalysisCache::Query(const rvsdg::Output & p1, size_t s1, const rvsdg::Output & p2, size_t s2)
{
  AliasAnalysisCacheKey key(p1, s1, p2, s2);
  auto & map = context_->map;
  auto [it, inserted] = map.insert({ key, AliasQueryResponse::NoAlias });
  if (inserted)
  {
    // We did not have this query in cache, ask the underlying analysis
    auto response = aliasAnalysis_->Query(p1, s1, p2, s2);
    return it->second = response;
  }
  else
  {
    numCacheHits_++;
    return it->second;
  }
}

bool
IsPointerCompatible(const rvsdg::Output & value)
{
  return IsOrContains<PointerType>(*value.Type());
}

}
