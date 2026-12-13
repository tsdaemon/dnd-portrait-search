from portrait_search.core.enums import DistanceType

# Chroma returns distances (lower is closer), retrievers expect similarities (higher is closer).
# Chroma defines both cosine and inner product distances as `1 - x`.
DISTANCE_TO_SIMILARITY = {
    DistanceType.COSINE: lambda x: 1 - x,
    DistanceType.EUCLIDEAN: lambda x: 1 / (1 + x),
    DistanceType.DOT_PRODUCT: lambda x: 1 - x,
}
