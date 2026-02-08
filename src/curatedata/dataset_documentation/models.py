from dataclasses import dataclass

@dataclass()
class DatacardInfo:
    general_statistics: str
    complexity_statistics: str
    feature_statistics: str
    missing_count_per_feature: str
    imputation_methods: str
    method_comparison: str
