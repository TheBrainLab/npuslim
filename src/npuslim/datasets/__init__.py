from npuslim.core import DatasetRegistry

DatasetRegistry.register_lazy("C4", ".c4_dataset", "C4Dataset")
DatasetRegistry.register_lazy("Text", ".text_dataset", ["TextDataset", "text"])
DatasetRegistry.register_lazy(
    "MixedDomain", ".mixed_domain_dataset", ["MixedDomainDataset", "Mixed", "mixed"]
)
DatasetRegistry.register_lazy(
    "MixedImageText", ".mixed_image_text_dataset",
    ["MixedImageTextDataset", "ImageTextMixed", "MixedVLM"],
)
