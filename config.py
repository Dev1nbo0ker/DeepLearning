from dataclasses import asdict, dataclass
from pathlib import Path


CLASS_NAMES = ("baihe", "dangshen", "gouqi", "huaihua", "jinyinhua")
CLASS_NAMES_ZH = {
    "baihe": "百合",
    "dangshen": "党参",
    "gouqi": "枸杞",
    "huaihua": "槐花",
    "jinyinhua": "金银花",
}


def default_data_dir() -> Path:
    for candidate in (Path("cnn_images"), Path("cnn图片")):
        if candidate.exists():
            return candidate
    return Path("cnn_images")


@dataclass
class ExperimentConfig:
    data_dir: str = str(default_data_dir())
    output_dir: str = "outputs/experiment"
    image_size: int = 128
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    validation_fraction: float = 0.2
    patience: int = 10
    seed: int = 42
    num_workers: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
