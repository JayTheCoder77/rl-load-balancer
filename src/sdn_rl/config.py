import json
from pathlib import Path

class Config:
    def __init__(self, raw): self.raw=raw
    @classmethod
    def load(cls, path="configs/default.json"):
        return cls(json.loads(Path(path).read_text()))
