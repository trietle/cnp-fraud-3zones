"""Test-set access control."""

from __future__ import annotations

import json
import time
from pathlib import Path


class TestAccessError(PermissionError):
    __test__ = False


class TestGate:
    """Test labels are only available with final_eval=True and a frozen selection record."""

    __test__ = False

    def __init__(self, frozen_path: Path | None, final_eval: bool, log_path: Path):
        self.frozen_path, self.final_eval, self.log_path = frozen_path, final_eval, Path(log_path)

    def open(self, who: str) -> dict:
        if not self.final_eval:
            raise TestAccessError("final_eval is false. Test data is locked.")
        if self.frozen_path is None or not Path(self.frozen_path).exists():
            raise TestAccessError("No frozen selection record. Run the select stage first.")
        record = json.loads(Path(self.frozen_path).read_text())
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a") as f:
            f.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{who}\t{self.frozen_path}\n")
        return record
