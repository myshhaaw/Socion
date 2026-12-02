from pathlib import Path
import pytest
from src.research.lock_wheelhouse import build


def test_wheelhouse_lock_hashes_and_duplicate_guard(tmp_path):
 (tmp_path/'example_pkg-1.0-py3-none-any.whl').write_bytes(b'example')
 lock=build(tmp_path)
 assert 'example-pkg==1.0 --hash=sha256:' in lock
 (tmp_path/'example_pkg-2.0-py3-none-any.whl').write_bytes(b'other')
 with pytest.raises(ValueError,match='Duplicate'): build(tmp_path)
