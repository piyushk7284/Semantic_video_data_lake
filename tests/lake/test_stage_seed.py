"""A video ingested before stage tracking has no stage record. Recording a secondary pass on it must not turn it into 'primary not done'
(the next scan would re-ingest the whole video and duplicate every row)."""
import json
from vitasense.lake.data_lake import SemanticVideoDataLake as L


class _Fake:
    LEGACY_SECONDARY = L.LEGACY_SECONDARY
    ALL_SECONDARY = L.ALL_SECONDARY
    import threading
    _state_lock = threading.Lock()

    def __init__(self, tmp, done=True):
        self.db_path = str(tmp)
        self._done = done

    _state_file = L._state_file
    _load_state = L._load_state
    _set_stage = L._set_stage
    get_stage = L.get_stage

    def table_exists(self):
        return True

    def get_max_indexed_timestamp(self, video_path=None):
        return 130.0 if self._done else 0.0


def test_seed_from_rows_when_no_record(tmp_path):
    lk = _Fake(tmp_path)
    lk._set_stage("a.mp4", add_secondary=["pets"], seed_path="/x/a.mp4")
    st = json.loads((tmp_path / "_ingest_state.json").read_text())["a.mp4"]
    assert st["primary"] is True and st["primary_done_sec"] == 130.0
    assert {"pets", "weapon", "pose"} <= set(st["secondary"])


def test_existing_record_is_not_overwritten(tmp_path):
    lk = _Fake(tmp_path)
    lk._set_stage("a.mp4", primary=False, duration=10)
    lk._set_stage("a.mp4", add_secondary=["pets"], seed_path="/x/a.mp4")
    st = json.loads((tmp_path / "_ingest_state.json").read_text())["a.mp4"]
    assert st["primary"] is False and st["secondary"] == ["pets"]


def test_pets_not_inferred_for_legacy_videos(tmp_path):
    st = _Fake(tmp_path).get_stage("/x/a.mp4", duration=130.0)
    assert "pets" not in st["secondary"] and "pose" in st["secondary"]
