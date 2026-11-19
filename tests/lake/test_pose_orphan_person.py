"""A pose-only 'person' box (person-only keypoint model, no stored person) is a hypothesis: it needs the primary detector to agree."""
import numpy as np
import pytest

from vitasense.lake import labels as L
from vitasense.lake.data_lake import SemanticVideoDataLake as DL


class _T:                      # torch-tensor-like: .cpu().numpy()
    def __init__(self, a): self.a = np.asarray(a, dtype=float)
    def cpu(self): return self
    def numpy(self): return self.a
    def __getitem__(self, i): return _T(self.a[i])
    def __float__(self): return float(self.a)
    def __int__(self): return int(self.a)


class _Box:
    def __init__(self, xyxy, cls, conf): self.xyxy, self.cls, self.conf = _T([xyxy]), _T([cls]), _T([conf])


class _Det:
    names = {0: "person", 16: "dog", 39: "bottle"}

    def __init__(self, boxes): self.boxes = boxes

    def __call__(self, crop, **k):
        class R: pass
        r = R(); r.boxes = self.boxes
        return [r]


class _Lake:
    _active_persons = staticmethod(DL._active_persons)
    _box_iou = staticmethod(DL._box_iou)
    _box_cover = staticmethod(DL._box_cover)

    def __init__(self, boxes): self.detector = _Det(boxes)


FRAME = np.zeros((400, 600, 3), np.uint8)
PB = [200.0, 100.0, 300.0, 300.0]      # pose box; its centre in the padded crop is ~ (60, 80)... crop-relative boxes below cover it


def _ok(boxes, animal_index=()):
    return DL._pose_box_is_person(_Lake(boxes), PB, FRAME, 5.0, list(animal_index), 600, 400)


CENTRE = [20, 20, 140, 180]            # covers the middle of the padded crop


def test_crop_person_is_accepted():
    assert _ok([_Box(CENTRE, 0, 0.7)])


def test_crop_dog_is_rejected():
    assert not _ok([_Box(CENTRE, 16, 0.8)])


def test_no_detection_is_rejected():
    """Clutter (plant, bag, dark door): the pose model says person, nothing else agrees."""
    assert not _ok([])


def test_non_person_non_animal_is_rejected():
    assert not _ok([_Box(CENTRE, 39, 0.9)])


def test_weak_person_below_floor_is_rejected():
    assert not _ok([_Box(CENTRE, 0, L.pose_orphan_person_conf() - 0.05)])


def test_animal_beating_person_is_rejected():
    assert not _ok([_Box(CENTRE, 0, 0.5), _Box(CENTRE, 16, 0.6)])


def test_person_at_crop_edge_does_not_count():
    assert not _ok([_Box([0, 0, 10, 10], 0, 0.9)])


def test_stored_animal_tracklet_vetoes_even_when_crop_says_person():
    dog_row = {"key": (1, 0.0), "start": 0.0, "end": 10.0, "tl": [(0.0, 10.0, [0.30, 0.25, 0.52, 0.80])]}
    assert not _ok([_Box(CENTRE, 0, 0.9)], animal_index=[dog_row])
