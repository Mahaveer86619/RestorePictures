import numpy as np

from restorepictures.analysis import subject


def test_specks_are_not_treated_as_faces(monkeypatch):
    """A 0.5 confidence floor finds faces in sky; a face model would invent one there."""
    image = np.zeros((1200, 1700, 3), np.uint8)

    class FakeDetector:
        def setInputSize(self, _):
            pass

        def detect(self, _):
            return None, np.array([
                [1070, 585, 38, 48, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.8],
                [970, 78, 8, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.6],
            ], dtype=np.float32)

    monkeypatch.setattr(subject, "model_path", lambda download=True: "fake")
    monkeypatch.setattr(subject.cv2.FaceDetectorYN, "create", lambda *a, **k: FakeDetector())

    boxes = subject.find_faces(image)
    assert len(boxes) == 1, "the 8x10 speck should have been rejected"
    assert boxes[0][2] - boxes[0][0] == 38


def test_blend_mask_is_empty_without_faces(monkeypatch):
    monkeypatch.setattr(subject, "find_faces", lambda *a, **k: [])
    mask = subject.face_blend_mask(np.zeros((200, 200, 3), np.uint8))
    assert mask.shape == (200, 200)
    assert not mask.any()


def test_blend_mask_covers_the_face_and_fades_outward(monkeypatch):
    monkeypatch.setattr(subject, "find_faces", lambda *a, **k: [(80, 80, 140, 150)])
    mask = subject.face_blend_mask(np.zeros((400, 400, 3), np.uint8))

    assert mask[115, 110] > 0.9, "centre of the face should be fully taken"
    assert mask[5, 5] < 0.05, "far corner should be untouched"
    assert 0.0 < float(mask.mean()) < 0.5


def test_no_face_model_means_no_protection(tmp_path, monkeypatch):
    monkeypatch.setattr(subject, "model_path", lambda download=True: None)
    assert subject.find_faces(np.zeros((100, 100, 3), np.uint8)) == []
    assert not subject.protect_mask(np.zeros((100, 100, 3), np.uint8)).any()
