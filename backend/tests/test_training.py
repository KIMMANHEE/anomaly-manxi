"""학습 콘솔(/api/train) 테스트 — dev(torch 미설치) 기준.

실제 학습은 GPU PC에서만 돌므로 여기선 가용성 게이트·상태·데이터셋 조회·경로 보안만 검증한다.
"""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.training import manager, training_unavailable_reason

client = TestClient(app)


def test_training_unavailable_in_dev():
    # dev엔 torch 없음 → 미가용 사유, 매니저는 idle
    assert training_unavailable_reason() == "torch 미설치"
    assert manager.status()["state"] == "idle"


def test_status_endpoint_shape():
    body = client.get("/api/train/status").json()
    for key in ("state", "engine", "step", "total", "progress", "metrics", "available", "unavailable_reason"):
        assert key in body
    assert body["available"] is False  # dev
    assert body["engine"] == "efficient_ad"  # 기본 엔진


def test_sam2refiner_start_rejected_in_dev():
    # SAM2Refiner 엔진도 스키마 검증을 통과하고 매니저에서 torch 미설치로 거부돼야 한다.
    r = client.post(
        "/api/train/start",
        json={
            "engine": "sam2_refiner",
            "out": "models/sr.pt",
            "image_dir": "datasets/x/images",
            "mask_dir": "datasets/x/masks",
            "epochs": 5,
        },
    )
    assert r.status_code == 409
    assert "torch" in r.json()["detail"]


def test_start_rejected_in_dev():
    r = client.post(
        "/api/train/start",
        json={"normal_dir": "datasets/x/train/good", "out": "models/x.pt"},
    )
    assert r.status_code == 409
    assert "torch" in r.json()["detail"]


def test_pause_resume_stop_are_noops_when_idle():
    for ep in ("pause", "resume", "stop"):
        r = client.post(f"/api/train/{ep}")
        assert r.status_code == 200
        assert r.json()["state"] in {"idle", "stopped"}


def test_apply_without_model_is_400():
    manager.out_path = None
    r = client.post("/api/train/apply")
    assert r.status_code == 400


def test_datasets_listing_and_thumbnails(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAIN_DATASET_ROOT", str(tmp_path))
    good = tmp_path / "item" / "train" / "good"
    good.mkdir(parents=True)
    arr = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype("uint8")
    Image.fromarray(arr).save(good / "a.png")

    # 루트: 하위 폴더 'item'
    root = client.get("/api/train/datasets", params={"path": ""}).json()
    assert root["exists"] is True and "item" in root["dirs"]

    # good 폴더: 이미지 1장 + 썸네일
    leaf = client.get("/api/train/datasets", params={"path": "item/train/good"}).json()
    assert leaf["image_count"] == 1
    assert len(leaf["thumbnails"]) == 1
    assert leaf["thumbnails"][0].startswith("data:image/png;base64,")


def test_datasets_path_escape_blocked(monkeypatch, tmp_path):
    monkeypatch.setenv("TRAIN_DATASET_ROOT", str(tmp_path))
    r = client.get("/api/train/datasets", params={"path": "../../etc"})
    assert r.status_code == 400
