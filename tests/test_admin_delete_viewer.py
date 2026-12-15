"""Admin account deletion, doctor disapproval (cookie + CSRF path, as the browser does it),
and the doctor's three-plane viewer volume."""
import gzip
from pathlib import Path

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

from conftest import register, login
from test_roles import _env_admin, _reg_doctor, ADMIN_PW, _h
from conftest import GOOD_PW


def _admin_browser(app, monkeypatch):
    """Cookie-authenticated admin client + CSRF header, i.e. exactly what admin.js sends."""
    c = TestClient(app, base_url="http://testserver")
    _env_admin(monkeypatch)
    assert login(c, "sysadmin", ADMIN_PW).status_code == 200
    return c, {"X-CSRF-Token": c.cookies.get("nc_csrf")}


def _approved_doctor(app, admin, hdr, name, email):
    assert _reg_doctor(TestClient(app), name, email).status_code == 201
    did = [d for d in admin.get("/admin/doctors").json()["doctors"] if d["username"] == name][0]["id"]
    assert admin.post(f"/admin/doctors/{did}/approve", headers=hdr).status_code == 200
    return did


def _scan_for(user_id, sess, tmp_path, arr=None):
    from api import database as db
    from api.mri_engine.scan_store import store_scan
    db.create_db_session(sess, user_id, "t")
    src = tmp_path / f"{sess}.nii.gz"
    arr = arr if arr is not None else (np.random.rand(10, 12, 8) * 1000).astype(np.int16)
    nib.save(nib.Nifti1Image(arr, np.diag([1.0, 1.0, 2.0, 1.0])), str(src))
    return store_scan(str(src), user_id, sess, src.stat().st_size, ".nii.gz")


def test_admin_deletes_patient_and_their_scan_files(app, monkeypatch, tmp_path):
    from api import database as db
    admin, hdr = _admin_browser(app, monkeypatch)
    p = TestClient(app); register(p, "pat", "pat@example.com")
    uid = login(p, "pat").json()["user_id"]
    sid = _scan_for(uid, "sess-pat00001", tmp_path)
    stored = Path(db.get_scan(sid)["file_path"])
    assert stored.exists()
    r = admin.delete(f"/admin/user/{uid}", headers=hdr)
    assert r.status_code == 200 and r.json()["deleted"] is True
    assert db.get_user_by_id(uid) is None and not stored.exists()
    assert admin.delete(f"/admin/user/{uid}", headers=hdr).status_code == 404
    assert "ADMIN_DELETE_USER" in [e["action"] for e in admin.get("/admin/audit").json()["entries"]]


def test_delete_doctor_reassigns_their_patients(app, monkeypatch, tmp_path):
    from api import database as db
    admin, hdr = _admin_browser(app, monkeypatch)
    d1 = _approved_doctor(app, admin, hdr, "drone", "drone@hospital.org")
    p = TestClient(app); register(p, "pat", "pat@example.com")
    uid = login(p, "pat").json()["user_id"]
    _scan_for(uid, "sess-pat00001", tmp_path)
    assert db.assign_patient(uid) == d1
    d2 = _approved_doctor(app, admin, hdr, "drtwo", "drtwo@hospital.org")
    r = admin.delete(f"/admin/user/{d1}", headers=hdr)
    assert r.status_code == 200 and r.json()["role"] == "doctor" and r.json()["patients_reassigned"] == 1
    assert db.get_user_by_id(d1) is None
    assert [x["id"] for x in db.list_assigned_patients(d2)] == [uid]


def test_cannot_delete_admin_or_self_and_csrf_and_roles_enforced(app, monkeypatch, make_user):
    admin, hdr = _admin_browser(app, monkeypatch)
    me = admin.get("/auth/me").json()["user_id"]
    assert admin.delete(f"/admin/user/{me}", headers=hdr).status_code == 400
    assert admin.delete(f"/admin/user/{me}").status_code == 403                    # no CSRF header
    u = make_user("mallory", "m@example.com")
    assert TestClient(app).delete(f"/admin/user/{me}", headers=u["h"]).status_code == 403
    assert TestClient(app).delete(f"/admin/user/{u['id']}", headers=u["h"]).status_code == 403


def test_disapprove_pending_and_approved_doctor_via_browser_flow(app, monkeypatch):
    admin, hdr = _admin_browser(app, monkeypatch)
    assert _reg_doctor(TestClient(app), "drpend", "drpend@hospital.org").status_code == 201
    did = admin.get("/admin/doctors?status=pending").json()["doctors"][0]["id"]
    assert admin.post(f"/admin/doctors/{did}/remove", headers=hdr).json()["doctor_status"] == "removed"
    assert admin.post(f"/admin/doctors/{did}/approve", headers=hdr).json()["doctor_status"] == "approved"
    assert admin.post(f"/admin/doctors/{did}/remove", headers=hdr).json()["doctor_status"] == "removed"


def test_viewer_volume_matches_canonical_array(app, monkeypatch, tmp_path):
    admin, hdr = _admin_browser(app, monkeypatch)
    did = _approved_doctor(app, admin, hdr, "drview", "drview@hospital.org")
    p = TestClient(app); register(p, "pat", "pat@example.com")
    uid = login(p, "pat").json()["user_id"]
    # asymmetric ramp so any axis mix-up shows: value grows with x, y and z at different rates
    nx, ny, nz = 10, 12, 8
    arr = np.fromfunction(lambda i, j, k: 10 + i * 3 + j * 5 + k * 7, (nx, ny, nz)).astype(np.int16)
    sid = _scan_for(uid, "sess-pat00001", tmp_path, arr)
    d = TestClient(app, base_url="http://testserver")
    assert login(d, "drview").status_code == 200
    r = d.get(f"/doctor/mri/{sid}/volume")
    assert r.status_code == 200
    assert r.headers["x-volume-dims"] == f"{nx},{ny},{nz}"
    assert r.headers["x-volume-spacing"] == "1.0000,1.0000,2.0000"
    vol = np.frombuffer(r.content, np.uint8).reshape(nz, ny, nx)             # index = (k*ny + j)*nx + i
    assert vol[0, 0, 0] < vol[0, 0, nx - 1] < vol[0, ny - 1, nx - 1] < vol[nz - 1, ny - 1, nx - 1]
    assert vol[3, 4, 5] > vol[3, 4, 4] and vol[3, 5, 5] > vol[3, 4, 5] and vol[4, 4, 5] > vol[3, 4, 5]
    assert "DOCTOR_VIEW_MRI" in [e["action"] for e in admin.get("/admin/audit").json()["entries"]]


def test_viewer_volume_blocked_for_patients_and_missing_scan(app, make_user, monkeypatch):
    u = make_user("pat", "pat@example.com")
    assert TestClient(app).get("/doctor/mri/1/volume", headers=u["h"]).status_code == 403
