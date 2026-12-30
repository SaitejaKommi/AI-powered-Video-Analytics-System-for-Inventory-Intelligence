import pytest
from fastapi.testclient import TestClient

from src.pipeline import Pipeline
from src.utils.config import load_config
from src.utils.database import InventoryDatabase
from src.web.auth import Auth
from src.web.server import create_app

EMAIL, PASSWORD = "owner@example.com", "a long test phrase"
JS = {"X-Shop": "1"}


@pytest.fixture
def db(tmp_path):
    return InventoryDatabase(str(tmp_path / "t.db"))


@pytest.fixture
def app(db):
    Auth(db).set_login(EMAIL, PASSWORD)
    return create_app(Pipeline(load_config(), detector=object(), db=db, notifier=object()))


@pytest.fixture
def client(app):
    client = TestClient(app, headers=JS)
    assert client.post("/api/login", json={"email": " Owner@Example.com ", "password": PASSWORD}).status_code == 200
    return client


def test_everything_but_the_login_needs_a_session(app):
    stranger = TestClient(app, headers=JS)
    checked = 0
    for route in app.routes:
        if route.path.startswith("/api/") and route.path not in ("/api/login", "/api/logout"):
            (method,) = route.methods
            answer = stranger.request(method, route.path.replace("{slip_id}", "1"), json={})
            assert answer.status_code == 401, route.path
            checked += 1
    assert checked >= 15
    assert stranger.get("/").status_code == 200  # the sign-in page itself


def test_wrong_logins_are_refused_and_slowed_down(app, client):
    guesser = TestClient(app, headers=JS)
    for body in [{"email": EMAIL, "password": "wrong"}] * 4 + [{"email": "x@example.com", "password": PASSWORD}]:
        assert guesser.post("/api/login", json=body).status_code == 401
    assert guesser.post("/api/login", json={"email": EMAIL, "password": PASSWORD}).status_code == 429
    assert client.get("/api/state").status_code == 200  # the owner's phone stays signed in


def test_no_login_set_means_nobody_gets_in(db):
    app = create_app(Pipeline(load_config(), detector=object(), db=db, notifier=object()))
    assert TestClient(app, headers=JS).post("/api/login", json={"email": "", "password": ""}).status_code == 401


def test_sign_out_and_password_change_end_sessions(app, db, client):
    cookie = client.cookies["shop_session"]
    assert cookie not in db.get_setting("sessions") and PASSWORD not in db.get_setting("login")
    client.post("/api/logout", json={})
    assert TestClient(app, headers={**JS, "Cookie": f"shop_session={cookie}"}).get("/api/state").status_code == 401
    client.post("/api/login", json={"email": EMAIL, "password": PASSWORD})
    assert client.get("/api/state").status_code == 200
    Auth(db).set_login(EMAIL, "another long phrase")
    assert client.get("/api/state").status_code == 401


def test_weak_login_is_refused(db):
    for email, password in ((EMAIL, "short"), ("nomail", PASSWORD)):
        with pytest.raises(ValueError):
            Auth(db).set_login(email, password)


def test_other_websites_cannot_send_changes(client):
    assert client.post("/api/brands", json={"brand": "A", "bags": 1}, headers={"X-Shop": ""}).status_code == 403


def test_a_day_in_the_shop(client, db):
    post = lambda path, **body: client.post(f"/api/{path}", json=body)
    assert post("brands", brand="UltraTech", bags=200).status_code == 200
    assert post("brands", brand="Maha", bags=90).status_code == 200
    assert "already" in post("brands", brand="maha", bags=1).json()["detail"]
    assert "Only 90" in post("orders", kind="SALE", party="Ravi", lines={"Maha": 91}).json()["detail"]
    assert post("orders", kind="SALE", party="Ravi", lines={"UltraTech": 10, "Maha": 0}).status_code == 200
    for i in range(12):
        db.record_movement(i, "OUT")
    state = client.get("/api/state").json()
    assert (state["total"], state["open"]["seen"], state["open"]["billed"]) == (278, 12, 10)
    assert post(f"orders/{state['open']['id']}/finish").status_code == 200

    for i in range(3):
        db.record_movement(i, "OUT")
    state = client.get("/api/state").json()
    assert state["unnamed"] == {"out": 3, "in": 0} and state["difference"] == 2
    load = next(x for x in state["loads"] if x["status"] == "UNNAMED")
    assert post("loads/name", ids=load["ids"], party="Kumar", lines={"Maha": 3}).status_code == 200
    assert "already" in post("loads/name", ids=load["ids"], party="Kumar", lines={"Maha": 3}).json()["detail"]

    edit = dict(brand="Maha", limit=90, expected=87)
    assert post("brands/edit", bags=86, reason="Damaged bags", **edit).status_code == 200
    assert post("brands/edit", bags=80, reason="Damaged bags", **edit).status_code == 400  # stale page
    state = client.get("/api/state").json()
    assert state["sold"] == 13 and [b["low"] for b in state["brands"]] == [True, False]
    sales = client.get(f"/api/sales?day={state['today']}").json()
    assert len(sales["week"]) == 7 and sales["week"][-1] == {"day": state["today"], "sold": 13}
    assert client.get("/api/corrections").json()[0]["change"] == -1
    assert "Ravi" in client.get("/api/orders.csv").text
    assert post("brands", brand="X", bags=-1).status_code == 422
    assert client.get("/api/sales?day=x").status_code == 422


def test_moving_the_line(client):
    assert client.get("/health").status_code == 204
    good = {"line": [0.1, 0.6, 0.9, 0.6], "in_direction": "up"}
    assert client.post("/api/line", json=good).status_code == 200
    assert client.get("/api/line").json() == good and client.get("/api/state").json()["camera"]["line_drawn"]
    assert client.post("/api/line", json={**good, "in_direction": "left"}).status_code == 400
    assert client.post("/api/line", json={**good, "line": [0, 0, 2, 1]}).status_code == 422
