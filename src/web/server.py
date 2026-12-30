import csv
import io
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.web.auth import SESSION_DAYS, Auth

STATIC = Path(__file__).parent / "static"
COOKIE = "shop_session"

Bags = Annotated[int, Field(ge=0, le=1_000_000)]
Name = Annotated[str, Field(max_length=100)]
Lines = dict[Name, Bags]


class Login(BaseModel):
    email: Annotated[str, Field(max_length=200)]
    password: Annotated[str, Field(max_length=200)]


class Order(BaseModel):
    kind: Literal["SALE", "DELIVERY"]
    party: Name
    lines: Lines


class NamedLoad(BaseModel):
    ids: Annotated[list[int], Field(min_length=1, max_length=5000)]
    party: Name
    lines: Lines


class LoadIds(BaseModel):
    ids: Annotated[list[int], Field(min_length=1, max_length=5000)]


class NewBrand(BaseModel):
    brand: Name
    bags: Bags


class BrandEdit(BaseModel):
    brand: Name
    limit: Bags
    bags: Bags
    expected: int
    reason: Name = ""


class Count(BaseModel):
    lines: Lines


class Line(BaseModel):
    line: Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=4, max_length=4)]
    in_direction: Literal["left", "right", "up", "down"]


class CameraMode(BaseModel):
    mode: Literal["off", "always", "hours"]


def create_app(pipeline):
    """The owner's web page and its API. Everything except the login needs a session."""
    db, cfg = pipeline.db, pipeline.cfg
    auth = Auth(db)

    @asynccontextmanager
    async def lifespan(_):
        pipeline.run_schedule()
        yield
        pipeline.stop()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def owner(request: Request):
        if not auth.check(request.cookies.get(COOKIE)):
            raise HTTPException(401, "Please sign in")

    signed_in = [Depends(owner)]

    @app.middleware("http")
    async def protect(request, call_next):
        # Other websites cannot add this header, so they cannot act with the owner's cookie.
        if request.method != "GET" and request.headers.get("x-shop") != "1":
            response = JSONResponse({"detail": "Not allowed"}, 403)
        else:
            response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api") else "no-cache"
        return response

    @app.exception_handler(ValueError)
    async def bad_value(_, error):
        return JSONResponse({"detail": str(error)}, 400)

    @app.get("/health")
    def health():
        """For run.py. Says nothing about the shop."""
        return Response(status_code=503 if pipeline.frozen else 204)

    # --- sign in ---

    @app.post("/api/login")
    def login(body: Login, request: Request, response: Response):
        try:
            token = auth.login(body.email, body.password, request.client.host if request.client else "")
        except PermissionError as e:
            raise HTTPException(429, str(e))
        if token is None:
            raise HTTPException(401, "Wrong email or password")
        response.set_cookie(COOKIE, token, max_age=SESSION_DAYS * 86400, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https")
        return {}

    @app.post("/api/logout")
    def logout(request: Request, response: Response):
        auth.logout(request.cookies.get(COOKIE))
        response.delete_cookie(COOKIE)
        return {}

    # --- reading ---

    def loads(day=None):
        found = db.get_loads(day, cfg["counting"]["order_gap_minutes"])
        for load in found:
            if load["status"] != "UNNAMED":
                load["ids"] = []
        return found

    @app.get("/api/state", dependencies=signed_in)
    def state():
        today = {row["brand"]: row for row in db.get_day_summary()}
        limits = db.get_low_limits()
        low = {brand for brand, _, _ in db.get_low_stock()}
        out, came = db.get_unnamed()
        hours = cfg["alerts"]["business_hours"]
        return {
            "today": str(date.today()),
            "total": db.get_live_total(),
            "sold": sum(row["sold"] for row in today.values()),
            "came": sum(row["came"] for row in today.values()),
            "brands": [{"name": brand, "bags": n, "limit": limits.get(brand, 0), "low": brand in low,
                        "sold": today[brand]["sold"], "came": today[brand]["came"]}
                       for brand, n in db.get_stock().items()],
            "unnamed": {"out": out, "in": came},
            "difference": db.get_unexplained() - (out - came),
            "open": db.get_open_slip(),
            "loads": loads(),
            "alerts": [{"time": t, "kind": kind, "text": text} for t, kind, _, text in db.get_recent_alerts(10)],
            "camera": {"mode": pipeline.mode, "running": pipeline.running, "connected": pipeline.connected,
                       "resting": pipeline.resting, "error": bool(pipeline.error), "hours": hours,
                       "line_drawn": pipeline.line_drawn,
                       "slow": pipeline.connected and not pipeline.resting and 0.5 < pipeline.fps < 8},
        }

    @app.get("/api/loads", dependencies=signed_in)
    def loads_of(day: date):
        return loads(str(day))

    @app.get("/api/sales", dependencies=signed_in)
    def sales(day: date):
        return {"brands": db.get_day_summary(str(day)), "week": db.get_sold_by_day(str(day), 7),
                "unnamed": sum(db.get_unnamed())}

    @app.get("/api/corrections", dependencies=signed_in)
    def corrections():
        return [{"time": t, "brand": brand, "change": change, "why": why}
                for t, brand, change, why in db.get_corrections(30)]

    @app.get("/api/orders.csv", dependencies=signed_in)
    def orders_csv():
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["Order", "Time", "Type", "Name", "Bags", "Billed", "Camera", "Status"])
        for s in db.get_slips():
            writer.writerow([s["id"], s["opened_at"], s["kind"], s["party"],
                             ", ".join(f"{b} {n}" for b, n in s["lines"].items()), s["billed"], s["seen"], s["status"]])
        return Response(out.getvalue().encode("utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=orders.csv"})

    @app.get("/api/camera.jpg", dependencies=signed_in)
    def camera_picture(plain: bool = False):
        picture = pipeline.snapshot(plain)
        if picture is None:
            return Response(status_code=204)
        return Response(picture, media_type="image/jpeg")

    @app.get("/api/line", dependencies=signed_in)
    def line():
        return {"line": pipeline.line[0], "in_direction": pipeline.line[1]}

    # --- changing ---

    @app.post("/api/line", dependencies=signed_in)
    def move_line(body: Line):
        pipeline.set_line(body.line, body.in_direction)

    @app.post("/api/orders", dependencies=signed_in)
    def start_order(body: Order):
        if body.kind == "SALE":
            stock = db.get_stock()
            for brand, n in body.lines.items():
                if n > stock.get(brand, 0):
                    raise ValueError(f"Only {stock.get(brand, 0)} bags of {brand} are in stock")
        elif unknown := set(body.lines) - set(db.get_stock()):
            raise ValueError(f"Add {', '.join(sorted(unknown))} under Stock first")
        db.open_slip(body.kind, body.party, body.lines)

    @app.post("/api/orders/{slip_id}/finish", dependencies=signed_in)
    def finish_order(slip_id: int):
        db.finish_slip(slip_id)
        pipeline.tick()

    @app.post("/api/orders/{slip_id}/cancel", dependencies=signed_in)
    def cancel_order(slip_id: int):
        db.cancel_slip(slip_id)

    @app.post("/api/loads/name", dependencies=signed_in)
    def name_load(body: NamedLoad):
        if unknown := set(body.lines) - set(db.get_stock()):
            raise ValueError(f"Add {', '.join(sorted(unknown))} under Stock first")
        db.name_load(body.ids, body.party, body.lines)

    @app.post("/api/loads/mistake", dependencies=signed_in)
    def load_mistake(body: LoadIds):
        db.dismiss_load(body.ids)

    @app.post("/api/brands", dependencies=signed_in)
    def add_brand(body: NewBrand):
        db.add_brand(body.brand, body.bags)

    @app.post("/api/brands/edit", dependencies=signed_in)
    def edit_brand(body: BrandEdit):
        if body.bags != body.expected:
            db.set_brand_stock(body.brand, body.bags, body.reason, expected=body.expected)
        elif body.brand not in db.get_stock():
            raise ValueError(f"{body.brand} is not in the list")
        db.set_low_limits({body.brand: body.limit})

    @app.post("/api/count", dependencies=signed_in)
    def count(body: Count):
        return db.set_counted_stock(body.lines)

    @app.post("/api/camera", dependencies=signed_in)
    def camera(body: CameraMode):
        if body.mode == "hours" and not cfg["alerts"]["business_hours"]:
            raise ValueError("Set business_hours in config.yaml first")
        pipeline.set_mode(body.mode)

    @app.get("/")
    def page():
        return FileResponse(STATIC / "index.html")

    app.mount("/", StaticFiles(directory=STATIC))
    return app
