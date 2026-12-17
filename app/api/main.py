"""API FastAPI cho giao diện React song song: `uvicorn app.api.main:app --host 127.0.0.1 --port 8600`. Có `web/dist` (đã build)
thì phục vụ luôn giao diện React tại http://127.0.0.1:8600/, không cần Node.

Chỉ bọc lại các hàm của `app/ui/*` (data, scenario, monitor, export, basic, assistant, jev_live); không viết lại logic DSS. Chạy MỘT giao diện
(Streamlit hoặc React) tại một thời điểm vì DuckDB chỉ cho một tiến trình ghi.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.staticfiles import StaticFiles

from app.api import errors, routes_assistant, routes_core, routes_eval, routes_monitor, routes_rec, routes_scenario
from app.config import ROOT

HOSTS = ["127.0.0.1", "localhost"]
ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

app = FastAPI(title="DSS VN30 API", version="0.1.0", docs_url="/api/docs", openapi_url="/api/openapi.json", redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["GET", "POST"], allow_headers=["Content-Type"],
                   expose_headers=["Content-Disposition"])


app.add_middleware(TrustedHostMiddleware, allowed_hosts=HOSTS)
errors.install(app)
for r in (routes_core.router, routes_scenario.router, routes_rec.router, routes_eval.router, routes_monitor.router,
          routes_assistant.router):
    app.include_router(r, prefix="/api")


@app.get("/api/health")
def health():
    """Kiểm tra tiến trình sống (không chạm DB)."""
    return {"ok": True}


class SpaFiles(StaticFiles):
    """Giao diện React đã build (`web/dist`): file có thật → trả file; đường dẫn trang của react-router → index.html.
    Chống thoát thư mục do StaticFiles đảm nhận. Đường dẫn `api/...` không có route → 404 JSON như trước (không trả index.html)."""

    async def get_response(self, path, scope):
        if path.replace("\\", "/").split("/", 1)[0] == "api":
            raise StarletteHTTPException(status_code=404)
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as e:
            if e.status_code != 404:
                raise
            return await super().get_response("index.html", scope)


def mount_web(api, dist):
    """Gắn giao diện React đã build tại `/` (sau mọi route `/api`) nếu thư mục `dist` có index.html; trả True nếu đã gắn."""
    if not (Path(dist) / "index.html").is_file():
        return False
    api.mount("/", SpaFiles(directory=dist, html=True), name="web")
    return True


mount_web(app, ROOT / "web" / "dist")
