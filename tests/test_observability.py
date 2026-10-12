import httpx
from conftest import competition
from test_inference import request

from chess_arena.api import gateway_app
from chess_arena.inference import Gateway


async def test_validation_errors_log_reasons_without_credentials_or_input_values(arena, caplog):
    _, _, _, claim = competition(arena)
    gateway = Gateway(arena)
    token = claim["credentials"][claim["game"]["white"]]
    app = gateway_app(arena, gateway)
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
            response = await client.post("/v1/inference", headers={"Authorization": "Bearer " + token}, json=request(claim["game"]).model_dump() | {"model": "private-input-must-not-be-logged"})
        assert response.status_code == 422
        assert "status=422" in caplog.text and "extra_forbidden" in caplog.text
        assert token not in caplog.text and "private-input-must-not-be-logged" not in caplog.text
        assert not gateway.outstanding
    finally:
        await gateway.close()
