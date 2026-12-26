"""Unit tests for server contract management and buttress.toml disk persistence."""

from __future__ import annotations

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]
import json
from pathlib import Path

import pytest

from buttress.api.project import Project
from buttress.server.api.handlers import register_api_routes
from buttress.server.router import Request, Response, Router


@pytest.fixture
def temp_project(tmp_path: Path) -> Project:
    cfg_file = tmp_path / "buttress.toml"
    cfg_file.write_text("""
source_roots = ["src"]
project_packages = ["app"]

[[contracts]]
name = "InitialContract"
type = "forbidden"
source_modules = ["app.presentation"]
forbidden_modules = ["app.data"]
severity = "error"
""")
    return Project.open(root=tmp_path, config=cfg_file)


class TestServerContractPersistence:
    """Validate that API contract endpoints mutate and atomically persist to buttress.toml."""

    def test_post_contract_persists_to_disk(self, temp_project: Project, tmp_path: Path) -> None:
        router = Router()
        register_api_routes(router, temp_project)

        req_body = {
            "name": "NewLayersContract",
            "type": "layers",
            "layers": ["presentation", "domain", "data"],
            "containers": ["app"],
            "closed": True,
            "severity": "error",
            "description": "Enforce strict layered architecture",
        }

        req_bytes = json.dumps(req_body).encode("utf-8")
        req = Request(
            method="POST",
            path="/api/v1/contracts",
            query_params={},
            headers={"Content-Type": "application/json"},
            body_bytes=req_bytes,
            path_params={},
        )
        res = router.dispatch(req)
        assert res.status_code == 201

        # Check in-memory configuration
        names = [c["name"] for c in temp_project.config.contracts]
        assert "NewLayersContract" in names

        # Check real on-disk TOML file
        cfg_file = tmp_path / "buttress.toml"
        assert cfg_file.is_file()
        on_disk_data = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        disk_contracts = on_disk_data.get("contracts", [])
        disk_names = [c["name"] for c in disk_contracts]
        assert "NewLayersContract" in disk_names

        saved_contract = next(c for c in disk_contracts if c["name"] == "NewLayersContract")
        assert saved_contract["layers"] == ["presentation", "domain", "data"]
        assert saved_contract["closed"] is True
        assert saved_contract["containers"] == ["app"]

    def test_delete_contract_persists_to_disk(self, temp_project: Project, tmp_path: Path) -> None:
        router = Router()
        register_api_routes(router, temp_project)

        req = Request(
            method="DELETE",
            path="/api/v1/contracts/InitialContract",
            query_params={},
            headers={},
            body_bytes=b"",
            path_params={},
        )
        res = router.dispatch(req)
        assert res.status_code == 200

        # Check in-memory
        names = [c["name"] for c in temp_project.config.contracts]
        assert "InitialContract" not in names

        # Check on-disk TOML file
        cfg_file = tmp_path / "buttress.toml"
        on_disk_data = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
        disk_contracts = on_disk_data.get("contracts", [])
        disk_names = [c["name"] for c in disk_contracts]
        assert "InitialContract" not in disk_names


def _dispatch_contract(
    project: Project,
    method: str,
    path: str,
    body: dict[str, object] | None = None,
) -> Response:
    router = Router()
    register_api_routes(router, project)
    return router.dispatch(
        Request(
            method=method,
            path=path,
            query_params={},
            headers={"Content-Type": "application/json"},
            body_bytes=json.dumps(body or {}).encode("utf-8"),
            path_params={},
        )
    )


def _disk_contract(tmp_path: Path, name: str) -> dict[str, object]:
    data = tomllib.loads((tmp_path / "buttress.toml").read_text(encoding="utf-8"))
    return next(c for c in data["contracts"] if c["name"] == name)


class TestAdvancedLayersContractPersistence:
    """Advanced layers/ignore fields round-trip through the contract API and TOML."""

    def test_dimensions_only_contract_round_trip_and_clearing(
        self, temp_project: Project, tmp_path: Path
    ) -> None:
        payload: dict[str, object] = {
            "name": "AdvancedLayers",
            "type": "layers",
            "severity": "error",
            "description": "Multi-dimensional layering",
            "containers": ["app"],
            "optional_layers": ["web"],
            "exhaustive": True,
            "exhaustive_ignores": ["legacy", "app.generated.*"],
            "dimensions": [
                {
                    "name": "technical",
                    "layers": ["web", ["services", "workers"], "domain"],
                    "containers": ["app"],
                    "optional_layers": ["web"],
                    "exhaustive": True,
                    "exhaustive_ignores": ["legacy"],
                    "closed": True,
                },
                {
                    "name": "domain",
                    "layers": ["billing", "identity"],
                },
            ],
            "ignore_imports": ["app.legacy -> app.db", "app.generated.*"],
            "unmatched_ignore_severity": "hint",
        }
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 201

        saved = _disk_contract(tmp_path, "AdvancedLayers")
        assert "layers" not in saved
        assert saved["dimensions"] == payload["dimensions"]
        assert saved["optional_layers"] == ["web"]
        assert saved["exhaustive_ignores"] == ["legacy", "app.generated.*"]
        assert saved["ignore_imports"] == payload["ignore_imports"]
        assert saved["unmatched_ignore_severity"] == "hint"

        # Reload from disk and confirm the API returns the same advanced values.
        reloaded = Project.open(root=tmp_path, config=tmp_path / "buttress.toml")
        get_res = _dispatch_contract(reloaded, "GET", "/api/v1/contracts/AdvancedLayers")
        assert get_res.status_code == 200
        returned = json.loads(get_res.body)
        assert returned["dimensions"] == payload["dimensions"]
        assert "layers" not in returned

        # Clearing optional fields removes them instead of writing empty arrays.
        cleared: dict[str, object] = {
            "name": "AdvancedLayers",
            "type": "layers",
            "severity": "error",
            "description": "Plain layering again",
            "layers": ["web", "domain"],
        }
        put_res = _dispatch_contract(
            reloaded, "PUT", "/api/v1/contracts/AdvancedLayers", cleared
        )
        assert put_res.status_code == 200
        saved_after_clear = _disk_contract(tmp_path, "AdvancedLayers")
        assert saved_after_clear["layers"] == ["web", "domain"]
        for field in (
            "containers",
            "optional_layers",
            "exhaustive",
            "exhaustive_ignores",
            "dimensions",
            "ignore_imports",
            "unmatched_ignore_severity",
        ):
            assert field not in saved_after_clear

    def test_dict_dimensions_and_ignore_fields_on_forbidden(
        self, temp_project: Project, tmp_path: Path
    ) -> None:
        payload: dict[str, object] = {
            "name": "DictDimensions",
            "type": "layers",
            "severity": "warning",
            "dimensions": {
                "technical": ["web", "domain"],
                "domain": {
                    "layers": ["billing", "identity"],
                    "optional_layers": ["billing"],
                    "exhaustive_ignores": ["shared.*"],
                },
            },
        }
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 201
        saved = _disk_contract(tmp_path, "DictDimensions")
        assert saved["dimensions"] == payload["dimensions"]
        assert "layers" not in saved

        forbidden: dict[str, object] = {
            "name": "ForbiddenWithIgnores",
            "type": "forbidden",
            "severity": "error",
            "source_modules": ["app.domain"],
            "forbidden_modules": ["app.web"],
            "ignore_imports": ["app.domain.legacy -> app.web.schemas"],
            "unmatched_ignore_severity": "error",
        }
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", forbidden)
        assert res.status_code == 201
        saved_forbidden = _disk_contract(tmp_path, "ForbiddenWithIgnores")
        assert saved_forbidden["ignore_imports"] == forbidden["ignore_imports"]
        assert saved_forbidden["unmatched_ignore_severity"] == "error"

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "name": "EmptyDimensionName",
                "type": "layers",
                "dimensions": [{"name": "", "layers": ["web", "domain"]}],
            },
            {
                "name": "DuplicateDimension",
                "type": "layers",
                "dimensions": [
                    {"name": "technical", "layers": ["web", "domain"]},
                    {"name": "technical", "layers": ["api", "core"]},
                ],
            },
            {
                "name": "ShortDimension",
                "type": "layers",
                "dimensions": [{"name": "technical", "layers": ["web"]}],
            },
            {
                "name": "DuplicateLayers",
                "type": "layers",
                "layers": ["web", "web"],
            },
            {
                "name": "DuplicateOptional",
                "type": "layers",
                "layers": ["web", "domain"],
                "optional_layers": ["web", "web"],
            },
            {
                "name": "BlankExhaustiveIgnore",
                "type": "layers",
                "layers": ["web", "domain"],
                "exhaustive_ignores": [""],
            },
            {
                "name": "InvalidIgnore",
                "type": "layers",
                "layers": ["web", "domain"],
                "ignore_imports": ["app.web ->"],
            },
            {
                "name": "InvalidUnmatchedSeverity",
                "type": "layers",
                "layers": ["web", "domain"],
                "ignore_imports": ["app.web -> app.db"],
                "unmatched_ignore_severity": "fatal",
            },
        ],
    )
    def test_invalid_advanced_contracts_are_rejected(
        self, temp_project: Project, payload: dict[str, object]
    ) -> None:
        res = _dispatch_contract(temp_project, "POST", "/api/v1/contracts", payload)
        assert res.status_code == 400
        assert payload["name"] not in [c["name"] for c in temp_project.config.contracts]
