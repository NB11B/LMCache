from __future__ import annotations

from pathlib import Path


def main() -> None:
    project_root = Path.cwd()
    target = (
        project_root
        / ".venv-cu130/lib/python3.12/site-packages/vllm/v1/worker/gpu_worker.py"
    )
    if not target.exists():
        raise SystemExit(f"vLLM worker file not found: {target}")

    source = target.read_text()
    needle = """        if self.vllm_config.weight_transfer_config is not None:
            self.weight_transfer_engine = WeightTransferEngineFactory.create_engine(
                self.vllm_config.weight_transfer_config,
                self.vllm_config.parallel_config,
                self.model_runner.get_model(),
            )
"""

    insert = """        if self.vllm_config.kv_transfer_config is not None:
            kv_connector = self.vllm_config.kv_transfer_config.kv_connector
            if kv_connector == "LMCacheConnectorV1":
                from lmcache.integration.vllm.utils import ENGINE_NAME
                from lmcache.v1.compute.models.utils import VLLMModelTracker

                VLLMModelTracker.register_model(
                    ENGINE_NAME,
                    self.model_runner.get_model(),
                )

"""

    if insert in source:
        print(f"already patched: {target}")
        return
    if needle not in source:
        raise SystemExit(f"patch anchor not found in {target}")

    backup = target.with_suffix(target.suffix + ".before-lmcache-registration")
    if not backup.exists():
        backup.write_text(source)
    target.write_text(source.replace(needle, needle + insert))
    print(f"patched: {target}")


if __name__ == "__main__":
    main()
