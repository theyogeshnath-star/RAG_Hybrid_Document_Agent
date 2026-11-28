from __future__ import annotations

import logging
import json
import time
from typing import Callable, Iterable

import requests
from requests.adapters import HTTPAdapter

from .config import Settings

logger = logging.getLogger(__name__)


class OllamaError(RuntimeError):
    def __init__(self, message: str, partial_response: str = ""):
        super().__init__(message)
        self.partial_response = partial_response


class OllamaConnectionError(OllamaError):
    pass


class OllamaTimeoutError(OllamaError):
    pass


class OllamaResponseError(OllamaError):
    pass


def _session() -> requests.Session:
    session = requests.Session()
    session.mount("http://", HTTPAdapter(pool_connections=2, pool_maxsize=2, max_retries=0))
    return session


class ModelManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = _session()

    def health(self) -> tuple[bool, str, dict]:
        try:
            response = self.session.get(f"{self.settings.ollama_url}/api/tags", timeout=(3, 5))
            response.raise_for_status()
            payload = response.json()
            names = [item.get("name") for item in payload.get("models", [])]
            return True, "Connected", {"models": names, "payload": payload}
        except requests.RequestException as exc:
            return False, f"Ollama unavailable: {exc}", {"models": [], "payload": {}}
        except ValueError as exc:
            return False, f"Ollama returned invalid model data: {exc}", {"models": [], "payload": {}}

    def model_status(self) -> dict:
        connected, message, discovery = self.health()
        names = discovery["models"]
        return {
            "connected": connected,
            "message": message,
            "llm_available": self.settings.llm_model in names,
            "embedding_available": self.settings.embedding_model in names,
            "llm_model": self.settings.llm_model,
            "embedding_model": self.settings.embedding_model,
            "models": names,
        }

    def memory_status(self) -> dict:
        import psutil

        ollama_rss = 0
        ollama_processes = []
        for process in psutil.process_iter(["name", "memory_info"]):
            try:
                name = (process.info.get("name") or "").lower()
                if "ollama" in name:
                    rss = process.info.get("memory_info")
                    if rss:
                        ollama_rss += rss.rss
                        ollama_processes.append({
                            "name": process.info.get("name"),
                            "rss_mb": round(rss.rss / (1024 * 1024), 1),
                        })
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        memory = psutil.virtual_memory()
        try:
            response = self.session.get(
                f"{self.settings.ollama_url}/api/ps",
                timeout=(self.settings.llm_connect_timeout, 5),
            )
            response.raise_for_status()
            loaded_models = response.json().get("models", [])
        except (requests.RequestException, ValueError):
            loaded_models = []
        return {
            "total_ram_gb": round(memory.total / (1024 ** 3), 2),
            "available_ram_gb": round(memory.available / (1024 ** 3), 2),
            "ollama_rss_mb": round(ollama_rss / (1024 * 1024), 1),
            "ollama_processes": ollama_processes,
            "loaded_model_mb": round(
                sum(item.get("size", 0) for item in loaded_models) / (1024 * 1024),
                1,
            ),
            "loaded_models": [
                {
                    "name": item.get("name"),
                    "context_length": item.get("context_length"),
                }
                for item in loaded_models
            ],
        }


class EmbeddingManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = _session()

    def embed(self, text: str) -> list[float]:
        try:
            response = self.session.post(
                f"{self.settings.ollama_url}/api/embed",
                json={"model": self.settings.embedding_model, "input": text},
                timeout=(self.settings.llm_connect_timeout, 60),
            )
            if response.status_code == 404:
                response = self.session.post(
                    f"{self.settings.ollama_url}/api/embeddings",
                    json={"model": self.settings.embedding_model, "prompt": text},
                    timeout=(self.settings.llm_connect_timeout, 60),
                )
            response.raise_for_status()
            payload = response.json()
        except requests.Timeout as exc:
            raise OllamaTimeoutError("Embedding request timed out.") from exc
        except requests.ConnectionError as exc:
            raise OllamaConnectionError(
                "Could not connect to Ollama for query embedding. Check that Ollama is running."
            ) from exc
        except requests.HTTPError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            raise OllamaResponseError(f"Ollama embedding request failed: {detail}") from exc
        except (requests.RequestException, ValueError) as exc:
            raise OllamaResponseError(f"Invalid embedding response: {exc}") from exc

        embeddings = payload.get("embeddings")
        vector = embeddings[0] if embeddings else payload.get("embedding")
        if not isinstance(vector, list) or not vector:
            raise OllamaResponseError("Ollama returned no valid embedding vector.")
        return vector

    def embed_many(self, texts: Iterable[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class LLMManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.session = _session()
        self.endpoint = f"{settings.ollama_url}/api/generate"

    def _payload(self, prompt: str, system: str, stream: bool) -> dict:
        return {
            "model": self.settings.llm_model,
            "system": system,
            "prompt": prompt,
            "stream": stream,
            "keep_alive": self.settings.llm_keep_alive,
            "options": {
                "num_ctx": self.settings.llm_num_ctx,
                "num_predict": self.settings.llm_max_tokens,
                "temperature": self.settings.llm_temperature,
            },
        }

    def generate(
        self,
        prompt: str,
        system: str,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        started = time.perf_counter()
        partial = ""
        try:
            if on_token is None:
                response = self.session.post(
                    self.endpoint,
                    json=self._payload(prompt, system, stream=False),
                    timeout=(self.settings.llm_connect_timeout, self.settings.llm_timeout),
                )
                response.raise_for_status()
                try:
                    payload = response.json()
                except ValueError as exc:
                    raise OllamaResponseError("Ollama returned malformed JSON.") from exc
                if payload.get("error"):
                    raise OllamaResponseError(f"Ollama generation failed: {payload['error']}")
                answer = payload.get("response")
                if not isinstance(answer, str) or not answer.strip():
                    raise OllamaResponseError("Ollama returned an empty or invalid answer.")
                partial = answer.strip()
                return partial

            with self.session.post(
                self.endpoint,
                json=self._payload(prompt, system, stream=True),
                timeout=(self.settings.llm_connect_timeout, self.settings.llm_timeout),
                stream=True,
            ) as response:
                response.raise_for_status()
                completed = False
                for line in response.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    if isinstance(line, bytes):
                        line = line.decode("utf-8", errors="replace")
                    try:
                        payload = json.loads(line)
                    except (ValueError, TypeError):
                        logger.warning("Skipping malformed Ollama streaming line")
                        continue
                    token = payload.get("response")
                    if token is not None:
                        if not isinstance(token, str):
                            raise OllamaResponseError(
                                "Ollama stream returned an invalid response token.",
                                partial,
                            )
                        partial += token
                        on_token(token)
                    if payload.get("error"):
                        raise OllamaResponseError(
                            f"Ollama generation failed: {payload['error']}",
                            partial,
                        )
                    if payload.get("done"):
                        completed = True
                        break
            if not completed:
                raise OllamaResponseError(
                    "Ollama stream ended before generation completed.",
                    partial,
                )
            if not partial.strip():
                raise OllamaResponseError("Ollama completed without returning an answer.")
            return partial.strip()
        except OllamaError:
            raise
        except requests.ConnectTimeout as exc:
            raise OllamaTimeoutError(
                f"Could not connect to Ollama within {self.settings.llm_connect_timeout} seconds.",
                partial,
            ) from exc
        except requests.ReadTimeout as exc:
            raise OllamaTimeoutError(
                f"Ollama did not complete generation within {self.settings.llm_timeout} seconds.",
                partial,
            ) from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError("Ollama request timed out.", partial) from exc
        except requests.ConnectionError as exc:
            if "read timed out" in str(exc).lower():
                raise OllamaTimeoutError(
                    f"Ollama did not complete generation within {self.settings.llm_timeout} seconds.",
                    partial,
                ) from exc
            raise OllamaConnectionError(
                "Could not connect to Ollama. Confirm that Ollama is running locally.",
                partial,
            ) from exc
        except requests.HTTPError as exc:
            detail = exc.response.text[:500] if exc.response is not None else str(exc)
            raise OllamaResponseError(f"Ollama HTTP request failed: {detail}", partial) from exc
        except requests.RequestException as exc:
            raise OllamaResponseError(f"Ollama request failed: {exc}", partial) from exc
        except (ValueError, TypeError) as exc:
            raise OllamaResponseError(f"Ollama returned an invalid response: {exc}", partial) from exc
        finally:
            elapsed = time.perf_counter() - started
            logger.info(
                "ollama_generation model=%s duration_seconds=%.2f prompt_chars=%d output_chars=%d",
                self.settings.llm_model,
                elapsed,
                len(prompt),
                len(partial),
            )
